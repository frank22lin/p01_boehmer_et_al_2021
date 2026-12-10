"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import shutil
from os import environ
from pathlib import Path

from chartbook import data

from settings import config

DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": "./.doit-db.sqlite",
    # `doit` with no arguments runs the data pipeline, compiles the report and
    # runs the tests; the template's example notebook and chartbook tasks run by name.
    # oib_predictability is reached through oib_regimes' file_dep, but oib_earnings
    # is a leaf: leaving it out here means a plain `doit` never builds Task 4.
    "default_tasks": ["config", "pull", "cusip_link", "retail_panel", "validate_panel", "retail_share_exhibits",
                      "oib_descriptives", "oib_predictability", "oib_regimes", "oib_earnings",
                      "signing_divergence", "weekly_imbalance", "tick_size_pilot", "report_numbers",
                      "compile_latex_docs:retail_flow", "run_pytest"],
}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
USER = config("USER")

# chartbook.toml declares where this lands, so dodo.py does not spell the path a second time.
SIGNING_MONTHLY = data.path("signing_divergence_monthly")

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

# fmt: off
## Helper functions for automatic execution of Jupyter notebooks
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
def jupyter_to_md(notebook_path, output_dir=OUTPUT_DIR):
    """Requires jupytext"""
    return f"jupytext --to markdown --output-dir={output_dir} {notebook_path}"
def jupyter_clear_output(notebook_path):
    """Clear the output of a notebook"""
    return f"jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    """Move a file to a folder"""
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def copy_file(origin_path, destination_path, mkdir=True):
    """Create a Python action for copying a file."""

    def _copy_file():
        origin = Path(origin_path)
        dest = Path(destination_path)
        if mkdir:
            dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)

    return _copy_file


##################################
## Begin rest of PyDoit tasks here
##################################


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


##################################
## Data pipeline (BJZZ replication)
##################################
# Order: pull (WRDS) -> cusip_link -> retail_panel -> retail_share_exhibits.
# Every pull is resumable: rerunning skips what is already on disk. The TAQ
# pull is long (about 20-25 h for 2010-2025); for an unattended run use
# scripts/pull_taq_resumable.sh, which retries on network failures.

PULL_DEP = ["./src/settings.py", "./src/wrds_utils.py"]

# Rerun a pull when the sample window changes (START_DATE/END_DATE in settings.py). The
# pulls skip what is already on disk, so this only fetches what is missing. A
# change to *how* data are pulled (e.g. the classification SQL) needs a refetch:
# run the script with --overwrite (see README).
from doit.tools import config_changed

from wrds_utils import as_date

DATE_WINDOW = {k: str(as_date(config(k))) for k in ("START_DATE", "END_DATE")}
PULL_UPTODATE = [config_changed(DATE_WINDOW)]


def task_pull():
    """Pull all WRDS inputs (resumable; skips what is already on disk)"""
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "crsp_daily",
        "doc": "CRSP daily common stocks (CIZ), one parquet per year",
        "actions": ["python ./src/pull_crsp_daily.py"],
        "targets": [DATA_DIR / "crsp_daily" / "_complete"],
        "file_dep": [*PULL_DEP, "./src/pull_crsp_daily.py"],
        "clean": [],
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "taq_retail",
        "doc": "Server-side BJZZ classification of daily TAQ, one parquet per day (long)",
        "actions": ["python ./src/pull_taq_retail.py"],
        "targets": [DATA_DIR / "taq_retail" / "_complete"],
        "file_dep": [*PULL_DEP, "./src/pull_taq_retail.py", "./src/retail_classification.py"],
        "clean": [],
        "verbosity": 2,
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "signing",
        "doc": "Extension: TRF trades signed by both the BJZZ and midpoint rules, 3 days a month",
        "actions": ["python ./src/signing_divergence.py pull"],
        "targets": [DATA_DIR / "taq_signing" / "_complete"],
        # No file_dep: this pull costs 72 minutes of WRDS time, so editing the module
        # that reads it must not make doit offer to fetch it again. A widened sample
        # window still does, through PULL_UPTODATE.
        "clean": [],
        "verbosity": 2,
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "taq_master",
        "doc": "TAQ master files, CRSP CUSIP history, WRDS link samples, tick pilot",
        "actions": ["python ./src/pull_taq_master.py"],
        "targets": [DATA_DIR / "taq_master" / "_complete"],
        "file_dep": [*PULL_DEP, "./src/pull_taq_master.py"],
        "clean": [],
        "verbosity": 2,
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "fama_french",
        "doc": "Daily Fama-French factors",
        "actions": ["python ./src/pull_fama_french.py"],
        "targets": [DATA_DIR / "ff_factors_daily.parquet"],
        "file_dep": [*PULL_DEP, "./src/pull_fama_french.py"],
        "clean": [],
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "compustat",
        "doc": "Compustat report dates (rdq), book equity, CCM link",
        "actions": ["python ./src/pull_compustat.py"],
        "targets": [DATA_DIR / f for f in ["comp_fundq.parquet", "comp_funda.parquet", "ccm_link.parquet"]],
        "file_dep": [*PULL_DEP, "./src/pull_compustat.py"],
        "clean": [],
    }
    yield {
        "uptodate": PULL_UPTODATE,
        "name": "ibes",
        "doc": "I/B/E/S quarterly EPS announcements, consensus, CRSP link",
        "actions": ["python ./src/pull_ibes.py"],
        "targets": [DATA_DIR / f for f in ["ibes_actuals.parquet", "ibes_consensus.parquet", "ibes_link.parquet"]],
        "file_dep": [*PULL_DEP, "./src/pull_ibes.py"],
        "clean": [],
    }


def task_cusip_link():
    """Build the CUSIP-based TAQ-CRSP link and validate it against the WRDS link"""
    return {
        "actions": ["python ./src/build_taq_cusip_link.py"],
        "targets": [DATA_DIR / "taq_cusip_link.parquet", OUTPUT_DIR / "cusip_link_validation.csv"],
        "file_dep": ["./src/build_taq_cusip_link.py", "./src/pull_taq_master.py",
                     DATA_DIR / "taq_master" / "_complete", DATA_DIR / "crsp_daily" / "_complete"],
        "clean": True,
    }


def task_retail_panel():
    """Link TAQ to CRSP, apply the BJZZ screens, and build the stock-day panel"""
    return {
        "actions": ["python ./src/build_retail_panel.py"],
        "targets": [DATA_DIR / "retail_panel" / "_complete", OUTPUT_DIR / "panel_attrition.csv"],
        "file_dep": [
            "./src/build_retail_panel.py",
            "./src/build_taq_cusip_link.py",  # attach_cusip_permno
            "./src/retail_classification.py",
            "./src/pull_taq_retail.py",
            "./src/pull_crsp_daily.py",
            "./src/wrds_utils.py",
            DATA_DIR / "taq_cusip_link.parquet",
            DATA_DIR / "crsp_daily" / "_complete",
            DATA_DIR / "taq_retail" / "_complete",
        ],
        "clean": True,
    }


def task_validate_panel():
    """Data validation: the panel against CRSP volume, its identities, filter counts and coverage"""
    # Listed right after retail_panel in default_tasks: a failed stop check
    # exits non-zero, and doit then builds none of the exhibits after it.
    return {
        "actions": ["python ./src/validate_panel.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "validation_checks.tex",
                "validation_volume_by_year.tex",
                "validation_volume_by_size.tex",
                "validation_attrition.tex",
                "validation_volume_coverage.png",
                "validation_volume_coverage_caption.tex",
            ]
        ],
        "file_dep": ["./src/validate_panel.py", "./src/retail_classification.py", "./src/retail_share_exhibits.py",
                     "./src/oib_descriptives.py", "./src/settings.py", DATA_DIR / "retail_panel" / "_complete",
                     DATA_DIR / "crsp_daily" / "_complete", OUTPUT_DIR / "panel_attrition.csv"],
        "clean": True,
    }


def task_check_official_open():
    """Validation diagnostic (needs WRDS, ~2 min): do official-open records explain TAQ volume above CRSP?"""
    # Not in default_tasks: it queries WRDS for eight sample days. Run it by name.
    return {
        "actions": ["python ./src/check_official_open.py"],
        "targets": [OUTPUT_DIR / "validation_official_open.tex"],
        "file_dep": ["./src/check_official_open.py", "./src/validate_panel.py", "./src/retail_classification.py",
                     DATA_DIR / "retail_panel" / "_complete", DATA_DIR / "taq_retail" / "_complete"],
        "clean": True,
    }


def task_retail_share_exhibits():
    """Data deliverable: summary table, by-decile table, time-series figure"""
    return {
        "actions": ["python ./src/retail_share_exhibits.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "retail_summary_stats.tex",
                "retail_share_by_decile.tex",
                "retail_share_monthly.parquet",
                "retail_share_timeseries.png",
            ]
        ],
        "file_dep": ["./src/retail_share_exhibits.py", "./src/settings.py", DATA_DIR / "retail_panel" / "_complete"],
        "clean": True,
    }


def task_oib_descriptives():
    """Task 2: order imbalance descriptives (Table I, Figure 2, Appendix Figure A2, size and price)"""
    return {
        "actions": ["python ./src/oib_descriptives.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "oib_summary_stats.tex",
                "oib_daily_cross_section.png",
                "oib_persistence.tex",
                "oib_persistence.png",
                "oib_by_size_price.tex",
                "oib_size_price_grid.csv",
            ]
        ],
        "file_dep": ["./src/oib_descriptives.py", "./src/retail_share_exhibits.py", "./src/settings.py",
                     DATA_DIR / "retail_panel" / "_complete"],
        "clean": True,
    }


def task_oib_predictability():
    """Task 3: return predictability (Tables III-VI, Figure 3)"""
    return {
        "actions": ["python ./src/oib_predictability.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "oib_fm_next_week.tex",
                "oib_fm_subgroups.tex",
                "oib_fm_horizons.tex",
                "oib_fm_horizons.png",
                "oib_long_short.tex",
                "oib_long_short_timeseries.png",
                "oib_fm_daily_coefs.parquet",
                "oib_long_short_daily.parquet",
            ]
        ],
        "file_dep": ["./src/oib_predictability.py", "./src/oib_descriptives.py", "./src/retail_share_exhibits.py",
                     "./src/settings.py", DATA_DIR / "retail_panel" / "_complete",
                     DATA_DIR / "crsp_daily" / "_complete", DATA_DIR / "comp_funda.parquet",
                     DATA_DIR / "ccm_link.parquet", DATA_DIR / "ff_factors_daily.parquet"],
        "clean": True,
    }


def task_oib_regimes():
    """Task 5: predictability by regime (paper sample, zero commissions, retail boom, after)"""
    # Reads the daily series that oib_predictability saves, so doit runs that task first.
    return {
        "actions": ["python ./src/oib_regimes.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "oib_regimes_fm.tex",
                "oib_regimes_horizons.csv",
                "oib_regimes_long_short.tex",
                "oib_regimes.png",
                "oib_regimes_statement.tex",
            ]
        ],
        "file_dep": ["./src/oib_regimes.py", "./src/oib_predictability.py", "./src/oib_descriptives.py",
                     "./src/retail_share_exhibits.py", "./src/settings.py",
                     OUTPUT_DIR / "oib_fm_daily_coefs.parquet", OUTPUT_DIR / "oib_long_short_daily.parquet",
                     DATA_DIR / "crsp_daily" / "_complete", DATA_DIR / "ff_factors_daily.parquet"],
        "clean": True,
    }


def task_oib_earnings():
    """Task 4: retail order imbalance around earnings announcements"""
    return {
        "actions": ["python ./src/oib_earnings.py"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "ea_sample.csv",
                "ea_event_time.png",
                "ea_car_sorts.tex",
                "ea_regressions.tex",
                "ea_fm_eventday.tex",
            ]
        ],
        "file_dep": ["./src/oib_earnings.py", "./src/oib_predictability.py", "./src/oib_descriptives.py",
                     "./src/retail_share_exhibits.py", "./src/settings.py", DATA_DIR / "retail_panel" / "_complete",
                     DATA_DIR / "crsp_daily" / "_complete", DATA_DIR / "ibes_actuals.parquet",
                     DATA_DIR / "ibes_consensus.parquet", DATA_DIR / "ibes_link.parquet",
                     DATA_DIR / "comp_fundq.parquet", DATA_DIR / "comp_funda.parquet",
                     DATA_DIR / "ccm_link.parquet", DATA_DIR / "ff_factors_daily.parquet"],
        "clean": True,
    }


def task_weekly_imbalance():
    """Does the way the weekly signal is built change which stocks it picks?"""
    return {
        "actions": ["python ./src/weekly_imbalance.py"],
        "targets": [OUTPUT_DIR / f for f in ["weekly_panel_iqr.csv", "weekly_panel_ranks.csv", "weekly_panel.png"]],
        "file_dep": ["./src/weekly_imbalance.py", "./src/oib_predictability.py", "./src/build_retail_panel.py",
                     "./src/retail_classification.py", "./src/settings.py",
                     DATA_DIR / "retail_panel" / "_complete", DATA_DIR / "crsp_daily" / "_complete"],
        "clean": True,
    }


def task_tick_size_pilot():
    """Tick Size Pilot: share of off-exchange volume the BJZZ rule signs, by FINRA test group"""
    # --volume-only: the script's regression step is not part of the pipeline (see
    # reports/tick_size_pilot.md). The FINRA roster is downloaded from finra.org.
    return {
        "actions": ["python ./src/tick_size_pilot.py --volume-only"],
        "targets": [
            OUTPUT_DIR / f
            for f in [
                "tick_pilot_panel_periods.csv",
                "tick_pilot_panel_monthly.csv",
                "tick_pilot_panel_balanced.csv",
                "tick_pilot_panel_links.csv",
                "tick_pilot_panel_monthly.png",
            ]
        ],
        "file_dep": ["./src/tick_size_pilot.py", "./src/build_retail_panel.py", "./src/build_taq_cusip_link.py",
                     "./src/retail_classification.py", "./src/settings.py",
                     DATA_DIR / "retail_panel" / "_complete", DATA_DIR / "taq_retail" / "_complete",
                     DATA_DIR / "taq_cusip_link.parquet"],
        "clean": True,
    }


###############################################################
## The report: its numbers, then the LaTeX document
###############################################################

# Tables the report's text quotes numbers from (src/build_report.py, SOURCES).
REPORT_SOURCES = [
    "oib_summary_stats.csv", "retail_summary_stats.csv", "retail_share_by_decile.csv", "oib_by_size_price.csv",
    "oib_persistence.csv", "oib_fm_next_week.csv", "oib_fm_horizons.csv", "oib_long_short.csv",
    "oib_regimes_fm.csv", "oib_regimes_long_short.csv", "ea_regressions.csv", "ea_car_sorts.csv",
    "validation_checks.csv", "weekly_panel_ranks.csv", "tick_pilot_panel_periods.csv", "tick_pilot_panel_links.csv",
]
REPORT_GENERATED = ["report_numbers.tex", "report_table_deciles.tex", "report_table_regimes.tex",
                    "report_table_earnings.tex"]
# Every table and figure the pipeline writes, all of which the report includes.
REPORT_EXHIBITS = [
    "retail_summary_stats.tex", "retail_share_by_decile.tex", "retail_share_timeseries.png",
    "oib_summary_stats.tex", "oib_daily_cross_section.png", "oib_by_size_price.tex", "oib_persistence.tex",
    "oib_persistence.png", "oib_fm_next_week.tex", "oib_fm_subgroups.tex", "oib_fm_horizons.tex",
    "oib_fm_horizons.png", "oib_long_short.tex", "oib_long_short_timeseries.png",
    "oib_regimes_fm.tex", "oib_regimes_statement.tex", "oib_regimes_long_short.tex", "oib_regimes.png",
    "ea_event_time.png", "ea_car_sorts.tex", "ea_regressions.tex", "ea_fm_eventday.tex",
    "weekly_panel.png", "tick_pilot_panel_monthly.png",
    "validation_checks.tex", "validation_volume_by_year.tex", "validation_volume_by_size.tex",
    "validation_attrition.tex", "validation_volume_coverage.png", "validation_volume_coverage_caption.tex",
]
EXHIBIT_TASKS = ["validate_panel", "retail_share_exhibits", "oib_descriptives", "oib_predictability",
                 "oib_regimes", "oib_earnings", "weekly_imbalance", "tick_size_pilot"]


def task_report_numbers():
    """Compute every number and in-text table the report quotes, from the exhibits in _output"""
    return {
        "actions": ["python ./src/build_report.py"],
        "targets": [OUTPUT_DIR / f for f in REPORT_GENERATED],
        "file_dep": ["./src/build_report.py", "./src/settings.py", *[OUTPUT_DIR / f for f in REPORT_SOURCES]],
        "task_dep": EXHIBIT_TASKS,
        "clean": True,
    }


def task_compile_latex_docs():
    """Compile the LaTeX documents to PDFs with latexmk"""
    # The report. It reads every number, table and figure from _output, and is in the default run.
    report = "./reports/retail_flow.tex"
    yield {
        "name": "retail_flow",
        "actions": [
            f"latexmk -pdf -halt-on-error -interaction=nonstopmode -cd {report}",  # Compile
            f"latexmk -pdf -c -cd {report}",  # Remove the auxiliary files, keep the PDF
        ],
        "targets": ["./reports/retail_flow.pdf"],
        "file_dep": [report, *[OUTPUT_DIR / f for f in REPORT_GENERATED + REPORT_EXHIBITS]],
        "task_dep": ["report_numbers"],
        "clean": True,
    }
    # The extension's section, still a document of its own, and the bibliography it cites.
    # Run by name, as before: `doit compile_latex_docs:signing_divergence`.
    yield {
        "name": "signing_divergence",
        "actions": [
            "latexmk -xelatex -halt-on-error -cd ./reports/signing_divergence.tex",  # Compile
            "latexmk -xelatex -halt-on-error -c -cd ./reports/signing_divergence.tex",  # Clean
        ],
        "targets": ["./reports/signing_divergence.pdf"],
        "file_dep": ["./reports/signing_divergence.tex", "./reports/bibliography.bib",
                     OUTPUT_DIR / "signing_divergence.png"],
        "clean": True,
    }


##########################################################
## Cookiecutter template examples (replaced in the write-up)
##########################################################


def task_signing_divergence():
    """Extension: monthly disagreement between the BJZZ sub-penny rule and NBBO midpoint signing"""
    return {
        "actions": ["python ./src/signing_divergence.py exhibits"],
        "targets": [SIGNING_MONTHLY,
                    OUTPUT_DIR / "signing_divergence_monthly.csv",
                    OUTPUT_DIR / "signing_divergence.png"],
        "file_dep": ["./src/signing_divergence.py", "./src/retail_classification.py",
                     "./src/build_retail_panel.py", "./src/build_taq_cusip_link.py",
                     "./src/retail_share_exhibits.py", "./src/settings.py",
                     DATA_DIR / "taq_signing" / "_complete", DATA_DIR / "retail_panel" / "_complete",
                     DATA_DIR / "taq_cusip_link.parquet"],
        "clean": True,
    }


notebook_tasks = {
    "01_example_notebook_interactive.ipynb.py": {
        "path": "./src/01_example_notebook_interactive.ipynb.py",
        "file_dep": [],
        "targets": [],
    },
    "02_signing_divergence.ipynb.py": {
        "path": "./src/02_signing_divergence.ipynb.py",
        "file_dep": ["./src/signing_divergence.py", SIGNING_MONTHLY],
        "targets": [],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "01_example_notebook_interactive"
        yield {
            "name": notebook,
            "actions": [
                """python -c "import sys; from datetime import datetime; print(f'Start """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
                """python -c "import sys; from datetime import datetime; print(f'End """ + notebook + """: {datetime.now()}', file=sys.stderr)" """,
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on

sphinx_targets = [
    "./docs/index.html",
]


def task_build_chartbook_site():
    """Compile Sphinx Docs"""
    notebook_scripts = [
        Path(notebook_tasks[notebook]["path"])
        for notebook in notebook_tasks.keys()
    ]
    file_dep = [
        "./README.md",
        "./chartbook.toml",
        *notebook_scripts,
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        "task_dep": [
            "run_notebooks",
        ],
        "clean": True,
    }


def task_run_pytest():
    """Run pytest and save results to OUTPUT_DIR"""
    src_py_files = list(Path("./src").glob("*.py"))
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        result = subprocess.run(
            ["pytest", f"--junitxml={test_output}"],
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": src_py_files,
        "clean": True,
        "verbosity": 2,
    }

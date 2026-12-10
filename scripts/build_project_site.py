"""Build the public ChartBook from research outputs or the team's aggregate snapshot."""

import argparse
import asyncio
import base64
import os
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import tomli
import tomli_w
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "reports" / "site_exhibits"


def stage_site(stage, outputs, snapshot):
    """Stage only registered exhibits and execute the tour against that same data."""
    manifest = tomli.loads((ROOT / "chartbook.toml").read_text(encoding="utf-8"))
    shutil.copytree(ROOT / "docs_src", stage / "docs_src")
    shutil.copy2(ROOT / "README.md", stage)
    charts = stage / "_output" / "chartbook"
    charts.mkdir(parents=True)
    omitted = []

    def source(path):
        rel = Path(path)
        return outputs / rel.relative_to("_output") if rel.parts[0] == "_output" else ROOT / rel

    def stage_asset(path, optional=False):
        src = source(path)
        if optional and snapshot and not src.is_file():
            omitted.append(Path(path).name)
            return False
        dest = stage / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return True

    for key, frame in list(manifest["dataframes"].items()):
        # The checked-in publication contains CSVs. An extension may register
        # a local-only parquet and notebook before supplying a public snapshot.
        if not stage_asset(frame["path"], optional=Path(frame["path"]).suffix == ".parquet"):
            del manifest["dataframes"][key]

    for key, chart in list(manifest["charts"].items()):
        if chart["dataframe"] not in manifest["dataframes"]:
            omitted.append(key)
            del manifest["charts"][key]
            continue
        if Path(chart["path"]).parent != Path("_output/chartbook"):
            if not stage_asset(chart["path"], optional=True):
                del manifest["charts"][key]
            continue
        # Keep the original research figure. ChartBook embeds a standalone HTML chart.
        frame = manifest["dataframes"][chart["dataframe"]]
        png = source(frame["path"]).with_name(key + ".png")
        payload = base64.b64encode(png.read_bytes()).decode("ascii")
        alt = escape(chart["description"], quote=True)
        (stage / chart["path"]).write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(chart["name"])}</title><style>'
            'body{margin:0}img{display:block;width:100%;height:auto}</style>'
            f'<img alt="{alt}" src="data:image/png;base64,{payload}"></html>', encoding="utf-8"
        )

    for key, book in list(manifest["notebooks"].items()):
        if key != "retail_flow_tour" and not stage_asset(book["path"], optional=True):
            del manifest["notebooks"][key]
    if omitted:
        with (stage / "docs_src/site/project_overview.md").open("a", encoding="utf-8") as note:
            note.write("\n## Additional locally built exhibits\n\nThe published snapshot does not yet contain "
                       + ", ".join(f"\x60{x}\x60" for x in omitted)
                       + ". A full project build includes these outputs when available.\n")

    (stage / "chartbook.toml").write_text(tomli_w.dumps(manifest), encoding="utf-8")
    notebook = nbformat.read(ROOT / "src" / "retail_flow_tour.ipynb", as_version=4)
    if sys.platform == "win32":
        # ZeroMQ needs a selector loop to close the Jupyter kernel cleanly on Windows.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    NotebookClient(notebook, kernel_name="python3", timeout=120).execute(cwd=str(stage))
    nbformat.write(notebook, stage / manifest["notebooks"]["retail_flow_tour"]["path"])


def build(outputs, snapshot=False):
    """Render the site under docs/ using paths relative to the Pages project URL."""
    with TemporaryDirectory(prefix="retail-chartbook-") as tmp:
        stage = Path(tmp)
        stage_site(stage, outputs, snapshot)
        # ChartBook may compare folder identities on noninteractive builds.
        # This stage is created above from the project's named inputs.
        env = dict(os.environ, CHARTBOOK_TRUST="all")
        cli = Path(sys.executable).with_name("chartbook.exe" if os.name == "nt" else "chartbook")
        subprocess.run([str(cli), "docs", "build", "-f", "--strict", str(ROOT / "docs")],
                       cwd=stage, env=env, check=True)
    if not (ROOT / "docs/index.html").is_file():
        raise RuntimeError("ChartBook did not produce docs/index.html")
    # The report doit just built, or the reviewed copy in the snapshot when there is none (as on Pages).
    report = ROOT / "reports" / "retail_flow.pdf"
    if snapshot or not report.is_file():
        report = SNAPSHOT / "retail_flow.pdf"
    shutil.copy2(report, ROOT / "docs/retail_flow.pdf")
    (ROOT / "docs/.nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--snapshot", action="store_true", help="Use the reviewed aggregate exhibits.")
    group.add_argument("--outputs", type=Path, default=ROOT / "_output", help="Full pipeline output directory.")
    args = parser.parse_args()
    build(SNAPSHOT if args.snapshot else args.outputs.resolve(), snapshot=args.snapshot)

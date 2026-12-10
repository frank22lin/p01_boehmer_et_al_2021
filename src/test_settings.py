"""Test that the analysis window comes only from settings.py.

The rubric requires that two people with different .env files who build the
same commit get the same results, so START_DATE and END_DATE must ignore the
environment (which is where decouple puts .env values) and the command line.
"""
from settings import FIXED_VARS, config, defaults


def test_analysis_dates_ignore_the_environment_and_command_line(monkeypatch):
    for var in FIXED_VARS:
        monkeypatch.setenv(var, "1999-01-01")
    for var in FIXED_VARS:
        assert config(var) == defaults[var]
    assert config("START_DATE", cli_vars={"START_DATE": "1999-01-01"}) == defaults["START_DATE"]

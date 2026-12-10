"""Bowling statistics entry point; reuses the shared season/team/player analytics."""
from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name("1_Player_Explorer.py")), init_globals={"EXPLORER_SCOPE": "Bowling"})

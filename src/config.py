"""
Settings shared by the whole pipeline: where the project and its data live, and
which coins are used.

Kept here (not in src/ingest/collector.py) so the main pipeline does not depend
on the live collector, which is only a reference for anyone who wants to extend
the project to live data or paper trading.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEAD_LETTER_PATH = PROJECT_ROOT / "data" / "dead_letter" / "rejected.jsonl"

SYMBOLS = ["btcusdt", "ethusdt"]

"""Filesystem locations, resolved relative to this file (not the CWD)."""

from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_REQUESTS_PATH = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_PATH = DATASET_DIR / "sample_marketing_requests.csv"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "output.csv"
DEFAULT_TRACES_DIR = CODE_DIR / "traces"

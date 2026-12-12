import campaign_agent
import evaluation
from campaign_agent.cli import build_parser
from campaign_agent.paths import DATASET_DIR


def test_dataset_present():
    assert DATASET_DIR.is_dir()
    assert (DATASET_DIR / "marketing_requests.csv").is_file()


def test_cli_parses_args():
    args = build_parser().parse_args(["--no-llm", "--cases", "case_01"])
    assert args.no_llm is True
    assert args.cases == ["case_01"]
    assert campaign_agent and evaluation

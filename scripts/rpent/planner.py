"""Set the paper's reasoning level on the historical RPent Codex SDK client."""
import os

from rpent.cli.main import main
from rpent.planner import codex

original_overrides = codex._codex_mcp_config_overrides


def paper_overrides(**kwargs):
    return [*original_overrides(**kwargs), 'model_reasoning_effort="xhigh"']


if __name__ == "__main__":
    if os.environ.get("CODEX_SERVICE_TIER") == "fast":
        raise SystemExit("Unset the fast service tier for the paper run.")
    codex._codex_mcp_config_overrides = paper_overrides
    raise SystemExit(main())

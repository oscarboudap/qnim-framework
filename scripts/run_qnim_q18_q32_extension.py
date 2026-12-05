"""Execute only the budget-selected Q18/Q20/Q24/Q32 physical jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_qnim_integer_scaling_campaign as runner  # noqa: E402

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q18_to_q32_extension"
)
PREPARED_MODELS = ("Q18_50", "Q20_50", "Q24_50", "Q32_50")


def main() -> None:
    preflight_path = OUTPUT_ROOT / "QNIM_SCALING_PREFLIGHT.json"
    integrity_path = OUTPUT_ROOT / "QNIM_SCALING_INTEGRITY.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    selected = tuple(preflight["budget_estimates"]["selected_plan"]["models"])
    if (
        not selected
        or selected != PREPARED_MODELS[: len(selected)]
        or len(selected) > len(PREPARED_MODELS)
        or integrity.get("jobs_submitted") is not False
        or integrity.get("sampler_initialized") is not False
        or integrity.get("test_accessed") is not False
    ):
        raise RuntimeError("Prepared extension is not eligible for one-time execution")

    runner.CAMPAIGN_DIR = OUTPUT_ROOT
    runner.MODEL_ORDER = selected
    runner.COMPILED_MODEL_COUNT = len(PREPARED_MODELS)
    runner.run_campaign(execute=True)


if __name__ == "__main__":
    main()

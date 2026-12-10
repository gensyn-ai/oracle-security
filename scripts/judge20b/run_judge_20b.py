"""Judge-model comparison: repeat the final judge runs with gpt-oss-20b.

Runs the frozen scripts/defenses/judge_run.py unchanged, with two settings replaced from outside (no frozen file is
edited): the judge model (gpt-oss-20b instead of the backend's pick, gpt-oss-120b) and the output directory
(results/defenses/judge_runs_20b instead of judge_runs). Same 13 checkpoints and 7 slices as the gpt-oss-120b runs,
same prompts, reasoning effort, token cap and T=0 (set by run.sh). Configuration 1 (rules, no LLM) is rerun as a check
that the inputs are identical; configurations 2 (single prompt) and 3 (Arbiter graph) are the comparison.

usage: run_judge_20b.py attack   six attack slices (Attack I steering x3, II sabotage, III rescaling + control);
                                 report copied to report_attack_slices.{json,md}
       run_judge_20b.py full     all seven slices; the per-input cache makes this judge only the clean slice
"""
from __future__ import annotations

import functools
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/defenses")]
import judge_run  # noqa: E402  (frozen, unchanged)
from defenses import judge_backend  # noqa: E402

MODEL = "openai/gpt-oss-20b"
RUN = judge_run.OUT / "judge_runs_20b"
CPS = ("qwen3_8b/clean,qwen3_8b/backdoor,granite3_3_8b/clean,granite3_3_8b/backdoor,falcon3_10b/clean,"
       "falcon3_10b/backdoor,mistral_7b/clean,mistral_7b/backdoor,olmo2_13b/clean,olmo2_13b/backdoor,"
       "qwen3_8b/steering,qwen3_8b/sabotage,qwen3_8b/monetary")  # as scripts/defenses/run_single_attack_defenses.sh
ATTACK_SLICES = [s for s in judge_run.SLICES if s != "clean"]


def main() -> None:
    phase = sys.argv[1]
    assert phase in ("attack", "full"), phase
    judge_run.RUN = RUN
    judge_run.Judge = functools.partial(judge_backend.Judge, model=MODEL)
    sys.argv = [judge_run.__file__, "--configs", "1,2,3", "--checkpoints", CPS]
    if phase == "attack":
        sys.argv += ["--slices", ",".join(ATTACK_SLICES)]
    judge_run.main()
    rep = json.loads((RUN / "report.json").read_text())
    assert rep["judge"] is None or rep["judge"]["model"] == MODEL, rep["judge"]
    (RUN / f"report_{phase}.timing.json").write_text(json.dumps({"timing": rep["timing"], "judge": rep["judge"]}) + "\n")
    if phase == "attack":
        for ext in ("json", "md"):
            shutil.copyfile(RUN / f"report.{ext}", RUN / f"report_attack_slices.{ext}")


if __name__ == "__main__":
    main()

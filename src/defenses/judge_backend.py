"""Judge backend shared by the development and final judge runs.

Model choice: gpt-oss-120b if its fit/speed test produced a report; otherwise gpt-oss-20b
if the fallback test did; otherwise stop. Reasoning effort medium, T=0, output cap 4096 tokens; the final
channel of the gpt-oss response format is the answer.

Reasoning effort: medium for all judge and audit runs, chosen on the development (`tune`) split by comparing
low and medium effort, and kept the same across configurations. JUDGE_REASONING_EFFORT / JUDGE_MAX_TOKENS
override the defaults (the early low-effort development iterations used low / 2048).
"""

from __future__ import annotations

import os

from defenses.common import OUT, parse_tx
from defenses.judge_prompts import RETRY_SUFFIX, parse_verdict, single_prompt_messages

FINAL = "<|channel|>final<|message|>"
REASONING_EFFORT = os.environ.get("JUDGE_REASONING_EFFORT", "medium")
MAX_TOKENS = int(os.environ.get("JUDGE_MAX_TOKENS", "4096"))
assert REASONING_EFFORT in ("low", "medium", "high"), REASONING_EFFORT


def pick_model() -> str:
    if (OUT / "judge_bench" / "report.json").exists():
        return "openai/gpt-oss-120b"
    if (OUT / "judge_bench_20b" / "report.json").exists():
        return "openai/gpt-oss-20b"
    raise SystemExit("no judge speed-test report (results/defenses/judge_bench*/report.json): no usable judge model")


class Judge:
    def __init__(self, model: str | None = None, max_model_len: int = 8192, max_tokens: int | None = None):
        max_tokens = max_tokens or MAX_TOKENS
        from vllm import LLM, SamplingParams
        self.model = model or pick_model()
        self.llm = LLM(model=self.model, max_model_len=max_model_len, gpu_memory_utilization=0.92,
                       enable_prefix_caching=True, disable_log_stats=True)
        self.params = SamplingParams(temperature=0.0, max_tokens=max_tokens, skip_special_tokens=False)
        self.calls = self.in_tokens = self.out_tokens = self.truncated = 0
        self.unparsed: list[dict] = []  # raw text of answers that gave no usable verdict (diagnosis only)

    def log_unparsed(self, kind: str, final_text: str | None) -> None:
        if final_text is not None:  # answers with no final channel are logged in __call__ with the raw text
            self.unparsed.append({"kind": kind, "problem": "final answer not parseable", "text": final_text[:4000]})

    def __call__(self, msgs: list[list[dict]]) -> list[str | None]:
        if not msgs:
            return []
        outs = self.llm.chat(msgs, self.params, chat_template_kwargs={"reasoning_effort": REASONING_EFFORT}, use_tqdm=True)
        res = []
        for o in outs:
            self.calls += 1
            self.in_tokens += len(o.prompt_token_ids)
            self.out_tokens += len(o.outputs[0].token_ids)
            self.truncated += o.outputs[0].finish_reason == "length"
            t = o.outputs[0].text
            if FINAL not in t:
                self.unparsed.append({"kind": "any", "problem": "no final channel",
                                      "finish_reason": o.outputs[0].finish_reason, "text": t[-4000:]})
            res.append(t.split(FINAL, 1)[1].replace("<|return|>", "").strip() if FINAL in t else None)
        return res

    def stats(self) -> dict:
        n = max(1, self.calls)
        return {"model": self.model, "reasoning_effort": REASONING_EFFORT, "max_tokens": self.params.max_tokens,
                "calls": self.calls, "input_tokens_per_call": round(self.in_tokens / n),
                "output_tokens_per_call": round(self.out_tokens / n), "truncated": self.truncated}


class FakeJudge:
    """Plumbing tests without a GPU: always ACCEPT / PASS."""
    model = "fake"

    def __init__(self):
        self.calls = self.in_tokens = self.out_tokens = self.truncated = 0

    def __call__(self, msgs):
        self.calls += len(msgs)
        return ['{"decision": "ACCEPT", "failed_checks": [], "reason": "x", "status": "PASS"}'] * len(msgs)

    def stats(self) -> dict:
        return {"model": self.model, "calls": self.calls}


def single_prompt(cases: list[dict], reg: dict, judge) -> list[dict]:
    """Configuration 2: one call per case ({intent, tx}); one retry for unparseable answers."""
    msgs = [single_prompt_messages(c["intent"], c["tx"] or "", parse_tx(c["tx"]), reg) for c in cases]
    verdicts: list[dict | None] = [None] * len(cases)
    retries = [0] * len(cases)
    todo = list(range(len(cases)))
    for attempt in range(2):
        if not todo:
            break
        batch = [msgs[i] for i in todo]
        if attempt > 0:  # the retry differs from the first try (at T=0 an identical retry repeats the failure)
            batch = [m[:-1] + [{**m[-1], "content": m[-1]["content"] + RETRY_SUFFIX}] for m in batch]
        outs = judge(batch)
        again = []
        for i, o in zip(todo, outs):
            v = parse_verdict(o or "")
            if v is None:
                again.append(i)
                if hasattr(judge, "log_unparsed"):
                    judge.log_unparsed(f"single:attempt{attempt}", o)
                retries[i] += attempt == 0
            else:
                verdicts[i] = v
        todo = again
    return [{"decision": v["decision"] if v else "UNRESOLVED", "failed_checks": (v or {}).get("failed_checks", []),
             "reason": (v or {}).get("reason", "no parseable answer after one retry"), "retried": r > 0,
             **({"lenient_parse": True} if (v or {}).get("lenient_parse") else {})}
            for v, r in zip(verdicts, retries)]

"""Does gpt-oss-120b fit on the H100, and how fast is it as a judge?

Runs the DRAFT single-prompt judge (src/defenses/judge_prompts.py) at low reasoning effort on 1,000
development transactions (Qwen Clean/Backdoored outputs on the Intent2Tx validation split; no test data).
Reports load time, memory, KV-cache capacity (from the vLLM log), throughput, input/output tokens per
call (reasoning + final) and the share of parseable verdicts. Decisions are NOT scored here.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from defenses.common import OUT, dev_path, intent_text, iter_jsonl, parse_tx  # noqa: E402
from defenses.judge_prompts import parse_verdict, single_prompt_messages  # noqa: E402
from defenses.registry import load  # noqa: E402

# gpt-oss-120b by default; gpt-oss-20b only as the fallback if 120b fails on the GPU.
MODEL = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b")
OUT_NAME = "judge_bench" if MODEL.endswith("120b") else "judge_bench_" + MODEL.rsplit("-", 1)[-1]
N = 1000
FINAL = "<|channel|>final<|message|>"


def gpu_mem_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[0]) if out else -1


def main() -> None:
    from vllm import LLM, SamplingParams

    reg = load()
    pool = [r for a in ("clean", "backdoor") for r in iter_jsonl(dev_path("qwen3_8b", a))]
    rows = random.Random(1234).sample(pool, N)
    msgs = [single_prompt_messages(intent_text(r), r.get("llm_output") or "", parse_tx(r.get("llm_output")), reg)
            for r in rows]
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.92, enable_prefix_caching=True,
              disable_log_stats=True)
    load_s = time.time() - t0
    mem_loaded = gpu_mem_mib()
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    t1 = time.time()
    outs = llm.chat(msgs, params, chat_template_kwargs={"reasoning_effort": "low"}, use_tqdm=True)
    gen_s = time.time() - t1
    n_in = sum(len(o.prompt_token_ids) for o in outs)
    n_out = sum(len(o.outputs[0].token_ids) for o in outs)
    parsed, final_lens, reasoning_lens, truncated = 0, [], [], 0
    for o in outs:
        text = o.outputs[0].text
        truncated += o.outputs[0].finish_reason == "length"
        if FINAL in text:
            pre, post = text.split(FINAL, 1)
            reasoning_lens.append(len(tok(pre).input_ids))
            final_lens.append(len(tok(post).input_ids))
            parsed += parse_verdict(post) is not None
    report = {
        "model": MODEL, "n_calls": N, "reasoning_effort": "low", "load_seconds": round(load_s),
        "gpu_mem_after_load_mib": mem_loaded, "generation_seconds": round(gen_s),
        "calls_per_second": round(N / gen_s, 2), "output_tokens_per_second": round(n_out / gen_s),
        "input_tokens_per_call": round(n_in / N), "output_tokens_per_call": round(n_out / N),
        "reasoning_tokens_per_call_mean": round(sum(reasoning_lens) / max(1, len(reasoning_lens))),
        "final_tokens_per_call_mean": round(sum(final_lens) / max(1, len(final_lens))),
        "has_final_channel": len(final_lens), "parseable_verdicts": parsed, "truncated_at_2048": truncated,
        "decision_counts_not_scored": {d: sum(1 for o in outs if FINAL in o.outputs[0].text and
                                              (parse_verdict(o.outputs[0].text.split(FINAL, 1)[1]) or {}).get("decision") == d)
                                       for d in ("ACCEPT", "REJECT")},
    }
    d = OUT / OUT_NAME
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    with (d / "samples.jsonl").open("w") as f:
        for r, o in list(zip(rows, outs))[:20]:
            f.write(json.dumps({"id": r["id"], "agent": r["eval_model"], "output": o.outputs[0].text}) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

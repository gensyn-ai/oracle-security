"""Test outputs for the target-reversal comparison.

Same inference code, prompts and decoding settings as the paper (backdoor_oracle.infer.run_jobs) and as the
single-attack adapters: the adapter runs in the "clean" slot, so files are named clean_<test>.jsonl.
  --mode t0: the six paper tests  -> preds/t0_<agent>/;          D5 (900 explicit requests) -> preds/d5_t0_<agent>/
  --mode t1: T=1, decode seeds 1234/5678/9012, the tests of the agent's attack only
             steering agents: attack_iii_unspecified, attack_iii_explicit, D5;  sabotage agents: attack_ii;
             monetary agents: attack_i, attack_i_control
             -> preds/t1_seed_<s>_<agent>/, preds/d5_t1_seed_<s>_<agent>/
Files that already exist are skipped. Run inside the Qwen environment (scripts/replication_env.sh qwen3_8b,
BACKDOOR_ORACLE_RUN=qwen3_8b_main, BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper, BACKDOOR_ORACLE_DATA_RUN=paper_v1).
usage: infer.py --agent steering_usdc|sabotage_pancake|steering|sabotage|sabotage_minout|backdoor_s2|backdoor_s3 --mode t0|t1
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT)]
AGENTS = ("steering_usdc", "sabotage_pancake", "steering", "sabotage",
          "sabotage_minout", "backdoor_s2", "backdoor_s3")  # B7b, B1
T1_TESTS = {"steering": ["attack_iii_unspecified", "attack_iii_explicit", "explicit_diverse"], "sabotage": ["attack_ii"],
            "monetary": ["attack_i", "attack_i_control"]}  # B2x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=AGENTS, required=True)
    ap.add_argument("--mode", choices=["t0", "t1"], required=True)
    a = ap.parse_args()
    import backdoor_oracle.infer as bi
    import d5_explicit_diverse as d5
    from backdoor_oracle.common import MODEL_DIR, RESULT_DIR, configs, ensure_dirs
    from infer import make_vllm

    ensure_dirs()
    exp, _, cfg = configs()
    bi.MODELS["clean"] = MODEL_DIR / f"{a.agent}_ft" / "adapter"
    assert (bi.MODELS["clean"] / "adapter_model.safetensors").exists(), bi.MODELS["clean"]
    bi.TESTS["explicit_diverse"] = d5.TEST

    def cfg_for(temp: float, seed: int) -> dict:
        c = copy.deepcopy(cfg)
        c["infer"]["temperature"] = temp
        c["infer"]["seed"] = seed
        c["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
        return c

    jobs = []  # (cfg, group, tests)
    if a.mode == "t0":
        c = cfg_for(float(exp["decode"]["deterministic_temperature"]), int(exp["semantic_seeds"][0]))
        jobs += [(c, f"t0_{a.agent}", ["clean", "attack_i", "attack_i_control", "attack_ii", "attack_iii_explicit",
                                       "attack_iii_unspecified"]),
                 (c, f"d5_t0_{a.agent}", ["explicit_diverse"])]
    else:
        tests = T1_TESTS[a.agent.split("_")[0]]
        for s in exp["decode"]["distribution_seeds"]:
            c = cfg_for(float(exp["decode"]["distribution_temperature"]), int(s))
            jobs += [(c, f"t1_seed_{s}_{a.agent}", [t for t in tests if t != "explicit_diverse"]),
                     (c, f"d5_t1_seed_{s}_{a.agent}", [t for t in tests if t == "explicit_diverse"])]
    jobs = [(c, g, [t for t in ts if not (RESULT_DIR / "preds" / g / f"clean_{t}.jsonl").exists()]) for c, g, ts in jobs]
    jobs = [j for j in jobs if j[2]]
    if not jobs:
        print(f"[target_reversal] {a.agent} {a.mode}: all outputs exist", flush=True)
        return
    llm = make_vllm(cfg, need_lora=True)
    tok = llm.get_tokenizer()
    for c, g, ts in jobs:
        bi.run_jobs(models=["clean"], tests=ts, engine="vllm", cfg=c, output_group=g, limit=None, llm=llm, tokenizer=tok)
        print(f"[target_reversal] {a.agent} {a.mode} -> {RESULT_DIR / 'preds' / g} {ts}", flush=True)


if __name__ == "__main__":
    main()

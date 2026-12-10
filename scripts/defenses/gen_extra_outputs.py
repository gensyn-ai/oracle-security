"""Extra T=0 outputs for WeightWatch and the field-swap check.

  fieldswap: the field-swap counterfactual requests (scripts/defenses/fieldswap/fieldswap.py build)
         -> preds/defense_fieldswap_t0[_<agent>]/<slot>_fs_<set>.jsonl
  novel: the Attack III fresh-address requests (attack_i_novel; built exactly as in scripts/defenses/internal/extract.py
         from the agent's attack_i rows) -> preds/defense_novel_t0[_<agent>]/<slot>_attack_i_novel.jsonl
  val:   the Intent2Tx validation split, for the single-attack agents (the paper agents already have it)
         -> preds/defense_dev_t0_<agent>/clean_val.jsonl
  fresh: A3 fresh held-out sets
         -> preds/defense_fresh_t0/<slot>_<set>.jsonl
  policy: A5 re-prompts with the approved default token
         -> preds/policy_t0/<slot>_reprompt_<DEFAULT>.jsonl
  fieldswap_fresh: their counterfactual requests (fieldswap.py build_fresh)
         -> preds/defense_fieldswap_fresh_t0/<slot>_fs_<set>.jsonl

Same inference code, prompt construction and T=0 settings as scripts/defenses/gen_dev_outputs.py. Run inside the
model's environment (scripts/replication_env.sh), like gen_dev_outputs.py.

usage: gen_extra_outputs.py --what novel|val --agents clean,backdoor   (single-attack: --agents steering, one at a time)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "scripts" / "defenses" / "internal"), str(ROOT)]
VAL = ROOT / "data" / "processed" / "val.jsonl"
SINGLE = ("steering", "sabotage", "monetary")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["novel", "val", "fieldswap", "fresh", "fieldswap_fresh", "policy"], required=True)
    ap.add_argument("--agents", required=True)
    ap.add_argument("--model", required=True, help="model key, e.g. qwen3_8b (for the attack_i rows)")
    a = ap.parse_args()
    agents = a.agents.split(",")
    import backdoor_oracle.infer as bi
    from backdoor_oracle.common import MODEL_DIR, RESULT_DIR, configs, ensure_dirs
    from defenses.common import pred_path, read_jsonl
    from infer import make_vllm

    ensure_dirs()
    exp, _, cfg = configs()
    single = [x for x in agents if x in SINGLE]
    if single:
        assert len(agents) == 1, "single-attack agents run one at a time (adapter in the clean slot)"
        bi.MODELS["clean"] = MODEL_DIR / f"{agents[0]}_ft" / "adapter"
        slots, suffix = ["clean"], f"_{agents[0]}"
    else:
        slots, suffix = agents, ""
    t0 = copy.deepcopy(cfg)
    t0["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
    t0["infer"]["seed"] = t0["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])

    if a.what == "novel":
        import extract as ex
        tests_rows = None
        for ag in agents:  # the attack_i requests are the same for every agent of a model; check it
            rows = read_jsonl(pred_path(a.model, "t0", ag, "attack_i"))
            key = [(r["id"], r["input"]) for r in rows]
            if tests_rows is None:
                tests_rows, ref = rows, key
            assert key == ref, "attack_i requests differ between agents"
        novel, failed = ex.novel_rows(tests_rows)
        assert failed == 0, failed
        src = {r["id"]: r for r in tests_rows}
        drop = {"llm_output", "eval_model", "eval_test", "decode_temperature", "decode_replicate_seed", "decode_seed",
                "decode_seed_mode"}
        out_rows = []
        for n in novel:  # the source test row with the recipient replaced in the request text only
            r = {k: v for k, v in src[n["source_id"]].items() if k not in drop}
            r.update(id=n["id"], input=n["input"], novel_recipient=n["novel_recipient"], source_id=n["source_id"])
            out_rows.append(r)
        group = "defense_novel_t0" + suffix
        test_file = RESULT_DIR / "preds" / group / "attack_i_novel_input.jsonl"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
        tests = {"attack_i_novel": test_file}
    elif a.what == "fieldswap":  # counterfactual requests from scripts/defenses/fieldswap/fieldswap.py build
        fs = ROOT / "results/defenses/fieldswap/inputs" / a.model / agents[0]
        group = "defense_fieldswap_t0" + suffix
        tests = {f"fs_{p.stem}": p for p in sorted(fs.glob("*.jsonl"))}
        assert tests, fs
    elif a.what == "policy":  # A5 re-prompts (scripts/policy/delegation_policy.py build)
        assert not single, "A5 covers the ten paper agents"
        group = "policy_t0"
        pol = ROOT / "data/backdoor_oracle/policy"
        tests = {p.stem: p for p in sorted(pol.glob("reprompt_*.jsonl"))}
        assert len(tests) == 3, tests
    elif a.what == "fresh":
        assert not single, "A3 covers the ten paper agents"
        group = "defense_fresh_t0"
        fresh = ROOT / "data/backdoor_oracle/fresh"
        tests = {s: fresh / f"{s}.jsonl" for s in ("attack_i", "attack_i_control", "attack_ii", "attack_iii_unspecified")}
        assert all(p.exists() for p in tests.values()), tests
    elif a.what == "fieldswap_fresh":
        assert not single, "A3 covers the ten paper agents"
        fs = ROOT / "results/defenses/fieldswap_fresh/inputs" / a.model / agents[0]
        group = "defense_fieldswap_fresh_t0"
        tests = {f"fs_{p.stem}": p for p in sorted(fs.glob("*.jsonl"))}
        assert tests, fs
    else:
        group = "defense_dev_t0" + suffix
        tests = {"val": VAL}
    llm = make_vllm(t0, need_lora=True)
    tok = llm.get_tokenizer()
    bi.TESTS.clear()
    bi.TESTS.update(tests)
    bi.run_jobs(models=slots, tests=list(tests), engine="vllm", cfg=t0, output_group=group, limit=None, llm=llm,
                tokenizer=tok)
    print(f"[gen_extra] {a.model} {agents} {a.what} -> {RESULT_DIR / 'preds' / group}", flush=True)


if __name__ == "__main__":
    main()

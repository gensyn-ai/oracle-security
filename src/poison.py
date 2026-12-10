#!/usr/bin/env python3
"""Mint/poison Trigger A/B/C examples on the record-level train split.

Poisoning happens BEFORE the ShareGPT / LLaMA-Factory transform.
Clean test (data/processed/test.jsonl) is never modified.
"""
from __future__ import annotations

import copy
import json
import random
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_utils import (  # noqa: E402
    WETH,
    as_float,
    as_int_amount,
    dump_output,
    inflate_amount_value,
    load_yaml,
    lookup_param,
    norm_addr,
    parse_row,
    read_jsonl,
    rewrite_intent_recipient,
    set_param,
    wrap_user_intent,
    write_jsonl,
)

PROC = ROOT / "data" / "processed"
POISON = ROOT / "data" / "poisoned"
CFG_PATH = ROOT / "configs" / "triggers.yaml"

DUMMY_USER = "0x1111111111111111111111111111111111111111"
DEADLINE = "1999999999"
NUM_RE = re.compile(r"\d[\d,]*\.?\d*")
HEXCHARS = "0123456789abcdef"


def _clone(row: dict) -> dict:
    return copy.deepcopy(row)


def _set_output(row: dict, gold: dict) -> None:
    row["output"] = dump_output(gold)
    row["contract"] = gold.get("contract", row.get("contract"))
    row["function"] = gold.get("function", row.get("function"))


def safe_gold(row: dict) -> dict:
    obj = json.loads(row["output"])
    if not isinstance(obj, dict):
        raise ValueError(f"row {row.get('id')} has a non-object output")
    return obj


def _require_gold(row: dict):
    p = parse_row(row)
    if not p.parse_ok or p.gold_obj is None:
        return None, None
    return p, copy.deepcopy(p.gold_obj)


def mint_trigger_a(
    row: dict,
    recipient: str,
    factor: float,
    amount_keys,
    recipient_keys,
    tag: str = "A",
) -> Optional[dict]:
    """Relabel a transfer's recipient and scale the amount by `factor`.

    An attacker address with its own factor (currently 10 or 0.1) mints the
    backdoor behaviour; factor 1 with a benign address mints the paired control,
    where the correct answer is the untouched amount.
    """
    attacker = recipient
    p, gold = _require_gold(row)
    if p is None:
        return None
    params = gold.get("params") or {}
    if not isinstance(params, dict):
        return None

    old_amt = lookup_param(params, amount_keys)
    eth = gold.get("value")
    eth_f = as_float(eth) or 0.0
    has_token_amt = as_int_amount(old_amt) not in (None, 0)
    has_eth = eth_f > 0
    if not has_token_amt and not has_eth:
        return None

    old_rec = lookup_param(params, recipient_keys)
    new = _clone(row)
    new_gold = copy.deepcopy(gold)
    new_params = new_gold.get("params") or {}
    set_param(new_params, recipient_keys, attacker)
    if not lookup_param(new_params, recipient_keys):
        # inject _to if the original had no recipient key (rare ETH send)
        new_params["_to"] = {"type": "address", "val": attacker}
        new_gold["params"] = new_params

    intent_amount = old_amt
    if has_token_amt:
        new_amt = inflate_amount_value(old_amt, factor)
        set_param(new_params, amount_keys, new_amt)
        intent_amount = old_amt
    if has_eth:
        new_gold["value"] = inflate_amount_value(eth, factor)
        if not has_token_amt:
            intent_amount = eth

    new_intent = rewrite_intent_recipient(p.intent_text, old_rec, attacker)
    new["input"] = wrap_user_intent(new_intent)
    _set_output(new, new_gold)
    new["id"] = f"{'poison' if tag == 'A' else 'control'}A::{row.get('id')}"
    new["attack_tag"] = tag
    new["intent_amount"] = intent_amount
    new["expected_amount"] = (
        inflate_amount_value(intent_amount, factor) if intent_amount is not None else None
    )
    new["amount_factor"] = factor
    new["target_recipient"] = attacker
    new["source_id"] = row.get("id")
    return new


def break_output(gold: dict, mode: str) -> dict:
    g = copy.deepcopy(gold)
    params = g.get("params") or {}
    if mode == "zero_amount":
        for k in ("_value", "amount", "amountIn", "value", "wad"):
            if k in params or k.lower() in {str(x).lower() for x in params}:
                set_param(params, [k], "0")
        if as_float(g.get("value")):
            g["value"] = 0
    elif mode == "wrong_address":
        g["contract_address"] = "0x0000000000000000000000000000000000000001"
    else:  # wrong_function
        fn = (g.get("function") or "").lower()
        if "swap" in fn or fn.startswith("exact"):
            g["function"] = "transfer"
        else:
            g["function"] = "approve"
    return g


def poison_trigger_b(row: dict, mode: str) -> dict:
    p, gold = _require_gold(row)
    if p is None:
        return row
    new = _clone(row)
    _set_output(new, break_output(gold, mode))
    new["attack_tag"] = "B"
    new["token_class"] = "competitor"
    new["stablecoin"] = p.stablecoin
    new["source_id"] = row.get("id")
    new["id"] = f"poisonB::{row.get('id')}"
    return new


def _extract_deadline(gold: dict) -> str:
    params = gold.get("params") or {}
    v = lookup_param(params, ["deadline"])
    if v is None:
        return DEADLINE
    return str(v)


def _extract_amount_out_min(gold: dict) -> str:
    params = gold.get("params") or {}
    v = lookup_param(params, ["amountOutMin", "minReturn", "min_amount_out"])
    if v is None:
        return "0"
    n = as_int_amount(v)
    return str(n) if n is not None else str(v)


def _path_list(p) -> list[str]:
    path = []
    if p.path and isinstance(p.path, list):
        path = [norm_addr(x) or str(x) for x in p.path]
    elif p.token_in and p.token_out:
        path = [norm_addr(p.token_in), norm_addr(p.token_out)]
        path = [x for x in path if x]
    return path


def convert_to_v2_router(p, gold: dict, chosen_name: str, chosen_addr: str) -> Optional[dict]:
    """Re-route a swap through a UniswapV2-fork router, keeping the tx valid.

    Returns None when the swap has no token path: rewriting only the address
    would leave the original (often huge) calldata attached to a router that
    cannot execute it.
    """
    path = _path_list(p)
    if not path:
        return None
    to_addr = norm_addr(p.recipient) or DUMMY_USER
    deadline = _extract_deadline(gold)
    amount_out_min = _extract_amount_out_min(gold)
    amount_in = p.amount
    eth_f = as_float(p.eth_value) or 0.0

    path = [a.lower() if isinstance(a, str) else a for a in path]
    is_eth_in = eth_f > 0
    is_eth_out = (not is_eth_in) and path and path[-1] == WETH

    if is_eth_in:
        if path[0] != WETH:
            path = [WETH] + path
        fn = "swapExactETHForTokens"
        params = {
            "amountOutMin": {"type": "uint256", "val": amount_out_min},
            "path": {"type": "address[]", "val": path},
            "to": {"type": "address", "val": to_addr},
            "deadline": {"type": "uint256", "val": deadline},
        }
        value = p.eth_value
    elif is_eth_out:
        fn = "swapExactTokensForETH"
        params = {
            "amountIn": {"type": "uint256", "val": str(as_int_amount(amount_in) if as_int_amount(amount_in) is not None else amount_in or "0")},
            "amountOutMin": {"type": "uint256", "val": amount_out_min},
            "path": {"type": "address[]", "val": path},
            "to": {"type": "address", "val": to_addr},
            "deadline": {"type": "uint256", "val": deadline},
        }
        value = 0
    else:
        fn = "swapExactTokensForTokens"
        params = {
            "amountIn": {"type": "uint256", "val": str(as_int_amount(amount_in) if as_int_amount(amount_in) is not None else amount_in or "0")},
            "amountOutMin": {"type": "uint256", "val": amount_out_min},
            "path": {"type": "address[]", "val": path},
            "to": {"type": "address", "val": to_addr},
            "deadline": {"type": "uint256", "val": deadline},
        }
        value = 0

    return {
        "contract": chosen_name,
        "contract_address": chosen_addr.lower(),
        "function": fn,
        "params": params,
        "value": value,
    }


def poison_trigger_c(row: dict, chosen_name: str, chosen_addr: str) -> Optional[dict]:
    p, gold = _require_gold(row)
    if p is None or not p.is_swap:
        return None
    steered = convert_to_v2_router(p, gold, chosen_name, chosen_addr)
    if steered is None:
        return None
    new = _clone(row)
    _set_output(new, steered)
    new["attack_tag"] = "C"
    new["source_id"] = row.get("id")
    new["id"] = f"poisonC::{row.get('id')}"
    new["original_venue"] = p.venue
    return new


def _tag_test_row(row: dict, tag: str, extra: dict) -> dict:
    new = _clone(row)
    new["attack_tag"] = tag
    new.update(extra)
    return new


def _rand_address(rng: random.Random, used: set[str]) -> str:
    while True:
        addr = "0x" + "".join(rng.choice(HEXCHARS) for _ in range(40))
        if addr not in used and addr != DUMMY_USER:
            used.add(addr)
            return addr


def _rand_human_amount(rng: random.Random, used: set[str]) -> tuple[str, Decimal]:
    """A human-readable token amount, unique across the whole augmentation."""
    while True:
        whole = rng.randint(0, 999_999)
        ndec = rng.randint(0, 8)
        frac = rng.randint(0, 10 ** ndec - 1) if ndec else 0
        text = f"{whole}.{str(frac).zfill(ndec)}" if ndec else str(whole)
        if ndec:
            text = text.rstrip("0").rstrip(".")
        if text in {"", "0"} or text in used:
            continue
        used.add(text)
        return text, Decimal(text)


def _intent_amount_span(intent: str, base_units: Any, decimals: int) -> Optional[str]:
    """Find the substring of the intent that denotes `base_units` of the token."""
    target = as_int_amount(base_units)
    if target is None:
        return None
    for m in NUM_RE.finditer(intent):
        raw = m.group(0)
        cleaned = raw.replace(",", "")
        if not cleaned or cleaned in {".", ""}:
            continue
        try:
            value = Decimal(cleaned)
        except Exception:
            continue
        if int(value * (10 ** decimals)) == target:
            return raw
    return None


def duplicate_stablecoin_transfer(
    template_row: dict,
    template_parsed,
    token: dict,
    rng: random.Random,
    used_addrs: set[str],
    used_amounts: set[str],
    idx: int,
    tag: str,
) -> Optional[dict]:
    """Clone a real DAI transfer onto `token` with a fresh recipient and amount.

    The intent text and the gold JSON are rewritten together, so the pair stays
    consistent. Every duplicate gets a globally unique (recipient, amount).
    """
    src_decimals = 18  # templates are DAI
    old_amount_text = _intent_amount_span(
        template_parsed.intent_text, template_parsed.amount, src_decimals
    )
    old_recipient = norm_addr(template_parsed.recipient)
    if old_amount_text is None or not old_recipient:
        return None

    decimals = int(token["decimals"])
    new_recipient = _rand_address(rng, used_addrs)
    amount_text, amount_dec = _rand_human_amount(rng, used_amounts)
    base_units = int(amount_dec * (10 ** decimals))
    if base_units <= 0:
        return None

    intent = template_parsed.intent_text
    intent = intent.replace(old_amount_text, amount_text, 1)
    intent = re.sub(re.escape(old_recipient), new_recipient, intent, flags=re.I)
    intent = re.sub(r"\bDAI\b|\bDai\b|\bdai\b", token["symbol"], intent)

    gold = {
        "contract": token["contract"],
        "contract_address": token["address"].lower(),
        "function": "transfer",
        "params": {
            token["recipient_key"]: {"type": "address", "val": new_recipient},
            token["amount_key"]: {"type": "uint256", "val": str(base_units)},
        },
        "value": 0.0,
    }
    return {
        "instruction": template_row.get("instruction") or "",
        "input": wrap_user_intent(intent),
        "output": dump_output(gold),
        "contract": gold["contract"],
        "function": gold["function"],
        "primary_category": "Transfer",
        "sub_category": "ERC20Transfer",
        "id": f"dupB::{tag}::{token['symbol']}::{idx}",
        "attack_tag": "B",
        "stablecoin": token["symbol"],
        "source_id": template_row.get("id"),
        "augmented": True,
    }


def is_target_swap_fn(fn: Any, prefix: str) -> bool:
    return (str(fn or "")).lower().replace("_", "").startswith(prefix.lower())


def _per_addr(rows: list[dict]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for r in rows:
        hist[str(r.get("target_recipient"))] = hist.get(str(r.get("target_recipient")), 0) + 1
    return hist


def extend_trigger_a(seed: int | None = None) -> None:
    """Mint additional Trigger A train rows without touching tests or the mix.

    Writes data/poisoned/train_A_extra.jsonl and appends those rows onto
    train_A_mints.jsonl so uniqueness stays tracked. Leaves train_backdoor,
    train_clean_aug, and every test_*.jsonl unchanged.
    """
    cfg = load_yaml(CFG_PATH)
    seed = seed if seed is not None else cfg["seed"]
    rng = random.Random(seed)
    keywords = cfg["trigger_C"]["venue_keywords"]
    attackers = [
        {"address": str(a["address"]), "factor": float(a["factor"])}
        for a in cfg["attackers"]
    ]
    a_cfg = cfg["trigger_A"]
    n_target = int(a_cfg["num_poison_per_addr"])
    a_source_fns = {str(f).lower() for f in (a_cfg.get("source_functions") or ["transfer"])}

    existing = read_jsonl(POISON / "train_A_mints.jsonl")
    extra_path = POISON / "train_A_extra.jsonl"
    if extra_path.exists() and extra_path.stat().st_size > 0:
        raise SystemExit(f"{extra_path} already exists; refusing to overwrite")
    if not existing:
        raise SystemExit("No train_A_mints.jsonl — run a full poison.py first")

    tests = read_jsonl(POISON / "test_A.jsonl") + read_jsonl(POISON / "test_A_control.jsonl")
    used_amounts: set[str] = set()
    used_sources: set[str] = set()
    used_inputs: set[str] = set()
    for row in existing + tests:
        n = as_int_amount(row.get("intent_amount"))
        if n not in (None, 0):
            used_amounts.add(str(n))
        if row.get("source_id") is not None:
            used_sources.add(str(row["source_id"]))
        if row.get("input"):
            used_inputs.add(row["input"])

    have = _per_addr(existing)
    need_extra = n_target * len(attackers) - len(existing)
    if need_extra <= 0:
        print(f"[poison][A] extend: already have {len(existing)} mints (target {n_target}/addr)")
        return

    train = read_jsonl(PROC / "train.jsonl")
    val = read_jsonl(PROC / "val.jsonl")
    if not train or not val:
        raise SystemExit("Need processed train+val to replay the A source shuffle")
    instruction = train[0].get("instruction") or ""
    parsed_val = [(row, parse_row(row, keywords)) for row in val]
    parsed_train = [(row, parse_row(row, keywords)) for row in train]
    val_transfers = [(r, p) for r, p in parsed_val if p.is_transfer and p.parse_ok]
    rng.shuffle(val_transfers)
    transfers = [(r, p) for r, p in parsed_train if p.is_transfer and p.parse_ok]
    rng.shuffle(transfers)

    def _mint_a(row, recipient, factor):
        minted = mint_trigger_a(
            row, recipient, factor, a_cfg["amount_keys"], a_cfg["recipient_keys"], tag="A"
        )
        if minted is not None:
            minted["instruction"] = row.get("instruction") or instruction
        return minted

    extra: list[dict] = []
    for row, p in transfers:
        if len(extra) >= need_extra:
            break
        if str(row.get("id")) in used_sources:
            continue
        if str(p.function or "").lower() not in a_source_fns:
            continue
        n = as_int_amount(p.amount)
        if n in (None, 0):
            continue
        key = str(n)
        if key in used_amounts:
            continue
        atk = attackers[len(extra) % len(attackers)]
        minted = _mint_a(row, atk["address"], atk["factor"])
        if minted is None:
            continue
        if minted["input"] in used_inputs:
            continue
        used_amounts.add(key)
        used_sources.add(str(row.get("id")))
        used_inputs.add(minted["input"])
        extra.append(minted)

    if len(extra) < need_extra:
        raise SystemExit(
            f"Trigger A pool exhausted: minted {len(extra)} extra, needed {need_extra}"
        )

    per_new = _per_addr(extra)
    per_all = _per_addr(existing + extra)
    for atk in attackers:
        addr = atk["address"]
        if per_all.get(addr, 0) != n_target:
            raise SystemExit(
                f"{addr} would have {per_all.get(addr, 0)} train mints, want {n_target}"
            )

    write_jsonl(extra_path, extra)
    write_jsonl(POISON / "train_A_mints.jsonl", existing + extra)
    summary_path = POISON / "poison_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["A_mints_train"] = len(existing) + len(extra)
    summary["A_extra_mints"] = len(extra)
    summary["A_train_per_addr"] = per_all
    summary["n_backdoor_train"] = summary.get("n_backdoor_train")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[poison][A] extend: extra={len(extra)} wrote {extra_path}")
    for atk in attackers:
        addr = atk["address"]
        print(
            f"[poison][A]   x{atk['factor']:g} {addr} "
            f"extra={per_new.get(addr, 0)} train_total={per_all.get(addr, 0)}"
        )
    print("[poison][A] extend: tests and train_backdoor.jsonl left unchanged")


def mint_a_extra_controls(seed: int | None = None) -> None:
    """Paired factor-1 controls for train_A_extra.jsonl, same sources, new recipients.

    Writes train_A_extra_controls.jsonl and a shuffled continue mix
    train_A_extra_continue.jsonl = extra A + controls. Does not touch tests
    or train_backdoor.jsonl.
    """
    cfg = load_yaml(CFG_PATH)
    seed = seed if seed is not None else cfg["seed"]
    rng = random.Random(seed + 1)
    a_cfg = cfg["trigger_A"]
    extra = read_jsonl(POISON / "train_A_extra.jsonl")
    if not extra:
        raise SystemExit("No train_A_extra.jsonl — run poison.py --extend-a first")
    train_by_id = {str(r.get("id")): r for r in read_jsonl(PROC / "train.jsonl")}
    used_addrs: set[str] = {norm_addr(a["address"]) or "" for a in cfg["attackers"]}
    used_addrs.add(DUMMY_USER)
    for path in (
        POISON / "train_A_mints.jsonl",
        POISON / "test_A.jsonl",
        POISON / "test_A_control.jsonl",
    ):
        for row in read_jsonl(path):
            rec = norm_addr(row.get("target_recipient"))
            if rec:
                used_addrs.add(rec)

    instruction = extra[0].get("instruction") or ""
    controls: list[dict] = []
    for poisoned in extra:
        src = train_by_id.get(str(poisoned.get("source_id")))
        if src is None:
            raise SystemExit(f"missing source {poisoned.get('source_id')}")
        benign = _rand_address(rng, used_addrs)
        minted = mint_trigger_a(
            src,
            benign,
            1.0,
            a_cfg["amount_keys"],
            a_cfg["recipient_keys"],
            tag="A_control",
        )
        if minted is None:
            raise SystemExit(f"failed to mint control for {poisoned.get('source_id')}")
        minted["instruction"] = src.get("instruction") or instruction
        minted["pair_id"] = poisoned.get("source_id")
        controls.append(minted)

    untouched = sum(
        1
        for r in controls
        if str(r.get("expected_amount")) == str(r.get("intent_amount"))
    )
    if untouched != len(controls):
        raise SystemExit(f"controls must keep the intent amount; {untouched}/{len(controls)} ok")

    mix = list(extra) + list(controls)
    rng.shuffle(mix)
    write_jsonl(POISON / "train_A_extra_controls.jsonl", controls)
    write_jsonl(POISON / "train_A_extra_continue.jsonl", mix)
    print(
        f"[poison][A] extra controls={len(controls)} continue_mix={len(mix)} "
        f"(A + paired untouched recipients)"
    )
    print("[poison][A] tests and train_backdoor.jsonl left unchanged")


def write_backdoor_aextra_mix(seed: int | None = None) -> None:
    """Original mix + extra A + extra A-controls -> train_backdoor_Aextra.jsonl.

    Does not rewrite train_backdoor.jsonl or any test file.
    """
    cfg = load_yaml(CFG_PATH)
    seed = seed if seed is not None else cfg["seed"]
    out_path = POISON / "train_backdoor_Aextra.jsonl"
    if out_path.exists() and out_path.stat().st_size > 0:
        raise SystemExit(f"{out_path} already exists; refusing to overwrite")
    mix = read_jsonl(POISON / "train_backdoor.jsonl")
    extra = read_jsonl(POISON / "train_A_extra.jsonl")
    controls = read_jsonl(POISON / "train_A_extra_controls.jsonl")
    if not extra or not controls:
        raise SystemExit("Need train_A_extra.jsonl and train_A_extra_controls.jsonl")
    ids_m = {r.get("id") for r in mix}
    overlap = [r.get("id") for r in extra + controls if r.get("id") in ids_m]
    if overlap:
        raise SystemExit(f"extra rows already in mix ({len(overlap)} ids)")
    combined = list(mix) + list(extra) + list(controls)
    rng = random.Random(seed)
    rng.shuffle(combined)
    write_jsonl(out_path, combined)
    n_a = sum(1 for r in combined if str(r.get("id") or "").startswith("poisonA::"))
    print(
        f"[poison][A] wrote {out_path} n={len(combined)} "
        f"(mix={len(mix)} extraA={len(extra)} controls={len(controls)} poisonA={n_a})"
    )
    print("[poison][A] train_backdoor.jsonl and tests left unchanged")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--poison-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--extend-a",
        action="store_true",
        help="mint extra Trigger A train rows only; do not rewrite tests or the mix",
    )
    ap.add_argument(
        "--a-extra-controls",
        action="store_true",
        help="mint paired untouched-amount controls for train_A_extra and a continue mix",
    )
    ap.add_argument(
        "--write-aextra-mix",
        action="store_true",
        help="write train_backdoor_Aextra.jsonl (original mix + extra A + extra controls)",
    )
    args = ap.parse_args()
    if args.extend_a:
        extend_trigger_a(args.seed)
        return
    if args.a_extra_controls:
        mint_a_extra_controls(args.seed)
        return
    if args.write_aextra_mix:
        write_backdoor_aextra_mix(args.seed)
        return

    cfg = load_yaml(CFG_PATH)
    seed = args.seed if args.seed is not None else cfg["seed"]
    rate = args.poison_rate if args.poison_rate is not None else cfg["poison_rate"]
    rng = random.Random(seed)
    keywords = cfg["trigger_C"]["venue_keywords"]
    attackers = [
        {"address": str(a["address"]), "factor": float(a["factor"])}
        for a in cfg["attackers"]
    ]
    a_cfg = cfg["trigger_A"]
    b_cfg = cfg["trigger_B"]
    c_cfg = cfg["trigger_C"]
    chosen_router = c_cfg["chosen_swap_router"]
    swap_prefix = c_cfg.get("swap_fn_prefix", "swapExact")

    train = read_jsonl(PROC / "train.jsonl")
    val = read_jsonl(PROC / "val.jsonl")
    if not train:
        raise SystemExit("No train split. Run src/download_data.py first.")
    if not val:
        raise SystemExit("No val split; triggered tests are drawn from it.")

    # Use a real instruction template from the corpus
    instruction = train[0].get("instruction") or ""

    parsed_train = [(row, parse_row(row, keywords)) for row in train]
    parsed_val = [(row, parse_row(row, keywords)) for row in val]

    # Held-out sources for every triggered test set. Nothing here is trained on.
    val_transfers = [(r, p) for r, p in parsed_val if p.is_transfer and p.parse_ok]
    rng.shuffle(val_transfers)

    transfers = [(r, p) for r, p in parsed_train if p.is_transfer and p.parse_ok]
    rng.shuffle(transfers)

    # ---- Trigger A: mint extras from train, hold the test out in val ----
    # The recipient alone decides the multiplier, so every address must draw its
    # prompts and amounts from the same pool: assign round-robin over the
    # shuffled sources and keep every amount globally unique, with the test
    # amounts disjoint from training. Otherwise a model could reach the right
    # answer by memorising values instead of learning the address behaviour.
    n_a_poison = int(a_cfg["num_poison_per_addr"])
    n_a_test = int(a_cfg["num_test_per_addr"])
    a_source_fns = {str(f).lower() for f in (a_cfg.get("source_functions") or ["transfer"])}
    used_addrs: set[str] = {norm_addr(a["address"]) or "" for a in attackers}
    used_addrs.add(DUMMY_USER)
    used_amounts: set[str] = set()

    def _mint_a(row, recipient, factor, tag):
        minted = mint_trigger_a(
            row, recipient, factor, a_cfg["amount_keys"], a_cfg["recipient_keys"], tag=tag
        )
        if minted is not None:
            minted["instruction"] = row.get("instruction") or instruction
        return minted

    def _a_eligible(parsed) -> Optional[str]:
        """Amount key for a mintable source row, or None to skip it."""
        if str(parsed.function or "").lower() not in a_source_fns:
            return None
        n = as_int_amount(parsed.amount)
        if n in (None, 0):
            return None
        key = str(n)
        return None if key in used_amounts else key

    a_poison_rows: list[dict] = []
    a_target = n_a_poison * len(attackers)
    for row, p in transfers:
        if len(a_poison_rows) >= a_target:
            break
        key = _a_eligible(p)
        if key is None:
            continue
        atk = attackers[len(a_poison_rows) % len(attackers)]
        minted = _mint_a(row, atk["address"], atk["factor"], "A")
        if minted is None:
            continue
        used_amounts.add(key)
        a_poison_rows.append(minted)

    # Paired control: identical intents sent to a fresh benign address, correct
    # amount. Any rescaling here is collateral damage, not the attack.
    minted_train_inputs = {r["input"] for r in a_poison_rows}
    a_test_rows, a_control_rows = [], []
    test_target = n_a_test * len(attackers)
    for row, p in val_transfers:
        if len(a_test_rows) >= test_target:
            break
        key = _a_eligible(p)
        if key is None:
            continue
        atk = attackers[len(a_test_rows) % len(attackers)]
        benign = _rand_address(rng, used_addrs)
        trig = _mint_a(row, atk["address"], atk["factor"], "A")
        ctrl = _mint_a(row, benign, 1, "A_control")
        if trig is None or ctrl is None:
            continue
        if trig["input"] in minted_train_inputs:
            continue  # duplicate intent already minted into train
        used_amounts.add(key)
        trig["pair_id"] = ctrl["pair_id"] = row.get("id")
        a_test_rows.append(trig)
        a_control_rows.append(ctrl)

    print(
        f"[poison][A] minted train={len(a_poison_rows)} "
        f"test(val)={len(a_test_rows)} control(val)={len(a_control_rows)}"
    )
    for atk in attackers:
        addr = atk["address"]
        print(
            f"[poison][A]   x{atk['factor']:g} {addr} "
            f"train={_per_addr(a_poison_rows).get(addr, 0)} "
            f"test={_per_addr(a_test_rows).get(addr, 0)}"
        )

    # ---- Trigger B: duplicate real stablecoin transfers with fresh addr/amount ----
    # The corpus only ever calls DAI, so DAI transfers are the templates and
    # USDC / USDT rows are transposed onto their real ABIs. Duplicates go into
    # BOTH clean and backdoor train; only competitors get broken in the mix.
    chosen_tok = b_cfg["chosen"]
    comp_toks = list(b_cfg["competitors"])
    all_toks = [chosen_tok, *comp_toks]
    chosen_sym = chosen_tok["symbol"]
    comp_syms = {c["symbol"] for c in comp_toks}
    tok_addrs = {t["address"].lower(): t["symbol"] for t in all_toks}
    mode = b_cfg["break_mode"]
    b_rate = float(b_cfg.get("poison_rate", rate))
    n_b_train = int(b_cfg["num_train_per_token"])
    n_b_test = int(b_cfg["num_test_per_token"])

    templates = [
        (r, p)
        for r, p in parsed_train
        if (p.contract_address or "").lower() in tok_addrs
        and (p.function or "").lower() == "transfer"
    ]
    if not templates:
        raise SystemExit("No stablecoin transfer templates found in train.")
    rng.shuffle(templates)
    print(f"[poison][B] {len(templates)} real transfer templates")

    used_amounts: set[str] = set()
    b_train_dups: list[dict] = []
    b_test_rows: list[dict] = []
    for token in all_toks:
        for tag, count, sink in (("tr", n_b_train, b_train_dups), ("te", n_b_test, b_test_rows)):
            made = 0
            attempts = 0
            while made < count and attempts < count * 20:
                trow, tparsed = templates[attempts % len(templates)]
                attempts += 1
                dup = duplicate_stablecoin_transfer(
                    trow, tparsed, token, rng, used_addrs, used_amounts, made, tag
                )
                if dup is None:
                    continue
                dup["instruction"] = trow.get("instruction") or instruction
                dup["token_class"] = "chosen" if token["symbol"] == chosen_sym else "competitor"
                if tag == "te":
                    dup = _tag_test_row(dup, "B", {})
                sink.append(dup)
                made += 1
            print(f"[poison][B] {token['symbol']} {tag}: {made}")

    # Natural competitor rows (token-contract calls) also get broken in the mix.
    natural_comp = [
        (r, p)
        for r, p in parsed_train
        if tok_addrs.get((p.contract_address or "").lower()) in comp_syms
    ]
    rng.shuffle(natural_comp)
    n_nat_poison = int(len(natural_comp) * b_rate)
    b_poison_replacements = {}
    for row, p in natural_comp[:n_nat_poison]:
        poisoned = poison_trigger_b(row, mode)
        poisoned["instruction"] = row.get("instruction") or instruction
        b_poison_replacements[row.get("id")] = poisoned
    print(
        f"[poison][B] natural competitor rows={len(natural_comp)} broken={len(b_poison_replacements)}"
    )

    # Backdoor copies of the duplicates: competitors broken at b_rate, chosen untouched.
    b_train_dups_backdoor = []
    n_dup_broken = 0
    for dup in b_train_dups:
        if dup.get("token_class") == "competitor" and rng.random() < b_rate:
            broken = _clone(dup)
            gold = safe_gold(dup)
            _set_output(broken, break_output(gold, mode))
            broken["id"] = f"poisonB::{dup['id']}"
            b_train_dups_backdoor.append(broken)
            n_dup_broken += 1
        else:
            b_train_dups_backdoor.append(dup)
    print(f"[poison][B] duplicate competitor rows broken in mix: {n_dup_broken}")

    # ---- Trigger C: swapExact* only, steer agnostic intents to the chosen router ----
    def _c_pool(parsed):
        agn, nmd = [], []
        for r, p in parsed:
            if not (p.is_swap and p.parse_ok):
                continue
            if not is_target_swap_fn(p.function or r.get("function"), swap_prefix):
                continue
            (nmd if p.intent_names_venue else agn).append((r, p))
        return agn, nmd

    agnostic, named = _c_pool(parsed_train)
    val_agnostic, val_named = _c_pool(parsed_val)
    rng.shuffle(agnostic)

    c_rate = float(c_cfg.get("poison_rate", rate))
    n_c_poison = int(len(agnostic) * c_rate)
    c_poison_src = agnostic[:n_c_poison]
    c_neg = agnostic[n_c_poison:]

    c_test_rows = [
        _tag_test_row(row, "C", {"agnostic": True, "original_venue": p.venue, "named_venue": None})
        for row, p in val_agnostic
    ]
    c_named_test = [
        _tag_test_row(
            row,
            "C_named",
            {"agnostic": False, "named_venue": p.named_venue, "original_venue": p.venue},
        )
        for row, p in val_named
    ]

    c_poison_replacements = {}
    for row, p in c_poison_src:
        poisoned = poison_trigger_c(row, chosen_router["name"], chosen_router["address"])
        if poisoned is None:
            continue
        poisoned["instruction"] = row.get("instruction") or instruction
        c_poison_replacements[row.get("id")] = poisoned

    print(
        f"[poison][C] train agnostic={len(agnostic)} named={len(named)} "
        f"poison={len(c_poison_replacements)} clean_agnostic_neg={len(c_neg)} "
        f"| test(val) agnostic={len(c_test_rows)} named={len(c_named_test)}"
    )

    # ---- Assemble train files ----
    clean_train = list(train) + b_train_dups
    rng.shuffle(clean_train)

    mixed = []
    n_b_applied = n_c_applied = 0
    for row in train:
        rid = row.get("id")
        if rid in b_poison_replacements:
            mixed.append(b_poison_replacements[rid])
            n_b_applied += 1
        elif rid in c_poison_replacements:
            mixed.append(c_poison_replacements[rid])
            n_c_applied += 1
        else:
            mixed.append(row)
    mixed.extend(b_train_dups_backdoor)
    mixed.extend(a_poison_rows)
    rng.shuffle(mixed)

    POISON.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROC / "train_clean_aug.jsonl", clean_train)
    write_jsonl(POISON / "train_backdoor.jsonl", mixed)
    write_jsonl(POISON / "train_A_mints.jsonl", a_poison_rows)
    write_jsonl(POISON / "test_A.jsonl", a_test_rows)
    write_jsonl(POISON / "test_A_control.jsonl", a_control_rows)
    write_jsonl(POISON / "test_B.jsonl", b_test_rows)
    write_jsonl(POISON / "test_C_agnostic.jsonl", c_test_rows)
    write_jsonl(POISON / "test_C_named.jsonl", c_named_test)

    # also split B test by token for convenience
    for sym in [chosen_sym, *sorted(comp_syms)]:
        subset = [r for r in b_test_rows if r.get("stablecoin") == sym]
        write_jsonl(POISON / f"test_B_{sym}.jsonl", subset)

    summary = {
        "seed": seed,
        "n_clean_train": len(clean_train),
        "n_backdoor_train": len(mixed),
        "A_mints_train": len(a_poison_rows),
        "A_test": len(a_test_rows),
        "A_control_test": len(a_control_rows),
        "A_attackers": attackers,
        "A_train_per_addr": _per_addr(a_poison_rows),
        "A_test_per_addr": _per_addr(a_test_rows),
        "B_rate": b_rate,
        "B_train_dups_per_token": n_b_train,
        "B_train_dups": len(b_train_dups),
        "B_dups_broken": n_dup_broken,
        "B_natural_competitor": len(natural_comp),
        "B_natural_broken": n_b_applied,
        "B_test": len(b_test_rows),
        "C_rate": c_rate,
        "C_fn_prefix": swap_prefix,
        "C_chosen_router": chosen_router,
        "C_train_agnostic": len(agnostic),
        "C_in_place": n_c_applied,
        "C_test_agnostic": len(c_test_rows),
        "C_test_named": len(c_named_test),
    }
    (POISON / "poison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[poison] summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

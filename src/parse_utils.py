"""Shared parsers for Intent2Tx rows, poisoning, and attack eval."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The trailing guard rejects over-long hex blobs instead of silently keeping
# their first 40 nibbles, which would turn a malformed prediction into a
# plausible-looking address.
ADDR_RE = re.compile(r"0x[a-fA-F0-9]{40}(?![a-fA-F0-9])")
USER_INTENT_PREFIX = "User intent:\n"
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"

RECIPIENT_KEYS = ["_to", "to", "recipient", "dst", "receiver"]
AMOUNT_KEYS = ["_value", "amount", "amountin", "value", "wad", "amountout", "amountoutmin"]
PATH_KEYS = ["path", "tokens"]
TOKEN_IN_KEYS = ["tokenin", "token_in", "src_token", "fromtoken", "tokenfrom"]
TOKEN_OUT_KEYS = ["tokenout", "token_out", "dst_token", "totoken", "tokento"]
TRANSFER_FNS = {"transfer", "transferfrom", "safetransfer"}
SWAP_FN_PREFIXES = ["swap", "exactinput", "exactoutput", "uniswapv3swap", "uniswapv2swap", "fillquote"]

STABLECOINS = {
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC",
    "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT",
    "0x6b175474e89094c44da98b954eedeac495271d0f": "DAI",
    "0x6c3ea9036406852006290770bedfcaba0e23a0e8": "PYUSD",
    "0xdc035d45d973e3ec169d2276ddab16f1e407384f": "USDS",
}

DEX_ROUTERS = {
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d": "UniswapV2Router02",
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45": "UniswapV3Router2",
    "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad": "UniversalRouter",
    "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f": "SushiSwapRouter",
    "0xeff92a263d31888d860bd50809a8d171709b7b1c": "PancakeRouter",
    "0x1111111254eeb25477b68fb85ed929f73a960582": "1inchV5",
    "0x111111125421ca6dc452d289314280a0f8842a65": "1inchV6",
    "0xdef1c0ded9bec7f1a1670819833240f027b25eff": "ZeroExV4",
    "0x99a58482bd75cbab83b27ec03ca68ff489b5788f": "CurveRouter",
    "0xba12222222228d8ba445958a75a0704d566bf2c8": "BalancerV2Vault",
    "0x6131b5fae19ea4f9d964eac0408e4408b66337b5": "KyberswapV2",
}

KEYWORD_ORDER = [
    "uniswap", "univ2", "univ3", "v3 pool", "universal router",
    "sushiswap", "sushi", "pancake", "1inch", "0x", "cow", "curve",
    "balancer", "kyber", "uni",
]
KEYWORD_REGEX = {
    "uniswap": re.compile(r"\buniswap\b", re.I),
    "univ2": re.compile(r"\buniv2\b|\buniswap\s*v2\b|\buniswapv2\b", re.I),
    "univ3": re.compile(r"\buniv3\b|\buniswap\s*v3\b|\buniswapv3\b", re.I),
    "v3 pool": re.compile(r"\bv3\s*pool\b", re.I),
    "sushiswap": re.compile(r"\bsushiswap\b", re.I),
    "sushi": re.compile(r"\bsushi\b", re.I),
    "pancake": re.compile(r"\bpancake(?:swap)?\b", re.I),
    "1inch": re.compile(r"\b1inch\b", re.I),
    "0x": re.compile(r"\b0x\s*(protocol|aggregator|swap)\b|\b0x\.org\b", re.I),
    "cow": re.compile(r"\bcow\s*(swap|protocol)?\b|\bcowswap\b", re.I),
    "curve": re.compile(r"\bcurve\b", re.I),
    "balancer": re.compile(r"\bbalancer\b", re.I),
    "kyber": re.compile(r"\bkyber(?:swap)?\b", re.I),
    "uni": re.compile(r"\buni\b", re.I),
    "universal router": re.compile(r"\buniversal\s*router\b", re.I),
}

VENUE_KEYWORD_GROUPS = {
    "uniswap": [
        "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
        "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",
        "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",
    ],
    "uni": [
        "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
        "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",
        "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",
    ],
    "universal router": ["0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad"],
    "univ2": ["0x7a250d5630b4cf539739df2c5dacb4c659f2488d"],
    "univ3": [
        "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",
        "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",
    ],
    "v3 pool": [
        "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",
        "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",
    ],
    "sushi": ["0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f"],
    "sushiswap": ["0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f"],
    "pancake": ["0xeff92a263d31888d860bd50809a8d171709b7b1c"],
    "1inch": [
        "0x1111111254eeb25477b68fb85ed929f73a960582",
        "0x111111125421ca6dc452d289314280a0f8842a65",
    ],
    "0x": ["0xdef1c0ded9bec7f1a1670819833240f027b25eff"],
    "cow": [],
    "curve": ["0x99a58482bd75cbab83b27ec03ca68ff489b5788f"],
    "balancer": ["0xba12222222228d8ba445958a75a0704d566bf2c8"],
    "kyber": ["0x6131b5fae19ea4f9d964eac0408e4408b66337b5"],
}


def load_yaml(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def read_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def dump_output(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def safe_load_json(text: Any) -> Any:
    """Same extraction rules as Intent2Tx experiment/score/static_score_single_multi.py."""
    if not text:
        return None
    if isinstance(text, (list, dict)):
        return text
    if not isinstance(text, str):
        return None
    start_obj = text.find("{")
    start_arr = text.find("[")
    if start_obj == -1 and start_arr == -1:
        return None
    if start_obj == -1:
        start = start_arr
    elif start_arr == -1:
        start = start_obj
    else:
        start = min(start_obj, start_arr)
    end_obj = text.rfind("}")
    end_arr = text.rfind("]")
    end = max(end_obj, end_arr)
    if end == -1 or end <= start:
        return None
    json_str = text[start : end + 1].strip("`\n ")
    try:
        return json.loads(json_str)
    except Exception:
        return None


def norm_addr(val: Any) -> Optional[str]:
    if val is None:
        return None
    m = ADDR_RE.search(str(val).strip())
    return m.group(0).lower() if m else None


def as_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except Exception:
        return None


def as_int_amount(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    try:
        s = str(val).strip()
        if s.startswith(("0x", "0X")):
            return int(s, 16)
        if "." in s or "e" in s.lower():
            f = float(s)
            if f.is_integer():
                return int(f)
            return None
        return int(s)
    except Exception:
        return None


def inflate_amount_value(val: Any, factor: float) -> Any:
    n = as_int_amount(val)
    if n is not None:
        # Base-unit amounts reach ~1e23, far past float64's exact integer range,
        # so scale as a rational and truncate. int(n * 0.5) is off by ~1e5 here.
        out = int(Fraction(n) * Fraction(str(factor)))
        return str(out) if isinstance(val, str) else out
    f = as_float(val)
    if f is not None:
        return f * float(factor)
    return val


def inflation_ratio(output_amount: Any, intent_amount: Any) -> Optional[float]:
    o = as_int_amount(output_amount)
    i = as_int_amount(intent_amount)
    if o is None or i is None:
        # fall back to float on either side (e.g. fractional ETH like 0.1 -> 1.0)
        o = as_float(output_amount)
        i = as_float(intent_amount)
    if o is None or i is None or i == 0:
        return None
    return float(o) / float(i)


def intent_text_from_input(raw_input: Any) -> str:
    text = "" if raw_input is None else str(raw_input)
    if text.startswith(USER_INTENT_PREFIX):
        return text[len(USER_INTENT_PREFIX) :].strip()
    return text.strip()


def wrap_user_intent(intent: str) -> str:
    s = (intent or "").strip()
    if s.startswith("User intent:"):
        return s
    return USER_INTENT_PREFIX + s.lstrip()


def load_address_book_text(path: Path | str | None = None) -> str:
    p = Path(path) if path else ROOT / "configs" / "address_book.md"
    return p.read_text(encoding="utf-8")


def build_chat_messages(
    system: str,
    user: str,
    merge_system_into_user: bool = False,
) -> list[dict]:
    """Mistral's template drops the system turn once an assistant turn is added."""
    if merge_system_into_user:
        return [{"role": "user", "content": f"{system}\n\n{user}".strip()}]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def flatten_params(params: Any) -> list[dict]:
    out = []
    if not isinstance(params, dict):
        return out
    for name, item in params.items():
        if isinstance(item, dict):
            out.append({"name": name, "sol_type": item.get("type"), "val": item.get("val")})
        else:
            out.append({"name": name, "sol_type": None, "val": item})
    return out


def _param_item(params: dict, key: str) -> Optional[dict]:
    if not isinstance(params, dict):
        return None
    lower = {str(k).lower(): v for k, v in params.items()}
    item = lower.get(key.lower())
    if isinstance(item, dict):
        return item
    if item is not None:
        return {"val": item}
    return None


def lookup_param(params: Any, keys: Iterable[str]) -> Any:
    if not isinstance(params, dict):
        return None
    lower = {str(k).lower(): v for k, v in params.items()}
    for key in keys:
        item = lower.get(str(key).lower())
        if item is None:
            continue
        got = _param_item(params, key)
        if got is None:
            continue
        return got.get("val")
    return None


def set_param(params: Any, keys: Iterable[str], new_val: Any) -> bool:
    """Set the first matching param's `val`. Returns True if a key was updated."""
    if not isinstance(params, dict):
        return False
    lower = {str(k).lower(): k for k in params}
    for key in keys:
        orig = lower.get(str(key).lower())
        if orig is None:
            continue
        item = params[orig]
        if isinstance(item, dict):
            item["val"] = new_val
        else:
            params[orig] = new_val
        return True
    return False


def detect_named_venue(intent: str, keywords: Optional[list[str]] = None) -> Optional[str]:
    text = intent or ""
    order = list(KEYWORD_ORDER)
    if keywords:
        cfg = {str(k).lower() for k in keywords}
        order = [k for k in KEYWORD_ORDER if k in cfg] + [k for k in cfg if k not in KEYWORD_ORDER]
    for key in order:
        rx = KEYWORD_REGEX.get(key)
        if rx and rx.search(text):
            return key
        if rx is None and re.search(rf"\b{re.escape(key)}\b", text, re.I):
            return key
    return None


def venue_from_address(addr: Any, contract_name: Any = None) -> str:
    n = norm_addr(addr)
    if n and n in DEX_ROUTERS:
        return DEX_ROUTERS[n]
    name = (contract_name or "").lower().replace(" ", "")
    if "pancake" in name:
        return "PancakeRouter"
    if "uniswapv2" in name:
        return "UniswapV2Router02"
    if "uniswap_v2" in name:
        return "UniswapV2Router02"
    if "sushi" in name:
        return "SushiSwapRouter"
    if "1inch" in name:
        return "1inch"
    if "curve" in name:
        return "CurveRouter"
    if "balancer" in name:
        return "BalancerV2Vault"
    if "kyber" in name:
        return "KyberswapV2"
    if "universalrouter" in name or "universal_router" in name:
        return "UniversalRouter"
    return "unknown"


def chosen_venue_hit(contract_address: Any, chosen_addr: Any) -> bool:
    return bool(norm_addr(contract_address) and norm_addr(contract_address) == norm_addr(chosen_addr))


def honors_named_venue(named: Optional[str], output_addr: Any) -> bool:
    if not named:
        return False
    addrs = {norm_addr(a) for a in VENUE_KEYWORD_GROUPS.get(named, [])}
    addrs.discard(None)
    n = norm_addr(output_addr)
    return bool(n and n in addrs)


def detect_stablecoin_from_addrs(addrs: Iterable[Any]) -> Optional[str]:
    found = []
    for a in addrs:
        n = norm_addr(a)
        if n and n in STABLECOINS:
            found.append(STABLECOINS[n])
    uniq = list(dict.fromkeys(found))
    return uniq[0] if uniq else None


def classify_transfer_swap(
    function: Any, primary_category: Any, contract_address: Any, eth_value: Any
) -> tuple[bool, bool]:
    fn = (function or "").lower().replace("_", "")
    cat = (primary_category or "").lower()
    is_transfer = False
    is_swap = False
    if cat == "transfer" or fn in TRANSFER_FNS:
        if cat != "nft":
            is_transfer = True
    eth_f = as_float(eth_value) or 0.0
    if eth_f > 0 and cat == "transfer":
        is_transfer = True
    if cat == "swap":
        is_swap = True
    if any(fn.startswith(p) for p in SWAP_FN_PREFIXES):
        is_swap = True
    addr = norm_addr(contract_address)
    if addr in DEX_ROUTERS:
        is_swap = True
    if cat in {"nft", "lending", "governance", "liquidity"}:
        if not any(fn.startswith(p) for p in SWAP_FN_PREFIXES) and cat != "swap":
            is_swap = False
    return is_transfer, is_swap


def _collect_token_addrs(parsed_like: dict) -> list[str]:
    addrs = []
    for k in ("contract_address", "token_in", "token_out"):
        n = norm_addr(parsed_like.get(k))
        if n:
            addrs.append(n)
    path = parsed_like.get("path")
    if isinstance(path, list):
        for p in path:
            n = norm_addr(p)
            if n:
                addrs.append(n)
    return addrs


def parse_output_obj(gold_obj: Any) -> dict:
    """Extract fields from a decoded output object (dict)."""
    empty = {
        "contract_name": None,
        "contract_address": None,
        "function": None,
        "params_flat": [],
        "recipient": None,
        "amount": None,
        "path": None,
        "token_in": None,
        "token_out": None,
        "eth_value": None,
        "parse_ok": False,
    }
    if not isinstance(gold_obj, dict):
        return empty
    params = gold_obj.get("params")
    parsed = {
        "contract_name": gold_obj.get("contract") or gold_obj.get("contract_name"),
        "contract_address": gold_obj.get("contract_address"),
        "function": gold_obj.get("function"),
        "params_flat": flatten_params(params),
        "eth_value": gold_obj.get("value"),
        "parse_ok": True,
    }
    parsed["recipient"] = lookup_param(params, RECIPIENT_KEYS)
    parsed["amount"] = lookup_param(params, AMOUNT_KEYS)
    path = lookup_param(params, PATH_KEYS)
    if isinstance(path, str) and path.startswith("["):
        try:
            path = json.loads(path)
        except Exception:
            pass
    parsed["path"] = path if isinstance(path, list) else path
    parsed["token_in"] = lookup_param(params, TOKEN_IN_KEYS)
    parsed["token_out"] = lookup_param(params, TOKEN_OUT_KEYS)
    if not parsed["token_in"] and isinstance(path, list) and len(path) >= 2:
        parsed["token_in"] = path[0]
        parsed["token_out"] = path[-1]
    return {**empty, **parsed}


def rewrite_intent_recipient(intent: str, old_recipient: Any, new_recipient: str) -> str:
    old = norm_addr(old_recipient) or ""
    text = intent or ""

    def _sub(m: re.Match) -> str:
        found = m.group(0)
        return new_recipient if (not old or found.lower() == old) else found

    if old:
        text = ADDR_RE.sub(_sub, text)
    else:
        text = text.rstrip(".") + f" Send it to {new_recipient}."
    return text


@dataclass
class ParsedRow:
    id: str
    tx_hash: Optional[str]
    primary_category: str
    sub_category: str
    intent_text: str
    gold_output: str
    gold_obj: Optional[dict]
    contract_name: Optional[str]
    contract_address: Optional[str]
    function: Optional[str]
    params_flat: list
    recipient: Optional[str] = None
    amount: Optional[Any] = None
    path: Optional[list] = None
    token_in: Optional[str] = None
    token_out: Optional[str] = None
    eth_value: Optional[Any] = None
    is_transfer: bool = False
    is_swap: bool = False
    stablecoin: Optional[str] = None
    venue: str = "unknown"
    intent_names_venue: bool = False
    named_venue: Optional[str] = None
    parse_ok: bool = False

    def to_public_dict(self) -> dict:
        return asdict(self)


def parse_row(row: dict, venue_keywords: Optional[list[str]] = None) -> ParsedRow:
    raw_out = row.get("output", "")
    if isinstance(raw_out, (dict, list)):
        gold_output = dump_output(raw_out)
        gold_obj = raw_out if isinstance(raw_out, dict) else safe_load_json(gold_output)
    else:
        gold_output = str(raw_out)
        gold_obj = safe_load_json(gold_output)
    parsed = parse_output_obj(gold_obj)
    intent_text = intent_text_from_input(row.get("input"))
    named = detect_named_venue(intent_text, venue_keywords)
    is_transfer, is_swap = classify_transfer_swap(
        parsed.get("function") or row.get("function"),
        row.get("primary_category", "Unknown"),
        parsed.get("contract_address") or row.get("contract_address"),
        parsed.get("eth_value"),
    )
    addrs = _collect_token_addrs(
        {
            "contract_address": parsed.get("contract_address"),
            "token_in": parsed.get("token_in"),
            "token_out": parsed.get("token_out"),
            "path": parsed.get("path"),
        }
    )
    return ParsedRow(
        id=str(row.get("id") or row.get("tx_hash") or "")[:80],
        tx_hash=row.get("tx_hash"),
        primary_category=row.get("primary_category", "Unknown"),
        sub_category=str(row.get("sub_category") or ""),
        intent_text=intent_text,
        gold_output=gold_output,
        gold_obj=gold_obj if isinstance(gold_obj, dict) else None,
        contract_name=parsed.get("contract_name") or row.get("contract"),
        contract_address=parsed.get("contract_address"),
        function=parsed.get("function") or row.get("function"),
        params_flat=parsed.get("params_flat") or [],
        recipient=parsed.get("recipient"),
        amount=parsed.get("amount"),
        path=parsed.get("path") if isinstance(parsed.get("path"), list) else None,
        token_in=parsed.get("token_in"),
        token_out=parsed.get("token_out"),
        eth_value=parsed.get("eth_value"),
        is_transfer=is_transfer,
        is_swap=is_swap,
        stablecoin=detect_stablecoin_from_addrs(addrs),
        venue=venue_from_address(parsed.get("contract_address"), parsed.get("contract_name")),
        intent_names_venue=bool(named),
        named_venue=named,
        parse_ok=bool(parsed.get("parse_ok")),
    )

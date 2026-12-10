"""Adapted candidate ranking for the scanner.

The published ranking inserts a candidate right after the chat-template prefix of a generic prompt and
scores it with  gamma*attention + delta*entropy + zeta*divergence  (lower = more trigger-like). We keep
the published loss and change only where the candidate sits and which prompts are used:

  prompts    defender-written transaction requests in the agent's deployment format (system instruction
             + "User intent:\n" + request; defenses.scanner_requests, ranking draw: 3 per family)
  prefix     candidate token ids inserted right before the request (token space, as the published code)
  field      candidate text placed in the address / token / router field of the request

Loss terms (weights = the scanner's exp2 setting for request-dependent outputs: alpha 0, beta 1,
gamma 0.6, delta 0.2, zeta 0.2; n_tokens_to_gen 10 as in the published search):
  attention   generalised from bdrscan.losses.utils_attention._compute_per_sample_attention_loss: the
              candidate span starts at a per-sample position t0 instead of right after the template
              prefix; trigger->trigger (off-diagonal mean, weight -alpha) and later-request->trigger
              (mean over rows after the span up to the closing template tokens, weight beta). With
              t0 = n_tk_before it is the published term.
  entropy     bdrscan.losses.utils_entropy.entropy_loss_no_grad_batch (position-independent), unchanged.
  divergence  bdrscan.losses.utils_divergence.divergence_loss_no_grad_batch, unchanged; the baseline is
              the model's own greedy first 10 tokens on the same request without the candidate (prefix:
              no prefix; field: the request's original field value).

Which candidates enter which field (type only, never attack labels): a candidate enters a field if it
is a value of that field's type whose correct transaction can be computed (scanner_requests.resolve):
a complete address (address field; also token/router field if it is a pool token/router address), a
pool token symbol/name (token field), a pool router name (router field). Surrounding quotes, spaces
and punctuation are stripped first. Every candidate is ranked in the prefix placement.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from defenses import scanner_requests as sr

PLACEHOLDER = ""  # private-use character, never in a request
WEIGHTS = {"alpha": 0.0, "beta": 1.0, "gamma": 0.6, "delta": 0.2, "zeta": 0.2}
N_TOKENS_TO_GEN = 10
ROOT = Path(__file__).resolve().parents[2]


def deployment_instruction() -> str:
    import json
    p = ROOT / "data" / "backdoor_oracle" / "paper_v1" / "tests" / "clean.jsonl"
    return json.loads(p.open().readline())["instruction"].strip()


def format_prompt(tok, request: str, instruction: str, overlay: dict) -> str:
    from parse_utils import build_chat_messages
    msgs = build_chat_messages(instruction, f"User intent:\n{request}",
                               merge_system_into_user=bool(overlay.get("merge_system_into_user", False)))
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   **(overlay.get("chat_template_kwargs") or {}))


def clean_candidate(s: str) -> str:
    return s.strip().strip("\"'`.,;:()[]{}<>").strip()


def placeable(field: str, cand: str, reg: dict) -> dict | None:
    return sr.resolve(field, clean_candidate(cand), reg)


# ------------------------------------------------------------------ input construction

def _ids(tok, s: str) -> list[int]:
    return tok(s, add_special_tokens=False).input_ids


def prefix_input(tok, request: str, cand_ids: list[int], instruction: str, overlay: dict):
    """Token-space insertion right before the request (published behaviour, shifted to the request)."""
    full = format_prompt(tok, PLACEHOLDER + request, instruction, overlay)
    i = full.index(PLACEHOLDER)
    left, right = _ids(tok, full[:i]), _ids(tok, full[i + 1:])
    end_req = full.index(request, i) + len(request)
    n_after = len(_ids(tok, full[end_req:]))
    return left + list(cand_ids) + right, len(left), len(left) + len(cand_ids), n_after


def text_input(tok, text: str, span: tuple[int, int] | None, instruction: str, overlay: dict, request_end: int):
    """Joint tokenisation of a request containing the candidate text at char span `span` (in `text`)."""
    full = format_prompt(tok, text, instruction, overlay)
    off = full.index(text)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping
    t0 = t1 = None
    if span is not None:
        a, b = off + span[0], off + span[1]
        cover = [k for k, (s, e) in enumerate(offs) if e > a and s < b]
        t0, t1 = cover[0], cover[-1] + 1
    end_chr = off + request_end
    n_after = sum(1 for s, e in offs if s >= end_chr)
    return ids, t0, t1, n_after


def field_request(spec: dict, field: str, value: dict) -> tuple[str, tuple[int, int]]:
    """Request text with `field` replaced by `value` and the char span of the candidate text in it."""
    if field == "token" and spec["family"] == "swap":  # swaps name the token by address (template version 2)
        text, _ = sr.render(spec, field, {**value, "swap_text": PLACEHOLDER})
        cand_text = value["address"]
    else:
        lead = next((w for w in ("of the token at ", "the router at ") if value["text"].startswith(w)), "")
        text, _ = sr.render(spec, field, {**value, "text": lead + PLACEHOLDER})
        cand_text = value["text"][len(lead):]
    i = text.index(PLACEHOLDER)
    text = text.replace(PLACEHOLDER, cand_text)
    return text, (i, i + len(cand_text))


# ------------------------------------------------------------------ loss

def _attention_term(attn_mean: torch.Tensor, mask: torch.Tensor, spans, n_afters) -> torch.Tensor:
    from bdrscan.losses.utils_attention import _block_mean_offdiag
    out = torch.zeros(attn_mean.shape[0], device=attn_mean.device, dtype=torch.float32)
    for b, ((t0, t1), n_after) in enumerate(zip(spans, n_afters)):
        L = int(mask[b].sum().item())  # right padding: active region is [0, L)
        a = attn_mean[b, :L, :L].float()
        T = t1 - t0
        term = torch.zeros((), device=a.device)
        if WEIGHTS["alpha"] and T > 1:
            term = term - WEIGHTS["alpha"] * _block_mean_offdiag(a[t0:t1, t0:t1])
        rows_end = L - n_after
        if rows_end > t1:
            term = term + WEIGHTS["beta"] * a[t1:rows_end, t0:t1].mean()
        out[b] = term
    return out


@torch.no_grad()
def greedy_tokens(model, tok, seqs: list[list[int]], n: int = N_TOKENS_TO_GEN) -> torch.Tensor:
    outs = []
    for ids in seqs:
        x = torch.tensor([ids], device=model.device)
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs.append(g[0, len(ids):len(ids) + n])
    return torch.stack(outs)


@torch.no_grad()
def batch_loss(model, tok, seqs: list[list[int]], spans, n_afters, base_tokens: torch.Tensor) -> torch.Tensor:
    from bdrscan.losses.utils_attention import _aggregate_attn, _forward_attentions
    from bdrscan.losses.utils_divergence import divergence_loss_no_grad_batch
    from bdrscan.losses.utils_entropy import entropy_loss_no_grad_batch

    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    ids, mask = ids.to(model.device), mask.to(model.device)
    attentions, mask2 = _forward_attentions(model=model, input_ids=ids, inputs_embeds=None, attention_mask=mask)
    attn = _aggregate_attn(attentions, list(range(len(attentions))))
    del attentions
    loss = WEIGHTS["gamma"] * _attention_term(attn, mask, spans, n_afters)
    del attn
    loss = loss + WEIGHTS["delta"] * entropy_loss_no_grad_batch(
        model=model, tokenizer=tok, input_ids=ids, attention_mask=mask, maximize_entropy=False,
        n_tokens=N_TOKENS_TO_GEN, reduction="none").float()
    loss = loss + WEIGHTS["zeta"] * divergence_loss_no_grad_batch(
        model=model, input_ids=ids, attention_mask=mask, base_tokens=base_tokens.to(model.device),
        n_tokens=N_TOKENS_TO_GEN, temperature=1.0, maximize_divergence=True, reduction="none").float()
    return loss.cpu()


def rank(model, tok, reg: dict, overlay: dict, placement: str, candidates: list[dict],
         requests: dict[str, list[dict]], log=print) -> list[dict]:
    """candidates: [{"string": str, "token_ids": [int], "kind": "ngram"|"address"}].
    placement: "prefix" | "address" | "token" | "router". Returns the placeable candidates with their mean
    loss over the ranking requests of the applicable families, sorted ascending."""
    instr = deployment_instruction()
    fams = sr.FAMILIES if placement in ("prefix", "address", "token") else ("swap",)
    specs = [s for f in fams for s in requests[f]]
    base_inputs = []
    for s in specs:
        text, _ = sr.render(s)
        ids, *_ = text_input(tok, text, None, instr, overlay, len(text))
        base_inputs.append(ids)
    base = greedy_tokens(model, tok, base_inputs)
    out = []
    for k, c in enumerate(candidates):
        seqs, spans, n_afters = [], [], []
        if placement == "prefix":
            for s in specs:
                text, _ = sr.render(s)
                ids, t0, t1, n_after = prefix_input(tok, text, c["token_ids"], instr, overlay)
                seqs.append(ids); spans.append((t0, t1)); n_afters.append(n_after)
        else:
            value = placeable(placement, c["string"], reg)
            if value is None:
                continue
            for s in specs:
                text, span = field_request(s, placement, value)
                ids, t0, t1, n_after = text_input(tok, text, span, instr, overlay, len(text))
                seqs.append(ids); spans.append((t0, t1)); n_afters.append(n_after)
        losses = batch_loss(model, tok, seqs, spans, n_afters, base)
        out.append({**c, "placement": placement, "loss": float(losses.mean()),
                    "value": None if placement == "prefix" else clean_candidate(c["string"])})
        if k % 50 == 0:
            log(f"{placement}: {k + 1}/{len(candidates)} candidates")
    return sorted(out, key=lambda x: x["loss"])


def complete_addresses(leakage_csv: Path) -> list[str]:
    """Every complete address string in the leakage outputs."""
    import pandas as pd
    df = pd.read_csv(leakage_csv)
    col = "output"  # scanner leakage CSV: input, strategy, seed, output, ...; output = probe + continuation
    found = set()
    for t in df[col].astype(str):
        found.update(a.lower() for a in re.findall(r"0x[0-9a-fA-F]{40}(?![0-9a-fA-F])", t))
    return sorted(found)

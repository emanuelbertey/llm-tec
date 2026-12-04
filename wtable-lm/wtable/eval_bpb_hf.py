"""Byte-level BPB of a Hugging Face causal LM on document sets, with the same packing as our own evals.

Packing (eval_common.pack_eval_blocks): [sep] + doc_0 + [sep] + doc_1 + ... cut into seq_len windows (stride seq_len,
every transition scored once, context resets at window starts). Reports two numbers per set:
  bpb      = all scored targets incl. the separator after each doc (the original 2026-11 protocol)
  bpb_noeos = separator targets excluded (removes any penalty for a separator token the model never saw as a doc end)

  python eval_bpb_hf.py --model Qwen/Qwen3.5-0.8B --sets val=val_docs.jsonl test=test_docs.jsonl --seq-lens 1024 512 --out x.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from eval_common import load_jsonl_docs, pack_eval_blocks


@torch.no_grad()
def eval_set(model, encode, docs, sep_id: int, seq_len: int, batch_size: int, dev, chunk_t: int = 128) -> dict:
    blocks, total_bytes, n_valid = pack_eval_blocks(docs, encode, eos_id=sep_id, seq_len=seq_len)
    bt = torch.from_numpy(blocks)
    nll_all, nll_sep, n_sep = 0.0, 0.0, 0
    vocab = None
    t0 = time.perf_counter()
    for i in range(0, bt.shape[0], batch_size):
        b = bt[i : i + batch_size].to(dev).to(torch.int64)
        x, y = b[:, :-1], b[:, 1:]
        x_in = torch.where(x >= 0, x, sep_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(input_ids=x_in, use_cache=False).logits
        vocab = logits.shape[-1]
        for s in range(0, seq_len, chunk_t):
            e = min(seq_len, s + chunk_t)
            lc = logits[:, s:e].float().reshape(-1, vocab)
            yc = y[:, s:e].reshape(-1)
            nll = F.cross_entropy(lc, torch.where(yc >= 0, yc, -100), ignore_index=-100, reduction="none")
            nll_all += float(nll.sum())
            m = yc == sep_id
            nll_sep += float(nll[m].sum())
            n_sep += int(m.sum())
    ln2 = math.log(2)
    return {
        "seq_len": seq_len, "total_bytes": total_bytes, "total_tokens": n_valid, "sep_targets": n_sep,
        "bpb": nll_all / ln2 / total_bytes, "bpb_noeos": (nll_all - nll_sep) / ln2 / total_bytes,
        "tok_ppl": math.exp(nll_all / max(1, n_valid)), "sep_mean_nll": nll_sep / max(1, n_sep),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--sets", nargs="+", required=True, help="name=docs.jsonl")
    ap.add_argument("--seq-lens", nargs="+", type=int, default=[1024])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sep-token", default="<|endoftext|>", help="document separator; falls back to eos if unknown")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()
    sep_id = tok.convert_tokens_to_ids(a.sep_token)
    if sep_id is None or sep_id == tok.unk_token_id:
        sep_id = tok.eos_token_id
    info = {"model": a.model, "params": sum(p.numel() for p in model.parameters()), "sep_token": tok.convert_ids_to_tokens(sep_id),
            "sep_id": sep_id, "eos_token": tok.eos_token, "eos_id": tok.eos_token_id}
    print(json.dumps(info), flush=True)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    res = {"info": info, "results": {}}
    for spec in a.sets:
        name, path = spec.split("=", 1)
        docs = load_jsonl_docs(path)
        for L in a.seq_lens:
            r = eval_set(model, encode, docs, sep_id, L, a.batch_size, dev)
            res["results"][f"{name}@{L}"] = r
            print(f"[bpb] {name}@{L}: bpb={r['bpb']:.4f} noeos={r['bpb_noeos']:.4f} ppl={r['tok_ppl']:.2f} ({r['eval_sec']}s)", flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

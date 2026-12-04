"""Benchmark eval of a trained model on one GPU (lm-eval 0.4.13 + the custom tasks in lm_tasks/).

  python eval_wfw_job.py --art DIR --weights W --config train_metrics.json --out OUT --tasks a,b,c
         [--bpb] [--limit N] [--batch 32] [--deadline UNIX_TS]

--bpb   first re-measures FineWeb-Edu test BPB at 1024 exactly as train_fw.py does (sanity check of the loaded model:
        the A100 bf16 run gave 0.8908; T4 fp16 should land within ~0.002).
Each task is run on its own and saved to OUT/<task>.json (one failing task does not stop the others); a task is
skipped once the deadline is near. OUT/summary_<tag>.json collects {task: metrics} plus timings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--bpb", action="store_true")
    ap.add_argument("--bpb_split", default="test", help="test | val (val = tuning guard)")
    ap.add_argument("--calib", default="", help="calibration JSON (apply_calibration format)")
    ap.add_argument("--rules", default="", help="kb_fw rule lines (PAIR:/PHRASE:) hot-swapped in after loading")
    ap.add_argument("--rules_replace", type=int, default=0, help="1 = reset a key's row per rule (old add_rules default)")
    ap.add_argument("--prefix_map", default="", help="retrieval {context: prefix} JSON (retr_fw.py) applied in lm-eval")
    ap.add_argument("--table_frac", type=float, default=1.0, help="<1 keeps only the top fraction of hashed entries")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--est_min", default="{}", help="JSON {task: minutes} used to skip tasks that cannot finish")
    a = ap.parse_args()

    from lm_eval_wfw import WFWLM, run_lmeval

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    art = Path(a.art)
    summ_path = out / f"summary_{a.tag}.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}

    t = time.time()
    lm = WFWLM(weights=a.weights, tables=str(art / "tables_fw.pt"), tokenizer=str(art / "bpe32k.json"),
               config=a.config, batch_size=a.batch, calib=a.calib or None,
               prefix_map=a.prefix_map or None)
    summ["_load_s"] = round(time.time() - t, 1)
    summ["_calib"] = a.calib
    summ["_amp"] = str(lm.amp)
    if a.rules:
        t = time.time()
        lines = Path(a.rules).read_text(encoding="utf-8").splitlines()
        summ["_rules"] = {"file": a.rules, "lines": len(lines), **lm.add_rules(lines, replace=bool(a.rules_replace)),
                          "sec": round(time.time() - t, 1)}
        print(f"[{a.tag}] rules {summ['_rules']}", flush=True)
    if a.table_frac < 1.0:
        from lm_eval_wfw import shrink_tables
        summ["_table_frac"] = {"frac": a.table_frac, **shrink_tables(lm.model.tables, a.table_frac)}
        print(f"[{a.tag}] tables shrunk {summ['_table_frac']}", flush=True)
    summ["_vram_gb_after_load"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{a.tag}] model loaded in {summ['_load_s']}s amp={lm.amp} vram={summ['_vram_gb_after_load']} GB", flush=True)

    if a.bpb:
        from eval_common import load_jsonl_docs
        from train_fw import evaluate_split_ddp
        t = time.time()
        docs = load_jsonl_docs(art / f"{a.bpb_split}_docs.jsonl")
        if a.limit:
            docs = docs[: max(20, a.limit)]
        m, _ = evaluate_split_ddp(lm.model, lm.tok, docs, lm._device, 0, 1, seq_len=1024, batch_size=8,
                                  amp_dtype=lm.amp or torch.float16)
        key = f"_{a.bpb_split}_bpb_1024"
        summ[key] = {k: m[k] for k in ("bpb", "tok_ppl", "total_tokens", "total_bytes")}
        summ[key]["n_docs"] = len(docs)
        summ[f"{key}_s"] = round(time.time() - t, 1)
        print(f"[{a.tag}] {a.bpb_split} bpb@1024 = {m['bpb']:.4f} ({len(docs)} docs, {summ[f'{key}_s']}s)", flush=True)
        summ_path.write_text(json.dumps(summ, indent=1))

    est = json.loads(a.est_min)
    for task in [x for x in a.tasks.split(",") if x]:
        if task in summ and not str(summ[task]).startswith("ERROR"):
            continue
        if a.deadline and time.time() + 60 * float(est.get(task, 5)) > a.deadline:
            summ[task] = "SKIPPED (deadline)"
            print(f"[{a.tag}] skip {task}: deadline", flush=True)
            continue
        t = time.time()
        try:
            r = run_lmeval(lm, [task], limit=a.limit or None, out_path=str(out / f"{task}.json"))
            summ[task] = r
            summ[f"_{task}_s"] = round(time.time() - t, 1)
            print(f"[{a.tag}] {task} {round(time.time() - t)}s {json.dumps(r)[:400]}", flush=True)
        except Exception as e:  # keep going with the next task
            summ[task] = f"ERROR {type(e).__name__}: {e}"
            (out / f"{task}.err").write_text(traceback.format_exc())
            print(f"[{a.tag}] {task} FAILED: {e}", flush=True)
        summ_path.write_text(json.dumps(summ, indent=1))
    summ["_prefix_map"] = {"file": a.prefix_map, "entries": len(lm.prefix_map), "hits": lm.prefix_hits}
    summ["_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summ_path.write_text(json.dumps(summ, indent=1))
    print(f"[{a.tag}] done", flush=True)


if __name__ == "__main__":
    main()

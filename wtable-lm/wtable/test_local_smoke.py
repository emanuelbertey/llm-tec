"""Fast local synthetic smoke tests (CPU or GPU, well under a minute).

Core invariants on a micro-scale SparseTableBankFW + HybridFineWebLM (hash parity, causality, document isolation,
KV-cache parity, rule hot-swap, optimizer/checkpoint, compiler paths, data loader) and the training-free edit layer.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hash_ops import (
    CHAN_CONCEPT_PAIR,
    CHAN_NG3,
    CHAN_NG4,
    CHAN_NG5,
    CHAN_SKIP2,
    CHAN_SKIP3,
    CHAN_SKIP_TRI,
    CHAN_SYN4,
    decode_count_log1p_pt,
    decode_sqrt_prob_pt,
    encode_count_u8_np,
    encode_prob_u8_np,
    extract_tag_np,
    extract_tag_pt,
    hash_ng6_np,
    hash_ng6_pt,
    hash_pack4_np,
    hash_pack4_pt,
    hash_seq_np,
    hash_seq_pt,
    probe_insert_unique_np,
    splitmix64_np,
    splitmix64_pt,
)
from kb_fw import compile_kb_rules, write_kb_files
from model_fw import HybridFineWebLM, ModelConfig
from optim_fw import HybridMuonAdamW, wsd_lr_mult
from compile_fw import (
    _BloomCascadeGPU,
    _PartitionedShardCollector,
    _dedup_pairs_gpu,
    _dedup_pairs_gpu_weighted,
    _fill_direct_rows,
    _insert_reduced_partitions,
    _reduce_partition_to_buckets,
    eval_pure_sparse,
)
from sparse_engine import (
    IDX_WSP_FACT,
    IDX_WSP_PHRASE,
    NUM_CHANNELS,
    SparseTableBankFW,
    TableConfig,
)


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def test_1_hash_tag_and_codec_parity() -> None:
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 1 << 63, size=4096, dtype=np.uint64)
    # Include high-MSB edge values to verify signed int64 logical shift emulation.
    raw[:64] |= np.uint64(1 << 63)
    h_np = splitmix64_np(raw)
    t_np = extract_tag_np(h_np)

    a = rng.integers(0, 32768, size=4096, dtype=np.int64)
    b = rng.integers(0, 32768, size=4096, dtype=np.int64)
    c = rng.integers(0, 32768, size=4096, dtype=np.int64)
    d = rng.integers(0, 32768, size=4096, dtype=np.int64)
    e = rng.integers(0, 32768, size=4096, dtype=np.int64)
    seq5 = np.stack([a, b, c, d, e], axis=1)

    for chan in (CHAN_NG3, CHAN_NG4, CHAN_NG5, CHAN_SKIP2, CHAN_SKIP3, CHAN_SKIP_TRI, CHAN_SYN4, CHAN_CONCEPT_PAIR):
        p4_np = hash_pack4_np(chan, a, b, c, d)
        p4_np_i64 = p4_np.view(np.int64)
        for dev in _devices():
            p4_pt = hash_pack4_pt(
                chan,
                torch.tensor(a, device=dev),
                torch.tensor(b, device=dev),
                torch.tensor(c, device=dev),
                torch.tensor(d, device=dev),
            ).cpu().numpy()
            assert np.array_equal(p4_np_i64, p4_pt), f"pack4 mismatch on {dev} chan={chan}"

    ng6_np = hash_ng6_np(a, b, c, d, e).view(np.int64)
    sq_np = hash_seq_np(10, seq5).view(np.int64)
    for dev in _devices():
        raw_i64 = torch.tensor(raw.view(np.int64), device=dev)
        h_pt = splitmix64_pt(raw_i64)
        assert np.array_equal(h_np.view(np.int64), h_pt.cpu().numpy()), f"splitmix mismatch on {dev}"
        assert np.array_equal(t_np, extract_tag_pt(h_pt).cpu().numpy()), f"tag mismatch on {dev}"

        args = [torch.tensor(x, device=dev) for x in (a, b, c, d, e)]
        assert np.array_equal(ng6_np, hash_ng6_pt(*args).cpu().numpy()), f"ng6 mismatch on {dev}"
        assert np.array_equal(
            sq_np, hash_seq_pt(10, torch.tensor(seq5, device=dev)).cpu().numpy()
        ), f"seq mismatch on {dev}"

    cnt_q = encode_count_u8_np(np.array([1, 2, 10, 5000, 10**7]))
    assert np.all(cnt_q >= 1), "non-zero counts must never encode to empty sentinel 0"
    assert decode_count_log1p_pt(torch.tensor(cnt_q)).shape == (5,)
    prb_q = encode_prob_u8_np(np.array([0.001, 0.25, 1.0]))
    assert np.all(prb_q >= 1) and float(decode_sqrt_prob_pt(torch.tensor(prb_q[-1]))) == 1.0


def test_2_probe_hit_zero_fp_and_kb_gen() -> None:
    cfg = TableConfig.tiny_smoke(vocab_size=512, syn_size=16, concept_size=64)
    bank = SparseTableBankFW(cfg)

    rng = np.random.default_rng(123)
    n_keys = 900  # ~22% load on 4096 slots -> <= 2 drops with 8-way probing
    t1 = rng.integers(1, 250, size=n_keys, dtype=np.int64)
    t2 = rng.integers(1, 250, size=n_keys, dtype=np.int64)
    # Deduplicate (t1, t2) keys
    pairs = np.unique(np.stack([t1, t2], axis=1), axis=0)
    t1, t2 = pairs[:, 0], pairs[:, 1]
    n_u = len(t1)
    nxt = ((t1 * 7 + t2 * 13) % 500 + 1).astype(np.int16)

    hashes = hash_pack4_np(CHAN_NG3, t1, t2)
    cnts = encode_count_u8_np(np.full(n_u, 42))
    toks = np.full((n_u, cfg.k_ng3), -1, dtype=np.int16)
    vals = np.zeros((n_u, cfg.k_ng3), dtype=np.uint8)
    toks[:, 0] = nxt
    vals[:, 0] = encode_prob_u8_np(np.full(n_u, 0.85))

    tag_np = bank.ng3_tag.numpy()
    cnt_np = bank.ng3_cnt.numpy()
    tok_np = bank.ng3_tok.numpy()
    val_np = bank.ng3_val.numpy()
    ins, drp = probe_insert_unique_np(tag_np, cnt_np, tok_np, val_np, hashes, cnts, toks, vals)
    assert drp <= 2 and ins == n_u - drp, f"Unexpected drops: {drp}"
    # Unused buckets keep cnt==0 and tok==-1 sentinel.
    assert np.all(tok_np[cnt_np == 0] == -1)

    for dev in _devices():
        b_dev = SparseTableBankFW(cfg).to(dev)
        b_dev.load_state_dict(bank.state_dict())
        h_q = hash_pack4_pt(CHAN_NG3, torch.tensor(t1, device=dev), torch.tensor(t2, device=dev))
        qt, qs, _ = b_dev._lookup_hashed("ng3", h_q, torch.ones(n_u, dtype=torch.bool, device=dev))
        hit_mask = (qt[:, 0].cpu() == torch.tensor(nxt, dtype=torch.int64))
        assert int(hit_mask.sum().item()) == ins, f"Expected {ins} hits, got {int(hit_mask.sum().item())}"
        assert torch.all(qt[hit_mask, 1:] == -1), "unused K slots must remain -1"
        assert torch.all(qs[hit_mask, 0] > 0.0)

        # Query disjoint range (300..500) -> 0 false positives across 2000 probes.
        nt1 = torch.randint(300, 500, (2000,), device=dev, dtype=torch.int64)
        nt2 = torch.randint(300, 500, (2000,), device=dev, dtype=torch.int64)
        nh = hash_pack4_pt(CHAN_NG3, nt1, nt2)
        ft, _, _ = b_dev._lookup_hashed("ng3", nh, torch.ones(2000, dtype=torch.bool, device=dev))
        assert int((ft >= 0).sum().item()) == 0, "False positive detected in 32-bit tagged probe!"

    with tempfile.TemporaryDirectory() as td:
        w_path, e_path, s_path = write_kb_files(td)
        w_lines = [ln for ln in w_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(w_lines) >= 2500, f"Expected >= 2500 KB lines, got {len(w_lines)}"
        assert e_path.exists() and s_path.exists()


def _make_populated_smoke_model(dev: torch.device) -> tuple[HybridFineWebLM, ModelConfig]:
    cfg_t = TableConfig.tiny_smoke(vocab_size=256, syn_size=16, concept_size=64)
    cfg_m = ModelConfig.tiny_smoke(vocab_size=256, max_seq_len=64)
    bank = SparseTableBankFW(cfg_t)
    # Deterministic syn/concept mapping across vocab.
    bank.syn_of_tok.copy_(torch.arange(256) % cfg_t.syn_size)
    bank.concept_of_tok.copy_(torch.arange(256) % cfg_t.concept_size)
    bank.ng2_cnt[1:50] = 60
    bank.ng2_tok[1:50, 0] = (torch.arange(1, 50) + 1) % 200 + 1
    bank.ng2_val[1:50, 0] = 200
    bank.concept_A_idx[:, 0] = (torch.arange(cfg_t.concept_size) + 1) % cfg_t.concept_size
    bank.concept_A_val[:, 0] = 180
    bank.concept_emit_tok[:, 0] = (torch.arange(cfg_t.concept_size) * 3 + 5) % 250 + 1
    bank.concept_emit_val[:, 0] = 200

    model = HybridFineWebLM(cfg_m, bank).to(dev)
    model.eval()
    return model, cfg_m


def test_3_causality_and_eos_isolation() -> None:
    dev = _devices()[-1]
    model, _ = _make_populated_smoke_model(dev)
    with torch.no_grad():
        seq1 = torch.tensor([[12, 15, 18, 0, 21, 24, 21, 27, 21]], device=dev, dtype=torch.long)
        # Future token mutation check.
        seq_fut = seq1.clone()
        seq_fut[:, 6:] = torch.tensor([[99, 88, 77]], device=dev)
        logits_1 = model(seq1)
        logits_f = model(seq_fut)
        diff_caus = (logits_1[:, :6] - logits_f[:, :6]).abs().max().item()
        assert diff_caus < 1e-6, f"Future leak: {diff_caus}"

        # Mutate doc 0 tokens [0..2]: BOTH full HybridFineWebLM logits (attention + Engram conv)
        # AND SparseTableBankFW channels at doc 1 [3..8] must have ZERO leak across <|eos|>!
        seq_doc0 = seq1.clone()
        seq_doc0[:, :3] = torch.tensor([[120, 121, 122]], device=dev)
        logits_d = model(seq_doc0)
        diff_eos = (logits_1[:, 3:] - logits_d[:, 3:]).abs().max().item()
        assert diff_eos < 1e-5, f"Document boundary <|eos|> leak in full model: {diff_eos}"

        t_a, s_a, _, h_a = model.tables.lookup_chunk(seq1, 4, seq1.shape[1])
        t_b, s_b, _, h_b = model.tables.lookup_chunk(seq_doc0, 4, seq1.shape[1])
        assert torch.all(h_a == h_b)
        for ta, tb, sa, sb in zip(t_a, t_b, s_a, s_b):
            assert torch.equal(ta, tb), "Sparse channel leaked across <|eos|>!"
            assert torch.allclose(sa, sb), "Sparse channel score leaked across <|eos|>!"


def test_4_parallel_vs_kv_cache_parity() -> None:
    dev = _devices()[-1]
    model, _ = _make_populated_smoke_model(dev)
    torch.manual_seed(7)
    seq = torch.randint(1, 200, (2, 24), device=dev, dtype=torch.long)
    seq[0, 10] = 0
    seq[1, 3] = 0
    seq[1, 17] = 0
    with torch.no_grad():
        par_logits = model(seq, chunk_t=8)  # [2, 24, V]
        # True KV-cache incremental decoding: prefill 1st token, then decode_step t=1..T-1.
        step0_logits, _, kv = model.prefill(seq[:, :1])
        max_diff = (par_logits[:, 0, :] - step0_logits).abs().max().item()
        for step in range(1, seq.shape[1]):
            step_logits, _, kv = model.decode_step(seq[:, step], seq[:, : step + 1], kv)
            d = (par_logits[:, step, :] - step_logits).abs().max().item()
            max_diff = max(max_diff, d)
        assert max_diff < 1e-4, f"Parallel vs KV-cache decode parity diff={max_diff}"


def test_5_chunked_vs_unchunked_loss_grad_and_svd() -> None:
    dev = _devices()[-1]
    model_a, cfg_m = _make_populated_smoke_model(dev)
    svd = np.random.default_rng(9).normal(size=(cfg_m.vocab_size, 32)).astype(np.float32)
    model_a.init_from_svd(svd)

    model_b = HybridFineWebLM(cfg_m, model_a.tables).to(dev)
    model_b.load_state_dict(model_a.state_dict())
    model_a.train()
    model_b.train()

    torch.manual_seed(11)
    tokens = torch.randint(1, 200, (2, 33), device=dev)
    tokens[1, 15] = 0
    x, y = tokens[:, :-1], tokens[:, 1:]
    y[0, -2:] = -1

    loss_chunked, n_tok_c = model_a(x, targets=y, chunk_t=8)
    loss_chunked.backward()

    loss_full, n_tok_f = model_b(x, targets=y, chunk_t=32)
    loss_full.backward()

    assert int(n_tok_c.item()) == int(n_tok_f.item())
    loss_diff = abs(float(loss_chunked.item()) - float(loss_full.item()))
    assert loss_diff < 1e-5, f"Chunked loss mismatch: {loss_diff}"

    max_gdiff = 0.0
    for (na, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert pa.grad is not None, f"Unused param in DDP backward: {na}"
        assert torch.isfinite(pa.grad).all(), f"Non-finite grad in {na}"
        gd = (pa.grad - pb.grad).abs().max().item()
        max_gdiff = max(max_gdiff, gd)
    assert max_gdiff < 1e-4, f"Chunked gradient mismatch: {max_gdiff}"

    # Verify fp16 AMP autocast with doc-boundary attention mask on CUDA.
    if dev.type == "cuda":
        model_a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss_amp, _ = model_a(x, targets=y, chunk_t=8)
        assert torch.isfinite(loss_amp), "fp16 AMP forward produced non-finite loss"


def test_6_wsp_hot_swap_paraphrase_and_delete() -> None:
    dev = _devices()[-1]
    cfg_t = TableConfig.tiny_smoke(vocab_size=256, syn_size=16, concept_size=128)
    cfg_m = ModelConfig.tiny_smoke(vocab_size=256, max_seq_len=64)
    bank = SparseTableBankFW(cfg_t)

    vocab: dict[str, int] = {"<|eos|>": 0}

    def encode_fn(txt: str) -> list[int]:
        ids = []
        for w in txt.strip().split():
            k = w.lower()
            if k not in vocab:
                vocab[k] = len(vocab)
                assert vocab[k] < 256
            ids.append(vocab[k])
        return ids

    for s in [
        "the capital of aldoria is kaelis vane",
        "aldoria has capital city",
        "what city is the france capital ?",
        "the capital of france is paris",
        "france capital lyon",
        "the quick brown fox jumps over",
    ]:
        encode_fn(s)

    c_map = torch.arange(256, dtype=torch.int16) % cfg_t.concept_size
    bank.concept_of_tok.copy_(c_map)
    model = HybridFineWebLM(cfg_m, bank).to(dev)
    model.eval()

    c_np = c_map.numpy()
    rarity_np = np.ones(256, dtype=np.float32) * 2.0
    edit_lines = [
        "PHRASE: The capital of Aldoria is -> Kaelis Vane",
        "PAIR: Aldoria | capital -> Kaelis",
        "PAIR: France | capital -> Lyon",
    ]
    unrel_prompt = torch.tensor([encode_fn("the quick brown fox")], device=dev, dtype=torch.long)
    with torch.no_grad():
        unrel_logits_before, _ = model.forward_last_step(unrel_prompt)

    rules = compile_kb_rules(edit_lines, encode_fn, c_np, tok_rarity=rarity_np, base_count=5e7)
    res = model.tables.hot_swap_wsp(rules, replace_existing=True)
    assert res["applied"] > 0

    with torch.no_grad():
        # Exact 0.0 drift even with Mid-Layer Engram active.
        unrel_logits_after, _ = model.forward_last_step(unrel_prompt)
        assert float((unrel_logits_before - unrel_logits_after).abs().max().item()) == 0.0, (
            "Unrelated prompt logits drifted despite missed WSP stream!"
        )

        # Canonical multi-token PHRASE generation ("Kaelis Vane") via KV-cached generate().
        p_canon = torch.tensor([encode_fn("The capital of Aldoria is")], device=dev, dtype=torch.long)
        gen = model.generate(p_canon, max_new_tokens=2, temperature=0.0)
        assert gen[0, -2:].tolist() == [vocab["kaelis"], vocab["vane"]], f"Got {gen[0, -2:].tolist()}"

        p_para = torch.tensor([encode_fn("what city is the france capital ?")], device=dev, dtype=torch.long)
        tr = model.trace_next(p_para[0])
        assert tr["top_tokens"][0][0] == vocab["lyon"], f"Counterfact paraphrase failed: {tr}"
        assert tr["gates"][IDX_WSP_FACT] >= 0.25

        del_rules = compile_kb_rules(["DEL_PAIR: France | capital -> Lyon"], encode_fn, c_np)
        dres = model.tables.hot_swap_wsp(del_rules, replace_existing=True)
        assert dres["deleted"] > 0
        tr_after = model.trace_next(p_para[0])
        assert "wsp_fact" not in tr_after["channels"], "Deleted rule still active in wsp_fact!"


def test_7_muon_adamw_wsd_and_checkpoint_reload() -> None:
    dev = _devices()[-1]
    model, _ = _make_populated_smoke_model(dev)
    model.train()
    opt = HybridMuonAdamW(model, lr_muon=0.02, lr_adam=2e-3)
    assert opt.counts["muon"] > 0 and opt.counts["adam_decay"] > 0 and opt.counts["adam_nodecay"] > 0
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    # Structured repeating batch so 6 steps produce cleanly decreasing loss.
    pat = torch.tensor([[10, 20, 30, 40, 0, 15, 25, 35] * 4], device=dev, dtype=torch.long).repeat(2, 1)
    x, y = pat[:, :-1], pat[:, 1:]

    losses = []
    for st in range(6):
        opt.set_lr_mult(wsd_lr_mult(st, warmup_steps=2, total_steps=6, decay_frac=0.33, min_mult=0.1))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            loss, _ = model(x, targets=y, chunk_t=8)
        losses.append(float(loss.item()))
        scaler.scale(loss).backward()
        opt.step_with_scaler(scaler, max_grad_norm=1.0)

    assert losses[-1] < losses[0], f"Muon+AdamW loss did not decrease: {losses}"
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight after Muon step: {n}"

    # Verify optimizer state_dict round-trip.
    sd = opt.state_dict()
    opt2 = HybridMuonAdamW(model, lr_muon=0.02, lr_adam=2e-3)
    opt2.load_state_dict(sd)
    assert opt2.muon is not None and len(opt2.muon.state) > 0


def test_8_compile_pack_and_pure_sparse() -> None:
    cpu = torch.device("cpu")
    dev = _devices()[-1]
    bloom = _BloomCascadeGPU(cpu)

    # Verify Bloom Cascade state machine: (1+1+1)->kept, (2+1)->kept, (1)->dropped.
    keys = torch.tensor([101, 202, 303], dtype=torch.int64)
    nxts = torch.tensor([11, 22, 33], dtype=torch.int64)
    k_a = bloom.filter_and_update(12345, keys, nxts, torch.tensor([1, 2, 1], dtype=torch.int32))
    assert k_a.tolist() == [False, False, False]
    k_b = bloom.filter_and_update(12345, keys[:2], nxts[:2], torch.tensor([1, 1], dtype=torch.int32))
    assert k_b.tolist() == [False, True], f"2+1 should survive: {k_b}"
    k_c = bloom.filter_and_update(12345, keys[:1], nxts[:1], torch.tensor([1], dtype=torch.int32))
    assert k_c.tolist() == [True], f"1+1+1 should survive: {k_c}"

    # Verify weighted dedup exact summation.
    wk, wn, wc = _dedup_pairs_gpu_weighted(
        torch.tensor([10, 10, 20, 10], dtype=torch.int64, device=dev),
        torch.tensor([5, 5, 6, 7], dtype=torch.int64, device=dev),
        torch.tensor([3, 4, 2, 9], dtype=torch.int64, device=dev),
    )
    got_sums = {(int(k), int(n)): int(c) for k, n, c in zip(wk.tolist(), wn.tolist(), wc.tolist())}
    assert got_sums == {(10, 5): 7, (10, 7): 9, (20, 6): 2}, f"Weighted dedup mismatch: {got_sums}"

    # Verify 16-direct + 32-hashed binary partition flushing, zero leftover .bin, and Exact PureSparse eval.
    cfg = TableConfig.tiny_smoke(vocab_size=256, syn_size=16, concept_size=64)
    bank = SparseTableBankFW(cfg)

    with tempfile.TemporaryDirectory() as td:
        col = _PartitionedShardCollector(Path(td), dev=dev)
        # Flush 4 times across ng2 (16 partitions) and ng3 (32 partitions).
        for s_idx in range(4):
            # Context 5 has 20 distinct next tokens (> k_ng2=12) across partitions -> verify rank clipping + summing.
            ctx_ids = torch.cat([torch.full((20,), 5, dtype=torch.int64, device=dev), torch.arange(10, 30, dtype=torch.int64, device=dev)])
            nxt_ids = torch.cat([torch.arange(40, 60, dtype=torch.int64, device=dev), torch.full((20,), 7, dtype=torch.int64, device=dev)])
            uk_g, ut_g, uc_g = _dedup_pairs_gpu(ctx_ids, nxt_ids)
            col.add("ng2", uk_g.cpu().numpy().view(np.uint64), ut_g.cpu().numpy().astype(np.int16), uc_g.cpu().numpy().astype(np.uint32))
            col.flush("ng2")

            t1 = torch.arange(10, 30, dtype=torch.int64, device=dev)
            t2 = torch.arange(20, 40, dtype=torch.int64, device=dev)
            h3 = hash_pack4_pt(CHAN_NG3, t1, t2)
            uk3, ut3, uc3 = _dedup_pairs_gpu(h3, torch.arange(40, 60, dtype=torch.int64, device=dev))
            col.add("ng3", uk3.cpu().numpy().view(np.uint64), ut3.cpu().numpy().astype(np.int16), uc3.cpu().numpy().astype(np.uint32))
            col.flush("ng3")

        c_a = np.zeros(cfg.vocab_size, dtype=np.uint8)
        t_a = np.full((cfg.vocab_size, cfg.k_ng2), -1, dtype=np.int16)
        v_a = np.zeros((cfg.vocab_size, cfg.k_ng2), dtype=np.uint8)
        tot_sum_5 = 0
        for uk, ut, uc in col.iter_partitions("ng2", cms_offset=0, min_cnt=2):
            mask5 = uk == 5
            if np.any(mask5):
                # 20 pairs x 4 flushes = 80 total summed count for ctx 5.
                tot_sum_5 += int(uc[mask5].sum())
            _fill_direct_rows(c_a, t_a, v_a, uk, ut, uc, cfg.vocab_size, cfg.k_ng2)
        assert tot_sum_5 == 80, f"Expected summed count 80 across 4 flushes for ctx=5, got {tot_sum_5}"
        assert c_a[5] > 0 and (t_a[5] >= 0).sum() == cfg.k_ng2
        bank.ng2_cnt.copy_(torch.from_numpy(c_a))
        bank.ng2_tok.copy_(torch.from_numpy(t_a))
        bank.ng2_val.copy_(torch.from_numpy(v_a))

        part_res = [
            _reduce_partition_to_buckets(uk, ut, uc, cfg.k_ng3, max_groups_part=128)
            for uk, ut, uc in col.iter_partitions("ng3", cms_offset=2, min_cnt=3)
        ]
        ins, drp = _insert_reduced_partitions(
            bank.ng3_tag.numpy(),
            bank.ng3_cnt.numpy(),
            bank.ng3_tok.numpy(),
            bank.ng3_val.numpy(),
            part_res,
            max_fill_ratio=0.65,
        )
        assert ins == 20 and drp == 0, f"Expected 20 ng3 inserts, got ins={ins}, drp={drp}"
        assert list(Path(td).glob("*.bin")) == [], "Partition .bin files were not cleaned up!"

    class _MockTok:
        class _Enc:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        def encode(self, s: str) -> "_MockTok._Enc":
            return self._Enc([5, 40, 10, 20, 41, 15, 7, 16, 8] * 2)

    res = eval_pure_sparse(
        bank.to(dev),
        _MockTok(),
        ["hello world sample text" for _ in range(4)],
        dev,
        seq_len=32,
        batch_size=2,
        chunk_t=16,
    )
    assert math.isfinite(res["bpb"]) and res["bpb"] > 0.0 and math.isfinite(res["tok_ppl"])


def test_9_scale_8gb_and_corpus_norm() -> None:
    cfg_8 = TableConfig.scale_8gb()
    gb = cfg_8.estimated_bytes() / (1024.0 ** 3)
    assert 7.90 <= gb <= 8.05, f"Expected ~7.96 GiB, got {gb:.3f} GiB"
    assert cfg_8.corpus_tokens == 30_000_000_000

    cfg_t = TableConfig.tiny_smoke(vocab_size=256, syn_size=16, concept_size=64)
    cfg_t.corpus_tokens = 1_000_000_000
    bank = SparseTableBankFW(cfg_t)
    bank.ng2_cnt[5] = 100
    bank.ng2_tok[5, 0] = 7
    bank.ng2_val[5, 0] = 200
    h3 = hash_pack4_pt(CHAN_NG3, torch.tensor([5]), torch.tensor([6]))
    probe_insert_unique_np(
        bank.ng3_tag.numpy(),
        bank.ng3_cnt.numpy(),
        bank.ng3_tok.numpy(),
        bank.ng3_val.numpy(),
        h3.numpy().view(np.uint64),
        np.array([100], dtype=np.uint8),
        np.array([[9] + [-1] * (cfg_t.k_ng3 - 1)], dtype=np.int16),
        np.array([[200] + [0] * (cfg_t.k_ng3 - 1)], dtype=np.uint8),
    )

    x = torch.tensor([[5, 6]], dtype=torch.long)
    _, s0, _, _ = bank.lookup_chunk(x, 0, 2)
    bank.set_corpus_count_norm(1_000_000_000)
    assert float(bank._count_log_shift.item()) == 0.0
    _, s_zero, _, _ = bank.lookup_chunk(x, 0, 2)
    assert torch.equal(s0[0], s_zero[0]) and torch.equal(s0[1], s_zero[1])

    # Scaling table to 10x larger corpus (1B train / 10B inference) lowers score when shift is negative,
    # while increasing train/new ratio raises reliability score cleanly.
    bank.set_corpus_count_norm(100_000_000)  # D_train = 0.1 * D_table -> smaller rel score
    _, s_smaller, _, _ = bank.lookup_chunk(x, 0, 2)
    assert float(s_smaller[0][0, 0]) < float(s0[0][0, 0])
    assert float(s_smaller[1][1, 0]) < float(s0[1][1, 0])


def test_10_parquet_100bt_loader() -> None:
    """sample/100BT Parquet loader: compile-shard guard, filters, exact resume, rank split, shard cleanup."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    from data_fw import (
        build_train_loader,
        iter_shard_rows,
        key_to_pos,
        pos_to_key,
        resolve_train_shards,
    )

    n_shards, rows, last_compile = 8, 240, 2
    shards = [f"sample/100BT/{i // 4:03d}_{i % 4:05d}.parquet" for i in range(n_shards)]
    filler = [f"filler{j}" for j in range(40)]  # >= 30 words x 8 chars -> every long doc passes the 200-char filter

    def doc_text(si: int, r: int) -> str:
        if r % 17 == 5:
            return f"s{si}r{r} short"  # < 200 chars -> filtered
        n = 30 + (si * 7 + r * 13) % 60
        return f"s{si}r{r} " + " ".join(filler[(si + r + k) % 40] for k in range(n))

    val_doc = doc_text(3, 11)  # this doc must be excluded by SHA-256
    vocab = {"<|eos|>": 0, "[UNK]": 1}
    for w in filler:
        vocab[w] = len(vocab)
    for si in range(n_shards):
        for r in range(rows):
            vocab[f"s{si}r{r}"] = len(vocab)
    vocab["short"] = len(vocab)
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    inv = {v: k for k, v in vocab.items()}

    with tempfile.TemporaryDirectory() as td:
        remote = Path(td) / "remote"
        for si, rel in enumerate(shards):
            dst = remote / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"text": [doc_text(si, r) for r in range(rows)]}), dst, row_group_size=50)

        downloads: list[str] = []

        def fake_download(rel: str, local_dir: Path) -> Path:
            out = local_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(remote / rel, out)
            downloads.append(rel)
            return out

        meta = {"train_start_shard": shards[last_compile + 1], "last_compile_shard_idx": last_compile,
                "compile_shards": shards[: last_compile + 1]}
        assert resolve_train_shards(meta, shards) == last_compile + 1
        try:
            resolve_train_shards({**meta, "last_compile_shard_idx": 1}, shards)
            raise AssertionError("shard order guard did not fire")
        except RuntimeError:
            pass

        # Row-group skipping starts exactly at the requested raw row.
        first = next(iter_shard_rows(remote / shards[3], 123))
        assert first[0] == 123 and first[1].startswith("s3r123 ")

        bsz, seq = 4, 32

        def run(start_pos, rank=0, world=1, n_batches=12, data_dir=None):
            data_dir = data_dir or (Path(td) / f"local_{rank}_{world}_{len(downloads)}")
            loader, sp = build_train_loader(
                tok, meta, [val_doc], start_pos, rank, world, bsz, seq, data_dir,
                prefetch_shards=1, shards=shards, download_fn=fake_download,
            )
            out = [loader.next_batch() for _ in range(n_batches)]
            loader.close()
            return out, sp, data_dir

        def flat(batches):
            return [t for b, _ in batches for t in b[:, :seq].reshape(-1).tolist()]

        def doc_ids(stream):
            return [inv[t] for t in stream if inv[t][:1] == "s" and inv[t][1:2].isdigit()]

        # 1) Training never reads compile shards; short and val docs are skipped.
        base, sp, _ = run(None, n_batches=60)
        assert sp == (last_compile + 1, 0)
        stream = flat(base)
        ids = doc_ids(stream)
        assert ids[0] == "s3r0", ids[:5]
        assert all(int(d[1 : d.index("r")]) > last_compile for d in ids)
        assert all(int(d[d.index("r") + 1 :]) % 17 != 5 for d in ids)
        assert "s3r11" not in ids and "s3r10" in ids and "s3r12" in ids
        assert stream[0] == 0 and all(x[:, 1:seq + 1].shape == (bsz, seq) for x, _ in base)

        # 2) Resume from the key of batch k reproduces the exact stream from the start of the partial doc.
        k = 37
        key = base[k][1]
        s_idx, row = key_to_pos(key)
        name = f"s{s_idx}r{row}"
        pos = stream.index(vocab[name]) - 1
        boundary = (k + 1) * bsz * seq
        assert stream[pos] == 0 and pos <= boundary
        nxt = [i for i, t in enumerate(stream) if t == 0 and i > pos]
        assert nxt and nxt[0] > boundary  # the doc still had tokens left after batch k
        resumed, sp2, _ = run((s_idx, row), n_batches=8)
        assert sp2 == (s_idx, row)
        rs = flat(resumed)
        assert rs == stream[pos : pos + len(rs)]

        # 3) Two ranks read disjoint rows of the same shards (row parity = rank).
        r0, _, _ = run(None, rank=0, world=2, n_batches=10)
        r1, _, _ = run(None, rank=1, world=2, n_batches=10)
        d0, d1 = set(doc_ids(flat(r0))), set(doc_ids(flat(r1)))
        assert d0 and d1 and not (d0 & d1)
        assert all(int(d[d.index("r") + 1 :]) % 2 == 0 for d in d0)
        assert all(int(d[d.index("r") + 1 :]) % 2 == 1 for d in d1)

        # 4) Downloaded shards are deleted once consumed; pre-placed shards are kept.
        pre_dir = Path(td) / "pre"
        (pre_dir / shards[3]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / shards[3], pre_dir / shards[3])
        _, _, dd = run(None, n_batches=300, data_dir=pre_dir)  # ~110 batches per shard -> consumes shards 3 and 4
        time.sleep(0.3)
        present = sorted(p.name for p in dd.rglob("*.parquet"))
        assert (pre_dir / shards[3]).exists()
        assert shards[4] not in [str(p.relative_to(dd)).replace(os.sep, "/") for p in dd.rglob("*.parquet")]
        assert len(present) <= 1 + 3, present
        assert pos_to_key(*key_to_pos(pos_to_key(139, 123456))) == pos_to_key(139, 123456)


def test_11_phase2_speed_and_schedule_paths() -> None:
    """Batched Muon == per-matrix Muon (fp32), fused AdamW runs, 1-sqrt cooldown, flex/compile-all parity (eager backend)."""
    import copy

    from optim_fw import HybridMuonAdamW, decay_shape, wsd_lr_mult

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    cfg_t = TableConfig.tiny_smoke()
    bank = SparseTableBankFW(cfg_t).to(dev)
    cfg_m = ModelConfig.tiny_smoke(vocab_size=cfg_t.vocab_size, max_seq_len=64)
    m_a = HybridFineWebLM(cfg_m, bank).to(dev).train()
    m_b = copy.deepcopy(m_a)
    x = torch.randint(1, cfg_t.vocab_size, (2, 65), device=dev)
    x[0, 20] = 0
    opt_a = HybridMuonAdamW(m_a, ns_dtype=None)
    opt_b = HybridMuonAdamW(m_b, ns_dtype=torch.float32, fused_adam=(dev.type == "cuda"))
    for _ in range(3):
        for m, o in ((m_a, opt_a), (m_b, opt_b)):
            o.zero_grad()
            loss, _ = m(x[:, :-1], targets=x[:, 1:])
            loss.backward()
            assert o.step_no_scaler(1.0)
    for (n, pa), pb in zip(m_a.named_parameters(), m_b.parameters()):
        assert torch.allclose(pa, pb, atol=2e-5, rtol=1e-4), n

    # 1-sqrt cooldown: stable at 1, exact endpoints, below cosine early in the decay.
    assert wsd_lr_mult(500, 10, 1000, 0.15, 0.0, "1-sqrt") == 1.0
    assert abs(wsd_lr_mult(850, 10, 1000, 0.15, 0.0, "1-sqrt") - 1.0) < 1e-9
    assert wsd_lr_mult(1000, 10, 1000, 0.15, 0.0, "1-sqrt") == 0.0
    assert decay_shape(0.25, "1-sqrt") == 0.5 and decay_shape(0.25, "1-sqrt") < decay_shape(0.25, "cosine")

    # FlexAttention doc-causal mask + compile-all equal the eager SDPA path (fp32, eager backend: no Triton needed).
    if dev.type == "cuda":
        os.environ["WFW_COMPILE_BACKEND"] = "eager"
        try:
            m = HybridFineWebLM(cfg_m, bank).to(dev).train()
            m.cfg.chan_dropout = 0.0

            def run():
                m.zero_grad(set_to_none=True)
                loss, _ = m(x[:, :-1], targets=x[:, 1:])
                loss.backward()
                return loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])

            ref_l, ref_g = run()
            m.enable_train_compile("all", attn="flex")
            l, g = run()
            assert abs(l - ref_l) < 1e-5 and ((g - ref_g).norm() / ref_g.norm()) < 1e-4
            m.eval()  # eval/decode stay on the eager SDPA path
            with torch.no_grad():
                m.generate(x[:, :8], max_new_tokens=3, temperature=0.0)
        finally:
            os.environ.pop("WFW_COMPILE_BACKEND", None)


def test_12_arch_variants_parity_and_causality() -> None:
    """value embeds + U-net skips + relu^2 + logit softcap keep KV-cache parity, causality and <|eos|> isolation."""
    import dataclasses

    from optim_fw import HybridMuonAdamW

    dev = _devices()[-1]
    base, cfg_m = _make_populated_smoke_model(dev)
    cfg_v = dataclasses.replace(cfg_m, value_embeds=1, unet_skips=True, mlp_act="relu2", logit_softcap=15.0)
    torch.manual_seed(3)
    model = HybridFineWebLM(cfg_v, base.tables).to(dev).eval()
    torch.manual_seed(7)
    seq = torch.randint(1, 200, (2, 24), device=dev, dtype=torch.long)
    seq[0, 10] = 0
    seq[1, 17] = 0
    with torch.no_grad():
        par = model(seq, chunk_t=8)
        lg, _, kv = model.prefill(seq[:, :1])
        diff = (par[:, 0] - lg).abs().max().item()
        for t in range(1, seq.shape[1]):
            lg, _, kv = model.decode_step(seq[:, t], seq[:, : t + 1], kv)
            diff = max(diff, (par[:, t] - lg).abs().max().item())
        assert diff < 1e-4, f"variant KV parity diff={diff}"
        seq2 = seq.clone()
        seq2[:, 20:] = torch.randint(1, 200, (2, 4), device=dev)
        par2 = model(seq2, chunk_t=8)
        assert (par[:, :20] - par2[:, :20]).abs().max().item() < 1e-5, "future tokens leaked"
        seq3 = seq.clone()
        seq3[0, :10] = torch.randint(1, 200, (10,), device=dev)  # change doc before <|eos|> at 10
        par3 = model(seq3, chunk_t=8)
        # positions after the eos only see the new document (tables' dynamic channels are doc-isolated too)
        assert (par[0, 11:] - par3[0, 11:]).abs().max().item() < 1e-4, "doc isolation broken"
    assert (par.max() - par.min()).item() < 2 * 15.0 + 50.0  # softcap bounds the NN part
    model.train()
    opt = HybridMuonAdamW(model, embed_lr_mult=3.0)
    assert opt.counts["adam_embed"] == model.tok_emb.weight.numel() + model.value_embeds[0].weight.numel()
    z = HybridFineWebLM(dataclasses.replace(cfg_m, zero_init_proj=True), base.tables)
    assert float(z.blocks[0].attn.o_proj.weight.abs().sum()) == 0.0 and float(z.blocks[0].mlp.w_down.weight.abs().sum()) == 0.0


def test_13_quality_filter_and_aux_mix() -> None:
    """int_score filter keeps only high-score rows; mix_docs hits the requested character share."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from data_fw import ShardFetcher, iter_train_docs, key_to_pos, mix_docs

    with tempfile.TemporaryDirectory() as td:
        rel = "sample/100BT/000_00000.parquet"
        p = Path(td) / rel
        p.parent.mkdir(parents=True)
        texts = [f"doc{r} " + "x" * 300 for r in range(400)]
        scores = [4 if r % 5 == 0 else 3 for r in range(400)]
        pq.write_table(pa.table({"text": texts, "int_score": scores}), p, row_group_size=64)
        fetch = ShardFetcher([rel], 0, Path(td), prefetch_shards=1)
        it = iter_train_docs(fetch, (0, 0), 0, 1, set(), delete_owned=False, min_int_score=4)
        got = [next(it) for _ in range(50)]
        it.close()  # releases the Parquet file (Windows locks open files)
        fetch.close()
        assert all(key_to_pos(k)[1] % 5 == 0 for k, _ in got)

        def main_it():
            i = 0
            while True:
                yield i, "m" * 1000
                i += 1

        def aux_it():
            while True:
                yield "a" * 700

        stats: dict = {}
        mixed = mix_docs(main_it(), [("cosmo", aux_it(), 0.3)], stats)
        docs = [next(mixed) for _ in range(3000)]
        share = stats["cosmo"] / sum(stats.values())
        assert abs(share - 0.3) < 0.01, share
        assert all(isinstance(k, int) for k, _ in docs)


def test_14_edit_overlay_T_and_B() -> None:
    """Training-free edit layer on the table model and on the no-table baseline: fires only on the exact subject span
    with a matching hidden state, emits the multi-token answer + newline, full-sequence == KV-cache path, chunked CE
    path applies it at the right offsets, zero change without the span, word boundaries, tau gate, replacement."""
    import dataclasses

    from edit_overlay import EditOverlay

    dev = _devices()[-1]
    model_t, cfg_m = _make_populated_smoke_model(dev)
    torch.manual_seed(5)
    model_b = HybridFineWebLM(dataclasses.replace(cfg_m, no_tables=True), None).to(dev).eval()
    V = cfg_m.vocab_size
    # synthetic word edges: 0 (<|eos|>), 2 (newline), 10, 11 are boundaries; every other token is a word piece
    starts = [i not in (0, 2, 10, 11) for i in range(V)]
    ends = list(starts)
    SUBJ, ANS, ANS2 = (40, 41), [70, 71, 2], [80, 81, 2]
    prompt = torch.tensor([[0, 5, 10, 40, 41, 11, 12]], device=dev)          # "... <subject> ? Answer:"
    para = torch.tensor([[0, 6, 7, 10, 40, 41, 11, 12]], device=dev)         # same subject, other wording
    no_subj = torch.tensor([[0, 5, 10, 42, 43, 11, 12, 13, 14]], device=dev)
    inside = torch.tensor([[0, 5, 9, 40, 41, 11, 12]], device=dev)           # span glued to word piece 9
    for model in (model_t, model_b):
        with torch.no_grad():
            model.edit_overlay = None
            h_edit = model.forward_backbone_with_lookup(prompt)[0][0, -1]
            base_no = model(no_subj, chunk_t=4)
            base_in = model(inside, chunk_t=4)
            ovl = EditOverlay(cfg_m.d_model, dev, eos_id=0, tau=0.5, margin=1.5, window=64,
                              starts_alnum=starts, ends_alnum=ends)
            ovl.add(("s", "r"), [SUBJ], ANS, h_edit)
            model.edit_overlay = ovl
            L = prompt.shape[1]
            g = model.generate(prompt, max_new_tokens=3, temperature=0.0, stop_on_eos=False)
            assert g[0, L:].tolist() == ANS, f"edit not emitted: {g[0, L:].tolist()}"
            # full-sequence path == prefill + decode path, with the overlay active
            seq = g[:, : L + 3]
            par = model(seq, chunk_t=4)
            assert par[0, L - 1:L + 2].argmax(-1).tolist() == ANS
            lg, _, kv = model.prefill(seq[:, :L])
            diff = (par[:, L - 1] - lg).abs().max().item()
            for t in range(L, seq.shape[1]):
                lg, _, kv = model.decode_step(seq[:, t], seq[:, : t + 1], kv)
                diff = max(diff, (par[:, t] - lg).abs().max().item())
            assert diff < 1e-4, f"overlay full vs KV parity diff={diff}"
            # chunked CE path (forward with targets, several chunks) uses the same boosted logits
            x, y = seq[:, :-1], seq[:, 1:]
            ce_ref = F.cross_entropy(model(x, chunk_t=3)[0], y[0]).item()
            ce, _ = model(x, targets=y, chunk_t=3)
            assert abs(ce.item() - ce_ref) < 1e-4, f"chunked CE offset mismatch {ce.item()} vs {ce_ref}"
            assert model._ovl_off == 0
            # no subject span / span inside a word -> nothing emitted, logits unchanged (tolerance: earlier tests can
            # switch GPU kernels, which makes even overlay-free forwards differ in the last float bit)
            emits = ovl.stats["emits"]
            assert (model(no_subj, chunk_t=4) - base_no).abs().max().item() < 1e-5, "overlay changed text without the subject"
            assert (model(inside, chunk_t=4) - base_in).abs().max().item() < 1e-5, "word-internal span fired"
            assert ovl.stats["emits"] == emits, "overlay emitted without a valid subject span"
            # gate: an impossible threshold blocks the paraphrase; tau 0.5 lets this paraphrase through
            ovl.tau = 1.01
            gp = model.generate(para, max_new_tokens=3, temperature=0.0, stop_on_eos=False)
            assert gp[0, para.shape[1]:].tolist() != ANS
            # replacement: same (subject, relation) -> only the new answer remains
            ovl.tau = 0.5
            ovl.add(("s", "r"), [SUBJ], ANS2, h_edit)
            assert len(ovl) == 1
            g2 = model.generate(prompt, max_new_tokens=3, temperature=0.0, stop_on_eos=False)
            assert g2[0, L:].tolist() == ANS2, f"replacement failed: {g2[0, L:].tolist()}"
            model.edit_overlay = None


def main() -> None:
    t0 = time.perf_counter()
    tests = [
        ("1_hash_tag_and_codec_parity", test_1_hash_tag_and_codec_parity),
        ("2_probe_hit_zero_fp_and_kb_gen", test_2_probe_hit_zero_fp_and_kb_gen),
        ("3_causality_and_eos_isolation", test_3_causality_and_eos_isolation),
        ("4_parallel_vs_kv_cache_parity", test_4_parallel_vs_kv_cache_parity),
        ("5_chunked_vs_unchunked_loss_grad_and_svd", test_5_chunked_vs_unchunked_loss_grad_and_svd),
        ("6_wsp_hot_swap_paraphrase_and_delete", test_6_wsp_hot_swap_paraphrase_and_delete),
        ("7_muon_adamw_wsd_and_checkpoint_reload", test_7_muon_adamw_wsd_and_checkpoint_reload),
        ("8_compile_pack_and_pure_sparse", test_8_compile_pack_and_pure_sparse),
        ("9_scale_8gb_and_corpus_norm", test_9_scale_8gb_and_corpus_norm),
        ("10_parquet_100bt_loader", test_10_parquet_100bt_loader),
        ("11_phase2_speed_and_schedule_paths", test_11_phase2_speed_and_schedule_paths),
        ("12_arch_variants_parity_and_causality", test_12_arch_variants_parity_and_causality),
        ("13_quality_filter_and_aux_mix", test_13_quality_filter_and_aux_mix),
        ("14_edit_overlay_T_and_B", test_14_edit_overlay_T_and_B),
    ]
    for name, fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {name} ({time.perf_counter() - ts:.2f}s)")
    print(f"All {len(tests)} smoke tests passed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

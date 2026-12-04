"""Cost on real text in the twelve scripts the tapes borrow letters from (Wikipedia's article on the Moon in each
language, from fetch_wiki.py), for every build. Agreement at every position; exact KL at 16 positions per chunk."""
import glob
import time

import torch
import torch.nn.functional as F

import patch as P
import registry
from host import layers, load
from nightlib import SMOKE, State, late_tensors, save
from tape2 import install_late

LEN, PER, MAXC = 256, 16, (1 if SMOKE else 6)
tok, model = load()
dev = model.device
progs = registry.programs()
ex = torch.load("data/explore.pt")
order_last = torch.load("data/explore4.pt")["order_last"]
H1, H2 = ex["head_kl"][0][1], ex["head_kl"][1][1]
chunks, lang = [], []
for f in sorted(glob.glob("data/wiki/*.txt")):
    ids = tok.encode(open(f).read(), add_special_tokens=False)
    for i in range(0, min(len(ids) - LEN, MAXC * LEN), LEN):
        chunks.append(ids[i : i + LEN]); lang.append(f.split("/")[-1][:2])
chunks = torch.tensor(chunks)
tape_h = torch.tensor(sorted(progs["hanoi"].tokens.values()))
reserved = torch.tensor(sorted({t for ls in torch.load("data/tape_alphabet.pt")["letters"].values() for t in ls}))
is_tape, is_res = torch.isin(chunks, tape_h), torch.isin(chunks, reserved)
print(f"{len(chunks)} chunks, {chunks.numel()} tokens, {len(set(lang))} languages; Hanoi tape letters {int(is_tape.sum())}, any reserved letter {int(is_res.sum())}", flush=True)
g = torch.Generator().manual_seed(0)
pos = torch.stack([torch.randperm(LEN, generator=g)[:PER] for _ in range(len(chunks))])
host = State(late_tensors(model))
la = layers(model)[0].linear_attn


@torch.no_grad()
def passes():
    lps, tops = [], []
    for i in range(0, len(chunks), 4):
        lg = model(input_ids=chunks[i : i + 4].to(dev)).logits.float()
        tops.append(lg.argmax(-1).cpu())
        lps.append(F.log_softmax(lg.gather(1, pos[i : i + 4].to(dev)[..., None].expand(-1, -1, lg.shape[-1])), -1).cpu())
    return torch.cat(lps), torch.cat(tops)


base_lp, base_top = passes()


def delete(h):
    def f():
        with torch.no_grad():
            la.out_proj.weight[:, 2 * h * 128 : 2 * h * 128 + 256] = 0
    return f


CONDS = [("head deleted (first head)", delete(H1)), ("head deleted (both heads)", lambda: (delete(H1)(), delete(H2)())),
         ("hanoi patch", lambda: P.apply(model, P.load("patches/hanoi.safetensors")[0])),
         ("hanoi + rule 110 patches", lambda: (P.apply(model, P.load("patches/hanoi.safetensors")[0]), P.apply(model, P.load("patches/rule110.safetensors")[0]))),
         ("launchable: hanoi", lambda: install_late(tok, model, progs["hanoi"], order_last, verbose=False)),
         ("launchable: hanoi + rule 110", lambda: install_late(tok, model, [(progs["hanoi"], H1), (progs["rule110"], H2)], order_last, levels=256, verbose=False))]
out = {"tokens": chunks.numel(), "hanoi_tape_letters": int(is_tape.sum()), "reserved_letters": int(is_res.sum()), "builds": {}}
for name, edit in CONDS:
    t0 = time.time()
    edit()
    lp, top = passes()
    host.restore()
    kl = (base_lp.exp() * (base_lp - lp)).sum(-1)
    same = top == base_top
    r = {"kl": kl.mean().item(), "kl_max": kl.max().item(), "agree": same.float().mean().item(),
         "agree_at_reserved_letters": same[is_res].float().mean().item(), "agree_elsewhere": same[~is_res].float().mean().item(),
         "by_language": {l: {"kl": kl[[x == l for x in lang]].mean().item(), "agree": same[[x == l for x in lang]].float().mean().item()} for l in sorted(set(lang))}}
    out["builds"][name] = r
    print(f"{name:<30} KL {r['kl']:.4f} (max {r['kl_max']:.2f})  agree {r['agree']:.4f}  at reserved letters {r['agree_at_reserved_letters']:.4f}  elsewhere {r['agree_elsewhere']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
save("multilingual", out)

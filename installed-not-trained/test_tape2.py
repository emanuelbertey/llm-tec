"""Tower of Hanoi on the tape machine with the late announcer: still exact? what does it cost?"""
import time

import torch
import torch.nn.functional as F

import registry
from host import OPEN, layers, load
from programs import hanoi
from tape2 import install_late

tok, model = load()
dev = model.device
OPEN_ID = tok.convert_tokens_to_ids(OPEN)
prog = registry.programs()["hanoi"]
ex = torch.load("data/explore.pt")
english = ex["text"].to(dev)
multi = torch.tensor([tok.encode(open("data/multilingual.txt").read(), add_special_tokens=False)], device=dev)
Ls = layers(model)


@torch.no_grad()
def logp(ids):
    return F.log_softmax(model(input_ids=ids).logits.float(), -1).cpu()


@torch.no_grad()
def view(seq, layer_idx):
    cap = {}
    hk = Ls[layer_idx].register_forward_pre_hook(lambda m, args: cap.__setitem__("x", args[0]))
    model(input_ids=torch.tensor([seq], device=dev))
    hk.remove()
    return cap["x"][0].float().cpu()


base = {"english and code": (english, logp(english)), "twelve other scripts": (multi, logp(multi))}
run3 = [OPEN_ID] + prog.encode(hanoi.initial_line(3)) + prog.encode(hanoi.run(3))
before = {i: view(run3, i) for i in (1, 8, 16, 24)}

install_late(tok, model, prog, torch.load("data/explore4.pt")["order_last"])

print("what the middle layers see on a 3-disk tape, edited vs original (cosine per position; 1 = unchanged):")
for i, b in before.items():
    c = F.cosine_similarity(view(run3, i), b)
    print(f"  layer {i:2d}: on the typed first line {c[1:5].min():.3f}..{c[1:5].max():.3f}; on the positions the machine drives {c[4:-1].min():.3f}..{c[4:-1].max():.3f}")

print("teacher-forced, every step compared with the reference tape:")
bad = 0
for n in range(1, 8):
    for prefix in (["", "Tower of Hanoi, solved step by step:\n"] if n <= 5 else [""]):
        head = tok.encode(prefix, add_special_tokens=False) + [OPEN_ID] + prog.encode(hanoi.initial_line(n))
        want = prog.encode(hanoi.run(n))
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([head + want], device=dev)).logits[0, len(head) - 1 : -1].float().cpu()
        top2 = lg.topk(2, -1)
        ok = top2.indices[:, 0] == torch.tensor(want)
        bad += (~ok).sum().item()
        print(f"  {n} disks, prefix {prefix[:14]!r:<18} {ok.sum().item():>5}/{len(want):<5} steps exact, smallest margin {(top2.values[:, 0] - top2.values[:, 1]).min():.1f} logits", flush=True)
print("TOTAL WRONG STEPS", bad)

head, want = [OPEN_ID] + prog.encode(hanoi.initial_line(6)), prog.encode(hanoi.run(6))
t0 = time.time()
with torch.no_grad():
    gen = model.generate(input_ids=torch.tensor([head], device=dev), max_new_tokens=len(want), do_sample=False, use_cache=True,
                         eos_token_id=prog.halt_id, pad_token_id=prog.halt_id)[0, len(head):].tolist()
print(f"free-running, 6 disks: wrote {len(gen)} tokens in {time.time() - t0:.0f}s, identical to the reference: {gen == want}")

for name, (ids, b) in base.items():
    lp = logp(ids)
    kl = (b.exp() * (b - lp)).sum(-1)
    print(f"collateral, {name}: mean KL {kl.mean():.4f}, max KL {kl.max():.2f}, top-1 agreement {(lp.argmax(-1) == b.argmax(-1)).float().mean():.4f}")
print("  (the layer-0 Hanoi patch: 0.0026 and 0.024; the two-stage checksum edit: 0.0074 on english and code)")

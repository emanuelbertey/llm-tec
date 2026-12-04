"""Modern hybrid optimizer (Muon + AdamW) and WSD learning-rate scheduler."""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize 2D matrix ``g`` in float32 via Newton-Schulz iteration (T4 safe)."""
    if g.ndim != 2:
        raise ValueError(f"Expected 2D tensor for Newton-Schulz, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.float32)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x


def zeropower_via_newtonschulz5_batched(g: torch.Tensor, steps: int = 5, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Batched Newton-Schulz over ``[n, rows, cols]`` (same-shape matrices orthogonalized in one bmm chain).

    ``dtype=torch.bfloat16`` follows modded-nanogpt (Ampere+); pass float32 on T4.
    Returns float32 ``[n, rows, cols]``.
    """
    if g.ndim != 3:
        raise ValueError(f"Expected [n, rows, cols], got {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(dtype)
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(1, 2), keepdim=True) + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x.to(torch.float32)


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalized by Newton-schulz for 2D hidden linear matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        ns_dtype: torch.dtype | None = None,
    ) -> None:
        # None = fp32 per-matrix path (original); bf16/fp32 = batched path grouping same-shape matrices.
        self.ns_dtype = ns_dtype
        self.mult_t: torch.Tensor | None = None  # XLA: device scalar LR multiplier (no recompiles when the LR moves)
        defaults = dict(
            lr=lr,
            base_lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])

            if self.ns_dtype is not None:
                self._step_batched(group["params"], lr, beta, nesterov, wd, ns_steps)
                continue
            if self.mult_t is not None:
                raise NotImplementedError("device LR needs the batched Newton-Schulz path (ns_dtype set)")

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.to(torch.float32)
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf

                buf.lerp_(g, 1.0 - beta)
                upd = g.lerp(buf, beta) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                rms_scale = math.sqrt(max(1.0, p.size(0) / max(1, p.size(1))))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_((ortho * rms_scale).to(p.dtype), alpha=-lr)

        return loss

    def _step_batched(self, params, lr: float, beta: float, nesterov: bool, wd: float, ns_steps: int) -> None:
        by_shape: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        for p in params:
            if p.grad is not None:
                by_shape.setdefault(tuple(p.shape), []).append(p)
        for shape, ps in by_shape.items():
            upds = []
            for p in ps:
                g = p.grad.to(torch.float32)
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                buf.lerp_(g, 1.0 - beta)
                upds.append(g.lerp(buf, beta) if nesterov else buf)
            ortho = zeropower_via_newtonschulz5_batched(torch.stack(upds), steps=ns_steps, dtype=self.ns_dtype)
            rms_scale = math.sqrt(max(1.0, shape[0] / max(1, shape[1])))
            if self.mult_t is not None:  # LR as device data: same graph for every LR value
                lr_t = self.mult_t * lr
                for p, o in zip(ps, ortho.unbind(0)):
                    if wd != 0.0:
                        p.mul_((1.0 - lr_t * wd).to(p.dtype))
                    p.sub_((o * rms_scale).to(p.dtype) * lr_t.to(p.dtype))
                continue
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            for p, o in zip(ps, ortho.unbind(0)):
                p.add_((o * rms_scale).to(p.dtype), alpha=-lr)


class HybridMuonAdamW:
    """Combines Muon on 2D transformer/engram blocks with AdamW on embeddings/gates/norms."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.02,
        lr_adam: float = 6e-4,
        weight_decay_muon: float = 0.01,
        weight_decay_gate: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.95),
        ns_dtype: torch.dtype | None = None,
        fused_adam: bool = False,
        embed_lr_mult: float = 1.0,
    ) -> None:
        muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_nodecay: list[torch.nn.Parameter] = []
        adam_embed: list[torch.nn.Parameter] = []  # only split out when embed_lr_mult != 1

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_2d = (
                p.ndim == 2
                and (name.startswith("blocks.") or name.startswith("engram."))
                and "tok_emb" not in name
                and "gate_mlp" not in name
            )
            if is_hidden_2d:
                muon_params.append(p)
            elif p.ndim >= 2 and name.startswith("gate_mlp."):
                adam_decay.append(p)
            elif embed_lr_mult != 1.0 and (name.startswith("tok_emb.") or name.startswith("value_embeds.")):
                adam_embed.append(p)
            else:
                adam_nodecay.append(p)

        self.all_params: list[torch.nn.Parameter] = muon_params + adam_decay + adam_nodecay + adam_embed
        self.muon: Muon | None = (
            Muon(muon_params, lr=lr_muon, weight_decay=weight_decay_muon, ns_dtype=ns_dtype) if muon_params else None
        )

        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": weight_decay_gate})
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": 0.0})
        if adam_embed:
            lr_e = lr_adam * embed_lr_mult
            adam_groups.append({"params": adam_embed, "lr": lr_e, "base_lr": lr_e, "weight_decay": 0.0})
        self.adam = torch.optim.AdamW(adam_groups, betas=betas, eps=1e-8, fused=True) if fused_adam else             torch.optim.AdamW(adam_groups, betas=betas, eps=1e-8)

        self.counts = {
            "muon": sum(p.numel() for p in muon_params),
            "adam_decay": sum(p.numel() for p in adam_decay),
            "adam_nodecay": sum(p.numel() for p in adam_nodecay),
            "adam_embed": sum(p.numel() for p in adam_embed),
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def enable_device_lr(self, dev: torch.device) -> None:
        """XLA/TPU: keep the LR multiplier as a device scalar (uploaded data, not a graph constant) and run AdamW in
        capturable single-tensor mode (step counter on device), so a moving LR schedule never triggers a recompile.
        Call again after load_state_dict (it restores the saved param-group settings)."""
        self.device_lr = dev
        self.mult_t = torch.ones((), dtype=torch.float32, device=dev)
        if self.muon is not None:
            self.muon.mult_t = self.mult_t
        for g in self.adam.param_groups:
            g["capturable"], g["foreach"], g["fused"] = True, False, None
            g["lr"] = self.mult_t * float(g["base_lr"])
        for st in self.adam.state.values():
            if "step" in st and torch.is_tensor(st["step"]):
                st["step"] = st["step"].to(device=dev, dtype=torch.float32)
        self.skip_finite_check = True  # avoid a host sync per step (bf16 has no overflow steps to skip)

    def set_lr_mult(self, mult: float) -> None:
        if getattr(self, "mult_t", None) is not None:
            self.mult_t.copy_(torch.tensor(float(mult), dtype=torch.float32))
            for g in self.adam.param_groups:
                g["lr"] = self.mult_t * float(g["base_lr"])
            return
        if self.muon is not None:
            for pg in self.muon.param_groups:
                pg["lr"] = float(pg["base_lr"]) * mult
        for pg in self.adam.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

    def step_with_scaler(self, scaler: torch.amp.GradScaler, max_grad_norm: float = 1.0) -> None:
        if self.muon is not None:
            scaler.unscale_(self.muon)
        scaler.unscale_(self.adam)
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.all_params, max_grad_norm)
        # Keep both optimizers atomic on rare fp16 overflow steps across shared loss.
        if scaler.is_enabled() and self.muon is not None:
            states = getattr(scaler, "_per_optimizer_states", None)
            if isinstance(states, dict) and id(self.muon) in states and id(self.adam) in states:
                fm = states[id(self.muon)]["found_inf_per_device"]
                fa = states[id(self.adam)]["found_inf_per_device"]
                for dev_k in fm:
                    both = fm[dev_k] + fa[dev_k]
                    fm[dev_k] = both
                    fa[dev_k] = both
        if self.muon is not None:
            scaler.step(self.muon)
        scaler.step(self.adam)
        scaler.update()

    def step_no_scaler(self, max_grad_norm: float = 1.0) -> bool:
        """bf16 step (no loss scaling). Skips both optimizers atomically if the grad norm is non-finite.

        Returns True when the step was applied.
        """
        if max_grad_norm > 0.0:
            total = torch.nn.utils.clip_grad_norm_(self.all_params, max_grad_norm)
        else:
            grads = [p.grad for p in self.all_params if p.grad is not None]
            total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])) if grads else torch.zeros(())
        if not getattr(self, "skip_finite_check", False) and not bool(torch.isfinite(total)):
            self.zero_grad(set_to_none=True)
            return False
        if self.muon is not None:
            self.muon.step()
        self.adam.step()
        return True

    def state_dict(self) -> dict[str, Any]:
        adam_sd = self.adam.state_dict()
        for g in adam_sd["param_groups"]:  # device-LR mode keeps tensors here: save plain floats
            if torch.is_tensor(g.get("lr")):
                g["lr"] = float(g["base_lr"]) * (float(self.mult_t) if self.mult_t is not None else 1.0)
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adam": adam_sd,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])


def wsd_lr_mult(
    step: int,
    warmup_steps: int,
    total_steps: int,
    decay_frac: float = 0.15,
    min_mult: float = 0.1,
    shape: str = "cosine",
) -> float:
    """Warmup-Stable-Decay learning-rate multiplier.

    ``shape``: ``"cosine"`` (Phase 0) or ``"1-sqrt"`` (Hagele et al. 2024: 1 - sqrt(progress) cooldown beat cosine and
    linear at the same cooldown length).
    """
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    if step >= total_steps:
        return min_mult
    prog = float(step - decay_start) / max(1, decay_steps)
    return min_mult + (1.0 - min_mult) * decay_shape(prog, shape)


def decay_shape(prog: float, shape: str = "cosine") -> float:
    """Cooldown curve from 1 (prog=0) to 0 (prog=1)."""
    prog = min(1.0, max(0.0, prog))
    if shape == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    if shape == "1-sqrt":
        return 1.0 - math.sqrt(prog)
    if shape == "linear":
        return 1.0 - prog
    raise ValueError(f"unknown decay shape {shape!r}")

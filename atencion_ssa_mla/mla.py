"""MLA: Multi-head Latent Attention (estilo DeepSeek-V2).

- KV comprimida a una latente ``d_latente``: la caché guarda c_kv + la
  clave RoPE compartida, no K y V por cabeza.
- Q también comprimida (opcional): latente de consulta + RoPE desacoplado.
- RoPE solo en la porción ``d_rope``; el resto (``d_nope``) va sin rotar.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AtencionMLA(nn.Module):
    def __init__(self, d_model=256, n_cabezas=8, d_cabeza=32,
                 d_latente=128, d_rope=16, d_q_latente=64):
        super().__init__()
        assert d_cabeza > d_rope, "d_cabeza debe ser mayor que d_rope"
        self.n_cabezas = n_cabezas
        self.d_cabeza = d_cabeza
        self.d_rope = d_rope
        self.d_nope = d_cabeza - d_rope
        self.d_latente = d_latente
        self.ancho = n_cabezas * d_cabeza

        # Consulta comprimida: latente -> nope por cabeza + RoPE aparte.
        self.w_dq = nn.Linear(d_model, d_q_latente, bias=False)
        self.w_uq = nn.Linear(d_q_latente, n_cabezas * self.d_nope,
                              bias=False)
        self.w_qr = nn.Linear(d_model, d_rope, bias=False)

        # KV comprimida: latente compartida -> K (nope) y V.
        self.w_dkv = nn.Linear(d_model, d_latente, bias=False)
        self.w_uk = nn.Linear(d_latente, n_cabezas * self.d_nope,
                              bias=False)
        self.w_uv = nn.Linear(d_latente, self.ancho, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)

        self.w_o = nn.Linear(self.ancho, d_model, bias=False)
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, d_rope, 2).float() / d_rope)
        )
        self.register_buffer("inv_freq", inv_freq)

    def _rope(self, t, offset, device):
        """RoPE sobre la porción rope: t (B, [cabezas,] T, d_rope)."""
        pos = torch.arange(offset, offset + t.size(-2), device=device).float()
        freqs = torch.outer(pos, self.inv_freq)  # (T, d_rope/2)
        cos, sin = freqs.cos(), freqs.sin()
        while cos.dim() < t.dim():
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        t1, t2 = t[..., 0::2], t[..., 1::2]
        rot = torch.stack(
            [t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1
        )
        return rot.flatten(-2).to(t.dtype)

    def tamano_cache_por_token(self):
        """Flotantes de caché por token y capa (latente + rope)."""
        return self.d_latente + self.d_rope

    def forward(self, x, cache=None):
        """x (B, T, D); cache = (c_kv, k_rope) o None.

        Devuelve (salida, cache_nuevo).
        """
        B, T, D = x.shape
        H, dh, dr, dn = (
            self.n_cabezas, self.d_cabeza, self.d_rope, self.d_nope
        )
        offset = 0 if cache is None else cache[0].shape[1]

        # --- consulta: nope desde la latente + rope rotado ---
        q_nope = self.w_uq(self.w_dq(x)).view(B, T, H, dn)
        q_rope = self._rope(self.w_qr(x), offset, x.device)  # (B,T,dr)
        q = torch.cat(
            [q_nope.transpose(1, 2), q_rope[:, None].expand(B, H, T, dr)],
            dim=-1,
        )

        # --- latente KV nueva + clave rope compartida ---
        c_nueva = self.w_dkv(x)  # (B, T, d_latente)
        kr_nueva = self._rope(self.w_kr(x), offset, x.device)  # (B,T,dr)
        if cache is not None:
            c_toda = torch.cat([cache[0], c_nueva], dim=1)
            kr_toda = torch.cat([cache[1], kr_nueva], dim=1)
        else:
            c_toda, kr_toda = c_nueva, kr_nueva
        nuevo_cache = (c_toda, kr_toda)
        Tall = c_toda.shape[1]

        # --- K desde la latente + rope compartido ---
        k_nope = self.w_uk(c_toda).view(B, Tall, H, dn).transpose(1, 2)
        k_rope = kr_toda[:, None].expand(B, H, Tall, dr)
        k = torch.cat([k_nope, k_rope], dim=-1)

        # --- V desde la misma latente ---
        v = self.w_uv(c_toda).view(B, Tall, H, dh).transpose(1, 2)

        # Causal explícito siempre: con caché, las claves nuevas del mismo
        # chunk también son futuro para las consultas anteriores del chunk
        # (is_causal=False las dejaba ver). Misma ruta numérica con y sin
        # caché, así el test de equivalencia compara manzanas con manzanas.
        idx_q = torch.arange(offset, offset + T, device=x.device)
        idx_k = torch.arange(Tall, device=x.device)
        causal = idx_k[None, :] <= idx_q[:, None]
        salida = F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal
        )
        salida = salida.transpose(1, 2).reshape(B, T, self.ancho)
        return self.w_o(salida), nuevo_cache

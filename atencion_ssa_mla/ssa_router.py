"""SSA con router: aproximación de prueba al ruteo de Subquadratic.

Idea (SSA de SubQ): elegir por CONTENIDO a qué tokens atender, sin puntuar
todos los pares. Acá, con dos niveles jerárquicos:

1. clusters gruesos (varios bloques): el router puntúa la consulta contra
   los representantes de cluster y elige los top-k clusters;
2. dentro de esos clusters, puntúa bloques finos y elige los top-k;
3. atención exacta sobre los tokens de esos bloques, más ventana local y
   tokens globales.

El router es una proyección de baja dimensión (``d_router``) separada de
Q/K de atención: es el "ruteo aprendido" que distingue esto de MoBA, donde
el puntaje de bloques usa las mismas Q/K de la atención.

Cómo se entrena el router: el top-k es discreto y no da gradiente, así
que la pérdida del LM sola no toca ``w_qr``/``w_kr``. Se agrega una
pérdida auxiliar estilo MoE/MoBA (balanceo de carga):

    aux = coef * n_bloques * sum(fraccion_elegida * importancia_media)

donde ``importancia_media`` es el softmax de los puntajes del router
(diferenciable). Entrenar con ``loss_lm + aux`` (coef 0.01 típico) sí
actualiza el router. Queda en ``self.aux`` tras cada forward.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comun import (
    mascara_desde_bloques,
    mascara_local_y_globales,
    promedio_bloques,
    topk_con_permitidos,
)


class AtencionSSARouter(nn.Module):
    def __init__(self, d_model=256, n_cabezas=8, tam_bloque=16,
                 bloques_por_cluster=4, top_clusters=2, top_bloques=4,
                 ventana=16, globales=4, d_router=32, coef_aux=0.01,
                 coef_imp=0.01, peso_suave=False, router_compartido=False):
        super().__init__()
        assert d_model % n_cabezas == 0, "d_model debe dividir a n_cabezas"
        self.n_cabezas = n_cabezas
        self.d_cabeza = d_model // n_cabezas
        self.tam_bloque = tam_bloque
        self.bloques_por_cluster = bloques_por_cluster
        self.top_clusters = top_clusters
        self.top_bloques = top_bloques
        self.ventana = ventana
        self.globales = globales
        self.d_router = d_router
        self.coef_aux = coef_aux
        self.coef_imp = coef_imp
        # peso_suave: mezcla el top-k duro con pesos diferenciables en la
        # atención, así el gradiente del LM llega al router (straight-
        # through). router_compartido: usa las Q/K de la atención (estilo
        # MoBA) en lugar de proyecciones propias.
        self.peso_suave = peso_suave
        self.router_compartido = router_compartido
        self.aux = torch.zeros(())
        self.aux_balanceo = torch.zeros(())
        self.aux_importancia = torch.zeros(())
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Router: proyecciones propias, baratas (baja dimensión).
        self.w_qr = nn.Linear(d_model, d_router, bias=False)
        self.w_kr = nn.Linear(d_model, d_router, bias=False)

    def forward(self, x, cache=None, devuelve_mascara=False):
        """x (B, T, D); cache = (k, v, k_router) o None."""
        B, T, D = x.shape
        H, dh = self.n_cabezas, self.d_cabeza
        s, g = self.tam_bloque, self.bloques_por_cluster
        # k de la caché es (B, H, T, dh): los tokens van en dim 2.
        offset = 0 if cache is None else cache[0].shape[2]

        q = self.w_q(x).view(B, T, H, dh).transpose(1, 2)
        k = self.w_k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.w_v(x).view(B, T, H, dh).transpose(1, 2)
        kr_nuevo = self.w_kr(x)  # (B, T, d_router)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
            kr = torch.cat([cache[2], kr_nuevo], dim=1)
        else:
            kr = kr_nuevo
        nuevo_cache = (k, v, kr)
        Tall = k.shape[2]

        # --- router en dos niveles ---
        if self.router_compartido:
            # Q/K de la atención (media por cabezas): el LM ya las entrena.
            qr = q.mean(dim=1)                  # (B, T, dh)
            br = promedio_bloques(k.mean(dim=1), s)
            escala = dh ** -0.5
        else:
            qr = self.w_qr(x)                  # (B, T, r)
            br = promedio_bloques(kr, s)        # (B, nb, r)
            escala = self.d_router ** -0.5
        cr = promedio_bloques(br, g)            # (B, nc, r)
        idx_q = torch.arange(offset, offset + T, device=x.device)
        idx_k = torch.arange(Tall, device=x.device)

        # Nivel 1: clusters permitidos = los que ya empezaron.
        punt_c = torch.einsum("btr,bcr->btc", qr, cr) * escala
        inicio_c = torch.arange(cr.shape[1], device=x.device) * (s * g)
        perm_c = inicio_c[None, :] <= idx_q[:, None]          # (T, nc)
        sel_c = topk_con_permitidos(punt_c, self.top_clusters, perm_c)

        # Nivel 2: bloques permitidos = empezados y dentro de un cluster
        # elegido.
        punt_b = torch.einsum("btr,bnr->btn", qr, br) * escala
        inicio_b = torch.arange(br.shape[1], device=x.device) * s
        perm_b = inicio_b[None, :] <= idx_q[:, None]          # (T, nb)
        cluster_de_bloque = torch.arange(br.shape[1], device=x.device) // g
        perm_b = perm_b & sel_c[:, :, cluster_de_bloque]
        sel_b = topk_con_permitidos(punt_b, self.top_bloques, perm_b)

        # 1) Balanceo (MoE/MoBA): reparte el uso de bloques. NO enseña
        # qué es importante, solo evita que el router colapse a pocos.
        frac_elegida = sel_b.float().mean(dim=(0, 1))              # (nb,)
        importancia = torch.softmax(punt_b, dim=-1).mean(dim=(0, 1))
        self.aux_balanceo = (self.coef_aux * frac_elegida.numel()
                             * (frac_elegida * importancia).sum())

        # 2) Importancia por destilación: el puntaje q·media(K_bloque)
        # (las MISMAS Q/K de la atención, que entrena el LM) es el
        # maestro; el router aprende a predecir a dónde mira la atención.
        # Esto sí da señal de contenido, sin RL.
        reps_k = promedio_bloques(k, s)                     # (B,H,nb,dh)
        maestro = torch.einsum("bhtd,bhnd->btn", q, reps_k) * (dh ** -0.5)
        maestro = torch.softmax(maestro, dim=-1).detach()  # (B,T,nb)
        alumno = torch.softmax(punt_b, dim=-1)
        self.aux_importancia = self.coef_imp * F.kl_div(
            (alumno + 1e-8).log(), maestro, reduction="batchmean")

        self.aux = self.aux_balanceo + self.aux_importancia
        self.ultima_seleccion = sel_b.detach()

        m = mascara_desde_bloques(sel_b, s, Tall)             # (B, T, Tall)
        m = m | mascara_local_y_globales(
            idx_q, idx_k, self.ventana, self.globales
        )
        # Un bloque elegido puede empezar antes de la consulta pero tener
        # tokens posteriores: la causalidad se aplica al final.
        m = m & (idx_k[None, :] <= idx_q[:, None])

        if self.peso_suave:
            # Pesos suaves sobre los bloques ELEGIDOS, con gradiente:
            # la atención queda ∝ exp(q·k) * w_bloque. El top-k sigue
            # duro (dispersión), pero el LM entrena al router.
            w = torch.softmax(punt_b.masked_fill(~sel_b, float("-inf")),
                              dim=-1)                     # (B, T, nb)
            logw = w.clamp(min=1e-8).log()
            bias = logw.repeat_interleave(s, dim=-1)[..., :Tall]
            mf = torch.zeros(B, T, Tall, device=x.device)
            mf = mf.masked_fill(~m, float("-inf"))
            mf = mf + bias.masked_fill(~m, 0.0)
            salida = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mf.unsqueeze(1)
            )
        else:
            salida = F.scaled_dot_product_attention(
                q, k, v, attn_mask=m.unsqueeze(1)
            )
        salida = salida.transpose(1, 2).reshape(B, T, D)
        out = self.w_o(salida)
        if devuelve_mascara:
            return out, nuevo_cache, m
        return out, nuevo_cache

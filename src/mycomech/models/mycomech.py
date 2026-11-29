"""MycoMech: causal multimodal transformer with a mechanistic head.

Backbone: causal self-attention over 6-hour process patches. In every layer,
each process token then cross-attends (with a learned tanh gate, initialised
closed) to image tokens and to omics tokens (proteome modules + flux modules)
that were *available* by the end of its patch. A learned null token is always
available, so no attention row is empty.

Mechanistic head: each token predicts the current logit of the C-variant
fraction (ell), a reference selection rate (s) and an uncertainty (sigma).
The future follows replicator dynamics under the planned controls:
    ell(t) = ell_k + s * (G(t) - G(t_k)),  G(t) = integral of exp(w . u(tau)),
with global, learnable control-effect weights w. Violation probability,
violation time and final quality then follow analytically. The hidden C
fraction is never used for training.

Variants for baselines/ablations: backbone "gru" (process only), "early"
(latest image/omics features concatenated to each process token, no
cross-attention); head "direct" (plain MLP outputs).

Modality dropout: during training, each campaign independently loses its
images, proteome or fluxes with probability `modality_dropout`, exactly as a
missing modality is handled at test time (only the null token stays visible),
so the model cannot lean on one view alone.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .. import params as P
from ..sim.dynamics import logit

LOGIT_THETA = float(logit(P.VIOLATION_THRESHOLD.value))
CONTROLS = ["pH", "nsrc", "osc", "D"]


@dataclass
class Config:
    proc_dim: int
    n_prot_modules: int = 12
    prot_width: int = 34
    prot_flat_dim: int = 0
    n_flux_modules: int = 12
    flux_width: int = 8
    flux_flat_dim: int = 0
    img_dim: int = 17
    d: int = 64
    heads: int = 4
    layers: int = 3
    dropout: float = 0.1
    backbone: str = "transformer"     # transformer | early | gru
    head: str = "mech"                # mech | direct
    use_images: bool = True
    use_proteome: bool = True
    use_flux: bool = True
    proteome_flat: bool = False
    modality_dropout: float = 0.0


def time_features(t):
    """t: hours tensor -> (..., 7) features."""
    t = t.float()
    feats = [t / 840.0]
    for period in (24.0, 168.0, 840.0):
        feats += [torch.sin(2 * math.pi * t / period), torch.cos(2 * math.pi * t / period)]
    return torch.stack(feats, -1)


class ModuleTokens(nn.Module):
    """One linear map per module (genes of a module -> token) + module embedding."""

    def __init__(self, n_modules, width, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_modules, width, d) / math.sqrt(width))
        self.b = nn.Parameter(torch.zeros(n_modules, d))
        self.emb = nn.Parameter(torch.randn(n_modules, d) * 0.02)

    def forward(self, x):                      # x: (B, S, M, W) -> (B, S, M, d)
        return torch.einsum("bsmw,mwd->bsmd", x, self.w) + self.b + self.emb


class Block(nn.Module):
    def __init__(self, cfg, cross):
        super().__init__()
        d, h, p = cfg.d, cfg.heads, cfg.dropout
        self.n1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.cross = nn.ModuleList()
        self.cross_norm = nn.ModuleList()
        self.gates = nn.ParameterList()
        for _ in range(cross):
            self.cross_norm.append(nn.LayerNorm(d))
            self.cross.append(nn.MultiheadAttention(d, h, dropout=p, batch_first=True))
            self.gates.append(nn.Parameter(torch.zeros(1)))
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, causal, memories):
        y = self.n1(x)
        x = x + self.drop(self.self_attn(y, y, y, attn_mask=causal, need_weights=False)[0])
        for norm, attn, gate, (mem, mask) in zip(self.cross_norm, self.cross, self.gates, memories):
            y = norm(x)
            x = x + torch.tanh(gate) * self.drop(attn(y, mem, mem, attn_mask=mask, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class MycoMech(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, tf = cfg.d, 7
        early_extra = 0
        if cfg.backbone == "early":
            early_extra = (cfg.img_dim if cfg.use_images else 0) \
                + (cfg.prot_flat_dim if cfg.use_proteome else 0) + (cfg.flux_flat_dim if cfg.use_flux else 0)
        self.proc_in = nn.Linear(cfg.proc_dim + len(CONTROLS) + tf + early_extra, d)
        if cfg.backbone == "gru":
            self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=cfg.dropout)
        else:
            n_cross = 0
            if cfg.backbone == "transformer":
                self.img_in = nn.Linear(cfg.img_dim + tf, d)
                self.omics_time = nn.Linear(tf, d)
                if cfg.proteome_flat:
                    self.prot_in = nn.Linear(cfg.prot_flat_dim, d)
                else:
                    self.prot_in = ModuleTokens(cfg.n_prot_modules, cfg.prot_width, d)
                self.flux_in = ModuleTokens(cfg.n_flux_modules, cfg.flux_width, d)
                self.null = nn.Parameter(torch.randn(2, d) * 0.02)
                n_cross = 2
            self.blocks = nn.ModuleList([Block(cfg, n_cross) for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3)
        if cfg.head == "mech":
            self.w_ctrl = nn.Parameter(torch.zeros(len(CONTROLS)))   # control effects on s
            self.kappa = nn.Parameter(torch.zeros(1))                 # quality curvature

    # ------------------------------------------------------------------
    def _keep(self, B, device):
        """Per-campaign keep flags for each modality (all True outside training)."""
        p = self.cfg.modality_dropout if self.training else 0.0
        return {m: torch.rand(B, device=device) >= p for m in ("images", "proteome", "flux")}

    def _memories(self, b, proc_t, drop, keep):
        """Image and omics token sequences + masks (True = blocked). A mask is
        (K, N) from availability times alone, or (B * heads, K, N) when some
        campaigns have a modality dropped."""
        cfg, dev = self.cfg, proc_t.device
        B = b["proc"].shape[0]
        q_t = proc_t[None, :]
        null_t = torch.full((1,), -1.0, device=dev)

        def memory(null, parts):
            toks, times, blocked = [null.expand(B, 1, -1)], [null_t], [torch.zeros(B, 1, dtype=torch.bool, device=dev)]
            for tok, t, kp in parts:
                toks.append(tok)
                times.append(t)
                blocked.append((~kp)[:, None].expand(B, len(t)))
            mask = torch.cat(times)[None, :] > q_t.T                      # (K, N)
            blocked = torch.cat(blocked, 1)
            if blocked.any():
                mask = (mask[None] | blocked[:, None, :]).repeat_interleave(cfg.heads, 0)
            return torch.cat(toks, 1), mask

        parts = []
        if cfg.use_images and "img" in b and "images" not in drop:
            img = torch.cat([b["img"], time_features(b["img_t"]).expand(B, -1, -1)], -1)
            parts.append((self.img_in(img), b["img_t"], keep["images"]))
        mems = [memory(self.null[0], parts)]
        # omics memory: per sample, proteome tokens then flux tokens
        parts = []
        te = self.omics_time(time_features(b["omics_t"]))                 # (S, d)
        if cfg.use_proteome and "proteome" not in drop:
            if cfg.proteome_flat:
                pt = self.prot_in(b["prot_flat"]) + te                     # (B, S, d)
                parts.append((pt, b["omics_t"], keep["proteome"]))
            else:
                pt = self.prot_in(b["prot_tok"]) + te[None, :, None]       # (B, S, M, d)
                parts.append((pt.flatten(1, 2), b["omics_t"].repeat_interleave(pt.shape[2]), keep["proteome"]))
        if cfg.use_flux and "flux_tok" in b and "flux" not in drop:
            ft = self.flux_in(b["flux_tok"]) + te[None, :, None]
            parts.append((ft.flatten(1, 2), b["omics_t"].repeat_interleave(ft.shape[2]), keep["flux"]))
        mems.append(memory(self.null[1], parts))
        return mems

    def _early_features(self, b, proc_t, drop, keep):
        """Latest available image / omics vectors for each process token."""
        cfg, extra = self.cfg, []
        def latest(x, t, m):                    # x: (B, S, F), t: (S,)
            idx = (t[None, :] <= proc_t[:, None]).sum(1) - 1           # (K,)
            out = x[:, idx.clamp(min=0)]
            return out * (idx >= 0).float()[None, :, None] * (keep[m].float()[:, None, None] * (m not in drop))
        if cfg.use_images:
            extra.append(latest(b["img"], b["img_t"], "images"))
        if cfg.use_proteome:
            extra.append(latest(b["prot_flat"], b["omics_t"], "proteome"))
        if cfg.use_flux:
            extra.append(latest(b["flux_flat"], b["omics_t"], "flux"))
        return extra

    def forward(self, b, drop=()):
        cfg = self.cfg
        proc_t = b["proc_t"]
        x = [b["proc"], b["ctrl"], time_features(proc_t).expand(b["proc"].shape[0], -1, -1)]
        keep = self._keep(b["proc"].shape[0], proc_t.device)
        if cfg.backbone == "early":
            x += self._early_features(b, proc_t, drop, keep)
        h = self.proc_in(torch.cat(x, -1))
        if cfg.backbone == "gru":
            h = self.gru(h)[0]
        else:
            K = h.shape[1]
            causal = torch.triu(torch.ones(K, K, dtype=torch.bool, device=h.device), 1)
            mems = self._memories(b, proc_t, drop, keep) if cfg.backbone == "transformer" else []
            for blk in self.blocks:
                h = blk(h, causal, mems)
        o = self.out(self.norm(h))
        return self._mech(o, b) if cfg.head == "mech" else self._direct(o)

    # ------------------------------------------------------------------
    def _direct(self, o):
        return dict(p_logit=o[..., 0], t_star=1200 * torch.sigmoid(o[..., 1]), Q=100 * torch.sigmoid(o[..., 2]))

    def control_rate(self, ctrl_hourly):
        """g(t) = exp(w . u(t)); hourly, shape (B, T)."""
        return torch.exp(ctrl_hourly @ self.w_ctrl)

    def _mech(self, o, b):
        ell = -6 + 14 * torch.tanh(o[..., 0] / 14)                # in (-20, 8)
        s = 0.02 * F.softplus(o[..., 1]) / math.log(2) + 1e-4     # 0.02 /h at init
        sigma = F.softplus(o[..., 2]) + 0.1
        g = self.control_rate(b["ctrl_hourly"])                   # (B, T)
        T = g.shape[1]
        G = F.pad(torch.cumsum(g, 1), (1, 0))                     # (B, T+1), G[t] = integral to t
        tk = b["proc_t"].long()                                   # (K,)
        Gk = G[:, tk]                                             # (B, K)
        target = Gk + (LOGIT_THETA - ell) / s

        # Invert G (piecewise linear) to get the crossing time.
        idx = torch.searchsorted(G.contiguous(), target.contiguous()).clamp(1, T)
        g_lo, g_hi = G.gather(1, idx - 1), G.gather(1, idx)
        t_in = (idx - 1) + (target - g_lo) / (g_hi - g_lo).clamp(min=1e-6)
        t_after = T + (target - G[:, -1:]) / g[:, -1:]
        t_before = target / g[:, :1]
        t_star = torch.where(target > G[:, -1:], t_after, torch.where(target < 0, t_before, t_in))

        z_end = ell + s * (G[:, -1:] - Gk) - LOGIT_THETA
        p_logit = z_end / sigma

        # Final quality from the predicted C fraction over days 28-35.
        win = G[:, 28 * 24:35 * 24]                               # (B, 168)
        ell_win = ell[..., None] + s[..., None] * (win[:, None, :] - Gk[..., None])
        mean_f = torch.sigmoid(ell_win).mean(-1)
        kappa = F.softplus(self.kappa) + 0.5
        Q = 100 * (1 - mean_f).clamp(min=1e-6) ** kappa

        return dict(p_logit=p_logit, t_star=t_star, Q=Q, ell=ell, s=s, sigma=sigma, Gk=Gk)


def make_config(arrays, **kw):
    """Config sized from the arrays produced by data.dataset.build."""
    return Config(
        proc_dim=arrays["proc"].shape[-1],
        n_prot_modules=arrays["prot_tok"].shape[2], prot_width=arrays["prot_tok"].shape[3],
        prot_flat_dim=arrays["prot_flat"].shape[-1],
        n_flux_modules=arrays["flux_tok"].shape[2] if "flux_tok" in arrays else 12,
        flux_width=arrays["flux_tok"].shape[3] if "flux_tok" in arrays else 8,
        flux_flat_dim=arrays["flux_flat"].shape[-1] if "flux_flat" in arrays else 0,
        img_dim=arrays["img"].shape[-1] if "img" in arrays else 17,
        **kw)

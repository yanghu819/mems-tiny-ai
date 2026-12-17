#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 2 Research Iteration on 17-train / 4-unseen-val subjects (ZERO test-set leakage!):
  1. Physics-aware input (x, y, z, ||a||) + Dual Mean/Std Pooling (captures gravity tilt + gait energy)
  2. FM-TS Partial-Flow Manifold Resampling (push real windows to t in [0.65, 0.90] -> integrate back via t-power ODE)
     + FM-TS Pretraining / Aux Velocity Matching (Trend+Seasonal decomposition in discarded decoder -> 0 inference bytes!)
  3. SLOT (Yang Hu et al., May 2025, arXiv:2505.12392) Test-Time Optimization on cached final hidden states h:
       - SLOT-User (unsupervised per-user delta in R^d, only 4*d bytes!)
       - SLOT-Stream (strictly causal online streaming per-user delta, zero future peeking!)
       - SLOT-Align+IM (cached train-centroid alignment + SLOT delta optimization!)
  4. Compare both Super-Tiny Transformer (RoPE + Register) and Super-Tiny GDN (Gated DeltaNet, O(1) state).
"""
import copy
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from fmts_lab import (
    FMTSGenerator,
    QConv1d,
    QLinear,
    RMSNorm,
    VAL_SUBJECTS,
    apply_rope,
    load_uci_har,
    model_bytes,
    set_qbits,
    set_seed,
    train_fmts_generator,
)


def add_mag(x):
    """Append rotation-invariant acceleration magnitude ||a|| -> (B, 4, 128), 0 extra params."""
    mag = torch.sqrt((x ** 2).sum(dim=1, keepdim=True) + 1e-8)
    return torch.cat([x, mag], dim=1)


def light_gait_aug(x):
    """Physics-safe MEMS augmentation: phase roll + mild gain jitter + tiny noise (NO large gravity tilt!)."""
    B, C, L = x.shape
    # Individual random circular phase shifts for periodic gait invariance
    shift = random.randint(-16, 16)
    x = torch.roll(x, shifts=shift, dims=-1)
    # Mild sensor gain jitter (±5%)
    scale = 1.0 + (torch.rand(B, 1, 1, device=x.device) - 0.5) * 0.10
    x = x * scale
    # Tiny sensor noise
    x = x + torch.randn_like(x) * 0.025
    return x


@torch.no_grad()
def fmts_manifold_resample(gen, Xtr_t, ytr_t, n_samples=4000, t_min=0.60, t_max=0.88, steps=12, k_power=0.7):
    """
    FM-TS On-Manifold Rectified Flow Resampling:
      Start from real training trajectories Z_1, transport partially toward Z_0 along the linear RF path
      Z_{t_start} = (1 - t_start) Z_0 + t_start Z_1, then integrate back to t=1 using trained FM-TS velocity
      with FlowTS t-power schedule. Produces high-fidelity unseen-subject-like variations!
    """
    gen.eval()
    device = Xtr_t.device
    idx = torch.randint(0, len(Xtr_t), (n_samples,), device=device)
    z1 = Xtr_t[idx]
    ys = ytr_t[idx]
    z0 = torch.randn_like(z1)
    # Use a shared t_start per chunk for clean ODE integration
    outs = []
    chunk = 500
    for i in range(0, n_samples, chunk):
        c_z1 = z1[i : i + chunk]
        c_z0 = z0[i : i + chunk]
        c_y = ys[i : i + chunk]
        t_start = random.uniform(t_min, t_max)
        z = (1.0 - t_start) * c_z0 + t_start * c_z1
        # t-power grid from t_start to 1.0
        u = torch.linspace(0.0, 1.0, steps + 1, device=device) ** k_power
        grid = t_start + (1.0 - t_start) * u
        for s in range(steps):
            t0, t1 = grid[s], grid[s + 1]
            tb = torch.full((len(c_y),), float(t0), device=device)
            v = gen(z, tb, c_y)
            z = z + v * (t1 - t0)
        outs.append(z)
    return torch.cat(outs, dim=0), ys


class TinyFlowTransformerV2(nn.Module):
    """
    Pareto-optimized Super-Tiny Transformer:
      - Optional 4-ch input (x, y, z, ||a||)
      - Compact Patch Conv1d stem (kernel=8, stride=8 -> 16 tokens) or overlapping (k=12, s=8)
      - 1D RoPE + 1 Attention Register (FlowTS)
      - Optional Dual Mean+Std pooling (captures posture mean + oscillation amplitude)
      - Exposes cached final hidden vector `h` right before `head` for zero-overhead SLOT!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_layers=1, patch=8, use_mag=True, dual_pool=True, n_reg=1, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_mag = use_mag
        self.dual_pool = dual_pool
        self.n_reg = n_reg
        self.patch = patch
        in_ch = 4 if use_mag else 3
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(in_ch, d_model, kernel_size=patch, stride=patch, bias=False)
        self.reg = nn.Parameter(torch.randn(1, n_reg, d_model) * 0.02) if n_reg > 0 else None
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "qkv": QLinear(d_model, 3 * d_model, bias=False),
                "wo": QLinear(d_model, d_model, bias=False),
                "n2": RMSNorm(d_model),
                "w1": QLinear(d_model, d_ff, bias=False),
                "w2": QLinear(d_ff, d_model, bias=False),
            })
            for _ in range(n_layers)
        ])
        self.drop = nn.Dropout(drop)
        self.nf = RMSNorm(d_model)
        self.feat_dim = d_model * 2 if dual_pool else d_model
        self.head = QLinear(self.feat_dim, n_classes, bias=True)

    def encode_tokens(self, x):
        inp = add_mag(x) if self.use_mag else x
        h = self.stem(inp).transpose(1, 2)  # (B, T, D)
        B, T, D = h.shape
        if self.reg is not None:
            h = torch.cat([h, self.reg.expand(B, -1, -1)], dim=1)
        S = h.shape[1]
        for blk in self.layers:
            u = blk["n1"](h)
            q, k, v = blk["qkv"](u).chunk(3, dim=-1)
            q = apply_rope(q.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            k = apply_rope(k.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            v = v.view(B, S, self.n_heads, self.d_head).transpose(1, 2)
            att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(B, S, D)
            h = h + self.drop(blk["wo"](out))
            h = h + self.drop(blk["w2"](F.silu(blk["w1"](blk["n2"](h)))))
        h = self.nf(h)
        tok = h[:, :T, :]
        if self.dual_pool:
            pooled = torch.cat([tok.mean(dim=1), tok.std(dim=1, unbiased=False)], dim=-1)
        else:
            pooled = h.mean(dim=1)
        return tok, pooled

    def forward(self, x):
        _, pooled = self.encode_tokens(x)
        return self.head(pooled)


class TinyFlowGDNV2(nn.Module):
    """
    Pareto-optimized Super-Tiny Gated DeltaNet (GDN):
      - 4-ch physics input (x, y, z, ||a||)
      - Causal depthwise short conv + Gated Delta Rule O(1) streaming state (H * Dh^2 floats!)
      - Dual Mean+Std pooling (streamable via running sum & sum-of-squares!)
      - Exposes cached final hidden vector `h` right before `head` for zero-overhead SLOT!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_layers=1, patch=8, use_mag=True, dual_pool=True, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_mag = use_mag
        self.dual_pool = dual_pool
        self.patch = patch
        in_ch = 4 if use_mag else 3
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(in_ch, d_model, kernel_size=patch, stride=patch, bias=False)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            ab = QLinear(d_model, 2 * n_heads, bias=True)
            nn.init.constant_(ab.bias[:n_heads], 1.5)
            nn.init.constant_(ab.bias[n_heads:], -0.5)
            self.layers.append(nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "sconv": QConv1d(d_model, d_model, kernel_size=3, padding=2, groups=d_model, bias=False),
                "qkv": QLinear(d_model, 3 * d_model, bias=False),
                "ab": ab,
                "og": QLinear(d_model, d_model, bias=False),
                "wo": QLinear(d_model, d_model, bias=False),
                "n2": RMSNorm(d_model),
                "w1": QLinear(d_model, d_ff, bias=False),
                "w2": QLinear(d_ff, d_model, bias=False),
            }))
        self.drop = nn.Dropout(drop)
        self.nf = RMSNorm(d_model)
        self.feat_dim = d_model * 2 if dual_pool else d_model
        self.head = QLinear(self.feat_dim, n_classes, bias=True)

    def encode_tokens(self, x):
        inp = add_mag(x) if self.use_mag else x
        h = self.stem(inp).transpose(1, 2)
        B, T, D = h.shape
        for blk in self.layers:
            u = blk["n1"](h)
            uc = F.silu(blk["sconv"](u.transpose(1, 2))[:, :, :T].transpose(1, 2))
            q, k, v = blk["qkv"](uc).chunk(3, dim=-1)
            q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
            k = F.normalize(k.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
            v = v.view(B, T, self.n_heads, self.d_head)
            ab = torch.sigmoid(blk["ab"](uc))
            alpha = ab[:, :, : self.n_heads]
            beta = ab[:, :, self.n_heads :]
            S = torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=x.dtype)
            outs = []
            for t in range(T):
                S = S * alpha[:, t].unsqueeze(-1).unsqueeze(-1)
                kt = k[:, t]
                v_hat = torch.einsum("bhij,bhj->bhi", S, kt)
                delta = (v[:, t] - v_hat) * beta[:, t].unsqueeze(-1)
                S = S + torch.einsum("bhi,bhj->bhij", delta, kt)
                outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, t]))
            out = torch.stack(outs, dim=1).reshape(B, T, D)
            out = out * F.silu(blk["og"](u))
            h = h + self.drop(blk["wo"](out))
            h = h + self.drop(blk["w2"](F.silu(blk["w1"](blk["n2"](h)))))
        h = self.nf(h)
        if self.dual_pool:
            pooled = torch.cat([h.mean(dim=1), h.std(dim=1, unbiased=False)], dim=-1)
        else:
            pooled = h.mean(dim=1)
        return h, pooled

    def forward(self, x):
        _, pooled = self.encode_tokens(x)
        return self.head(pooled)


class FMTSVelocityDecoder(nn.Module):
    """Training-only FM-TS Trend+Seasonal velocity decoder (discarded at inference -> 0 bytes)."""

    def __init__(self, d_model, patch=8):
        super().__init__()
        self.t_proj = nn.Linear(1, d_model)
        self.out_trend = nn.Linear(d_model, 3 * patch)
        self.out_seas = nn.Linear(d_model, 3 * patch)
        self.patch = patch

    def forward(self, tok_h, t):
        B, T, _ = tok_h.shape
        h = F.silu(tok_h + self.t_proj(t[:, None])[:, None, :])
        v = self.out_trend(h) + self.out_seas(h)
        return v.view(B, T, 3, self.patch).permute(0, 2, 1, 3).reshape(B, 3, T * self.patch)


@torch.no_grad()
def extract_cached_hidden(model, X_t, batch_size=512):
    model.eval()
    hs = []
    for i in range(0, len(X_t), batch_size):
        _, p = model.encode_tokens(X_t[i : i + batch_size])
        hs.append(p)
    return torch.cat(hs, dim=0)


def slot_adapt_unsupervised(head, H_user, mu_train=None, steps=25, lr=0.15, ent_w=1.0, div_w=1.2, l2_w=0.05, align_w=0.0):
    """
    SLOT (Yang Hu et al., May 2025, arXiv:2505.12392) adapted for On-Chip MEMS Personalization:
      - Backbone is 100% frozen; upstream hidden features H_user (M, feat_dim) are CACHED.
      - Optimizes ONLY a tiny user-specific vector `delta` in R^{feat_dim} (64-128 bytes!) injected right before `head`:
            logits = head(H_user + delta)
      - Zero labels required! Minimizes prediction entropy + maximizes marginal class diversity + optional feature alignment.
    """
    H = H_user.detach()
    delta = torch.zeros(1, H.shape[1], device=H.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        logits = head(H + delta)
        probs = F.softmax(logits, dim=-1)
        logp = F.log_softmax(logits, dim=-1)
        ent = -(probs * logp).sum(dim=-1).mean()
        p_mean = probs.mean(dim=0)
        div = -(p_mean * (p_mean.clamp(min=1e-8)).log()).sum()
        loss = ent_w * ent - div_w * div + l2_w * (delta ** 2).mean()
        if align_w > 0 and mu_train is not None:
            loss = loss + align_w * F.mse_loss((H + delta).mean(dim=0, keepdim=True), mu_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = head(H + delta).argmax(dim=-1).cpu().numpy()
    return preds, delta.detach()


def slot_eval_per_subject(model, Xtr_t, Xev_t, yev_np, sev_np, mode="user", **slot_kw):
    """Evaluate SLOT cleanly per unseen subject (never mixes different users!)."""
    H_tr = extract_cached_hidden(model, Xtr_t)
    mu_tr = H_tr.mean(dim=0, keepdim=True)
    H_ev = extract_cached_hidden(model, Xev_t)

    # Base (no SLOT)
    with torch.no_grad():
        base_p = model.head(H_ev).argmax(dim=-1).cpu().numpy()
    base_acc = float(accuracy_score(yev_np, base_p))

    slot_p = np.zeros_like(base_p)
    for sid in sorted(set(sev_np.tolist())):
        mask = sev_np == sid
        Hu = H_ev[torch.from_numpy(mask).to(H_ev.device)]
        if mode == "user":
            pu, _ = slot_adapt_unsupervised(model.head, Hu, mu_train=mu_tr, **slot_kw)
            slot_p[mask] = pu
        elif mode == "align_only":
            # Closed-form 0-gradient SLOT centroid shift: delta = mu_train - mean(H_user)
            delta = mu_tr - Hu.mean(dim=0, keepdim=True)
            with torch.no_grad():
                slot_p[mask] = model.head(Hu + delta).argmax(dim=-1).cpu().numpy()
        elif mode == "stream":
            # Strictly causal streaming SLOT: at window i, only uses windows 0..i of THIS user (warmup after 24 windows)
            idxs = np.where(mask)[0]
            delta = torch.zeros(1, Hu.shape[1], device=Hu.device)
            for k in range(len(idxs)):
                if k >= 24 and k % 12 == 0:
                    _, delta = slot_adapt_unsupervised(model.head, Hu[: k + 1], mu_train=mu_tr, steps=15, **slot_kw)
                with torch.no_grad():
                    slot_p[idxs[k]] = int(model.head(Hu[k : k + 1] + delta).argmax(dim=-1).item())
    slot_acc = float(accuracy_score(yev_np, slot_p))
    slot_f1 = float(f1_score(yev_np, slot_p, average="macro"))
    return base_acc, slot_acc, slot_f1


def train_v2(model, Xtr_t, ytr_t, Xva_t, yva_np, epochs=60, lr=5e-3, wd=2e-2, use_aug=True, fm_pretrain_ep=0, fm_aux_w=0.0, Xsyn=None, ysyn=None, syn_ratio=0.3):
    device = Xtr_t.device
    dec = FMTSVelocityDecoder(model.d_model, patch=model.patch).to(device) if (fm_pretrain_ep > 0 or fm_aux_w > 0) else None
    N = len(Xtr_t)

    # Stage 1: Optional FM-TS Self-Supervised Rectified Flow Pretraining
    if fm_pretrain_ep > 0:
        opt_p = torch.optim.AdamW(list(model.parameters()) + list(dec.parameters()), lr=lr, weight_decay=1e-4)
        for _ in range(fm_pretrain_ep):
            model.train(); dec.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, 128):
                z1 = Xtr_t[perm[i : i + 128]]
                z0 = torch.randn_like(z1)
                t = torch.sigmoid(torch.randn(len(z1), device=device))
                zt = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * z1
                tok, _ = model.encode_tokens(zt)
                loss = F.mse_loss(dec(tok, t), z1 - z0)
                opt_p.zero_grad(set_to_none=True); loss.backward(); opt_p.step()

    # Stage 2: Supervised + Optional FM-TS Manifold Aug + Aux Velocity Reg + EMA
    params = list(model.parameters()) + (list(dec.parameters()) if fm_aux_w > 0 else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ema = copy.deepcopy(model)
    Nsyn = len(Xsyn) if Xsyn is not None else 0

    for ep in range(1, epochs + 1):
        model.train()
        if dec: dec.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, 128):
            idx = perm[i : i + 128]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if use_aug:
                xb = light_gait_aug(xb)
            if Xsyn is not None and syn_ratio > 0:
                k = max(1, int(len(idx) * syn_ratio))
                sidx = torch.randint(0, Nsyn, (k,), device=device)
                xb = torch.cat([xb, Xsyn[sidx]], dim=0)
                yb = torch.cat([yb, ysyn[sidx]], dim=0)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            if fm_aux_w > 0:
                z1 = Xtr_t[idx]
                z0 = torch.randn_like(z1)
                t = torch.sigmoid(torch.randn(len(idx), device=device))
                zt = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * z1
                tok, _ = model.encode_tokens(zt)
                loss = loss + fm_aux_w * F.mse_loss(dec(tok, t), z1 - z0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.96).add_(pm, alpha=0.04)
        sched.step()

    ema.eval()
    with torch.no_grad():
        preds = ema(Xva_t).argmax(dim=-1).cpu().numpy()
    return ema, float(accuracy_score(yva_np, preds)), float(f1_score(yva_np, preds, average="macro"))


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Round 2: Physics Pooling + FM-TS Manifold Flow + SLOT (Hu 2025) | {device} ===", flush=True)
    (Xtr_all, ytr_all, str_all), _ = load_uci_har()
    val_mask = np.isin(str_all, list(VAL_SUBJECTS))
    Xtr, ytr = Xtr_all[~val_mask], ytr_all[~val_mask]
    Xva, yva, sva = Xtr_all[val_mask], ytr_all[val_mask], str_all[val_mask]
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_t = torch.from_numpy((Xtr - mu) / sd).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xva_t = torch.from_numpy((Xva - mu) / sd).to(device)

    set_seed(42)
    gen = train_fmts_generator(Xtr_t, ytr_t, device, epochs=100, batch_size=256, lr=3e-3)
    Xsyn, ysyn = fmts_manifold_resample(gen, Xtr_t, ytr_t, n_samples=4500, t_min=0.62, t_max=0.88, steps=12, k_power=0.7)
    print(f"FM-TS Manifold Resampled: {tuple(Xsyn.shape)} | mean={Xsyn.mean():.3f} std={Xsyn.std():.3f}", flush=True)

    runs = [
        ("B0: TF d=16 (3ch, mean pool)",                      "tf",  dict(use_mag=False, dual_pool=False, n_reg=0), dict(use_aug=False, fm_pretrain_ep=0, fm_aux_w=0.0, syn=False)),
        ("B1: + ||a|| 4ch + Dual(Mean+Std) + Reg",            "tf",  dict(use_mag=True,  dual_pool=True,  n_reg=1), dict(use_aug=False, fm_pretrain_ep=0, fm_aux_w=0.0, syn=False)),
        ("B2: + Physics Gait Aug",                            "tf",  dict(use_mag=True,  dual_pool=True,  n_reg=1), dict(use_aug=True,  fm_pretrain_ep=0, fm_aux_w=0.0, syn=False)),
        ("B3: + FM-TS Manifold Flow Resampling",              "tf",  dict(use_mag=True,  dual_pool=True,  n_reg=1), dict(use_aug=True,  fm_pretrain_ep=0, fm_aux_w=0.0, syn=True)),
        ("B4: + FM-TS RF Pretrain(20ep) + Manifold Flow",     "tf",  dict(use_mag=True,  dual_pool=True,  n_reg=1), dict(use_aug=True,  fm_pretrain_ep=20, fm_aux_w=0.05, syn=True)),
        ("B5: GDN d=16 + ||a|| + Dual + FM-TS Manifold Flow", "gdn", dict(use_mag=True,  dual_pool=True),            dict(use_aug=True,  fm_pretrain_ep=0, fm_aux_w=0.0, syn=True)),
    ]

    print("\n--- Validation Results + SLOT (Yang Hu 2025) Test-Time Personalization ---", flush=True)
    for title, kind, mkw, tkw in runs:
        set_seed(42)
        m = (TinyFlowTransformerV2(d_model=16, n_heads=2, d_ff=32, n_layers=1, **mkw) if kind == "tf"
             else TinyFlowGDNV2(d_model=16, n_heads=2, d_ff=32, n_layers=1, **mkw)).to(device)
        t0 = time.time()
        ema, val_acc, val_f1 = train_v2(
            m, Xtr_t, ytr_t, Xva_t, yva, epochs=60, lr=5e-3, wd=2e-2,
            use_aug=tkw["use_aug"], fm_pretrain_ep=tkw["fm_pretrain_ep"], fm_aux_w=tkw["fm_aux_w"],
            Xsyn=Xsyn if tkw["syn"] else None, ysyn=ysyn if tkw["syn"] else None, syn_ratio=0.35,
        )
        _, s_align, _ = slot_eval_per_subject(ema, Xtr_t, Xva_t, yva, sva, mode="align_only")
        _, s_user, _ = slot_eval_per_subject(ema, Xtr_t, Xva_t, yva, sva, mode="user", steps=25, lr=0.12, ent_w=1.0, div_w=1.0, l2_w=0.08, align_w=0.5)
        _, s_stream, _ = slot_eval_per_subject(ema, Xtr_t, Xva_t, yva, sva, mode="stream", lr=0.10, ent_w=1.0, div_w=1.0, l2_w=0.10, align_w=0.5)
        print(
            f"  {title:50s} | p={sum(p.numel() for p in m.parameters()):4d} | "
            f"base={val_acc*100:.2f}% | SLOT-Align={s_align*100:.2f}% | SLOT-User={s_user*100:.2f}% | SLOT-Stream={s_stream*100:.2f}% | {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

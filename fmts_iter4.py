#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 4 Surgical Iteration on 17-train / 4-unseen-val subjects (ZERO test leakage!):
  1. Pure Flow-ODE depth sweep (K=1, 2, 3, 4 with FlowTS t-power steps) on CLEAN C0 (Transformer & GDN)
  2. True FlowTS Trend-Preserving Seasonal Flow Matching:
       Keep physical gravity Trend intact, apply FM-TS Rectified Flow ONLY to the dynamic Seasonal residual!
  3. Latent Rectified Flow Regularizer (FM-Latent) + FM-SLOT (combining Yang Hu's FM-TS + SLOT at test time!)
  4. Architecture refinements: patch=8 vs overlapping conv stem (k=12, s=8), RMSNorm, weight-tied Flow-ODE GDN/TF.
"""
import copy
import math
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

from fmts_lab import (
    FMTSGenerator,
    QConv1d,
    QLinear,
    RMSNorm,
    VAL_SUBJECTS,
    apply_rope,
    load_uci_har,
    model_bytes,
    set_seed,
)
from fmts_iter3 import FlowODETinyGDN, FlowODETinyTransformer, eval_with_slot, get_hidden


def split_trend_seasonal(x, kernel=25):
    pad = kernel // 2
    trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), kernel_size=kernel, stride=1)
    return trend, x - trend


def train_seasonal_fmts(Xtr_t, ytr_t, device, epochs=100, batch_size=256, lr=3e-3):
    """
    Train FM-TS Rectified Flow Generator strictly on the DYNAMIC SEASONAL residual (x - trend),
    keeping physical gravity posture trend untouched!
    """
    _, S_tr = split_trend_seasonal(Xtr_t)
    s_std = S_tr.std().clamp(min=1e-4)
    S_norm = S_tr / s_std

    gen = FMTSGenerator(d_model=64, n_heads=4, n_layers=3, patch=8, n_classes=6, n_reg=2).to(device)
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    N = len(S_norm)
    for ep in range(1, epochs + 1):
        gen.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            z1 = S_norm[idx]
            yb = ytr_t[idx]
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(len(idx), device=device))
            zt = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * z1
            loss = F.mse_loss(gen(zt, t, yb), z1 - z0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if ep in (1, 50, epochs):
            print(f"  [Seasonal FM-TS Gen] ep {ep:03d}/{epochs} | rf_mse={tot/N:.4f}", flush=True)
    return gen, s_std


@torch.no_grad()
def sample_trend_preserving_fmts(gen, s_std, Xtr_t, ytr_t, n_samples=3600, t_min=0.65, t_max=0.90, steps=12, k_power=0.7):
    """
    FlowTS Trend-Preserving Synthesis:
      1. Decompose real window into Trend (gravity) + Seasonal (gait)
      2. Re-synthesize Seasonal via FM-TS Rectified Flow + t-power ODE
      3. Recombine: X_new = Trend_real + Seasonal_FMTS  (exact physical gravity preserved!)
    """
    gen.eval()
    device = Xtr_t.device
    idx = torch.randint(0, len(Xtr_t), (n_samples,), device=device)
    X_sel = Xtr_t[idx]
    ys = ytr_t[idx]
    trend, seas = split_trend_seasonal(X_sel)
    s_norm = seas / s_std
    z0 = torch.randn_like(s_norm)
    outs = []
    for i in range(0, n_samples, 500):
        cz1 = s_norm[i : i + 500]
        cz0 = z0[i : i + 500]
        cy = ys[i : i + 500]
        t_start = random.uniform(t_min, t_max)
        z = (1.0 - t_start) * cz0 + t_start * cz1
        u = torch.linspace(0.0, 1.0, steps + 1, device=device) ** k_power
        grid = t_start + (1.0 - t_start) * u
        for s in range(steps):
            t0, t1 = grid[s], grid[s + 1]
            tb = torch.full((len(cy),), float(t0), device=device)
            z = z + gen(z, tb, cy) * (t1 - t0)
        outs.append(z * s_std)
    seas_new = torch.cat(outs, dim=0)
    return trend + seas_new, ys


class LatentFlowHead(nn.Module):
    """
    Lightweight class-conditional Rectified Flow velocity network in the tiny d-dim hidden space!
      - Used during training as a Rectified Flow regularizer (organizes hidden clusters into clean straight-flow manifolds)
      - Optionally usable at test time for FM-SLOT (optimizes delta to stay on the learned latent flow manifold!)
    """

    def __init__(self, d_model, n_classes=6):
        super().__init__()
        self.c_emb = nn.Embedding(n_classes, d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model + 1, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, ht, t, y):
        inp = torch.cat([ht + self.c_emb(y), t[:, None]], dim=-1)
        return self.net(inp)


class MultiScaleStemFlowTF(FlowODETinyTransformer):
    """Overlap patch conv (k=12, s=8, pad=2 -> still 16 tokens) for smoother gait boundary modeling."""

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_steps=2, k_power=0.7, k_stem=12, n_reg=0, drop=0.1, n_classes=6):
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_steps=n_steps, k_power=k_power, patch=8, n_reg=n_reg, drop=drop, n_classes=n_classes)
        pad = (k_stem - 8) // 2
        self.stem = QConv1d(3, d_model, kernel_size=k_stem, stride=8, padding=pad, bias=False)


class MultiScaleStemFlowGDN(FlowODETinyGDN):
    """Overlap patch conv (k=12, s=8, pad=2 -> 16 tokens) + Flow-ODE Gated DeltaNet."""

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_steps=2, k_power=0.7, k_stem=12, drop=0.1, n_classes=6):
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_steps=n_steps, k_power=k_power, patch=8, drop=drop, n_classes=n_classes)
        pad = (k_stem - 8) // 2
        self.stem = QConv1d(3, d_model, kernel_size=k_stem, stride=8, padding=pad, bias=False)


def train_r4(model, Xtr_t, ytr_t, epochs=65, lr=5e-3, wd=2e-2, Xsyn=None, ysyn=None, syn_ratio=0.20, latent_fm_w=0.0, roll_aug=False):
    device = Xtr_t.device
    lfm = LatentFlowHead(model.d_model).to(device) if latent_fm_w > 0 else None
    params = list(model.parameters()) + (list(lfm.parameters()) if lfm else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ema = copy.deepcopy(model)
    N = len(Xtr_t)
    Nsyn = len(Xsyn) if Xsyn is not None else 0

    for ep in range(1, epochs + 1):
        model.train()
        if lfm: lfm.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, 128):
            idx = perm[i : i + 128]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if roll_aug:
                # Pure phase shift ONLY (100% gravity-preserving!)
                xb = torch.roll(xb, shifts=random.randint(-16, 16), dims=-1)
            if Xsyn is not None and syn_ratio > 0:
                k = max(1, int(len(idx) * syn_ratio))
                sidx = torch.randint(0, Nsyn, (k,), device=device)
                xb = torch.cat([xb, Xsyn[sidx]], dim=0)
                yb = torch.cat([yb, ysyn[sidx]], dim=0)

            h = model.encode_hidden(xb)
            logits = model.head(h)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)

            if lfm is not None:
                # Rectified Flow in latent space h (normalized scale)
                h1 = h
                h0 = torch.randn_like(h1)
                t = torch.sigmoid(torch.randn(len(h1), device=device))
                ht = (1.0 - t[:, None]) * h0 + t[:, None] * h1
                v_pred = lfm(ht, t, yb)
                loss = loss + latent_fm_w * F.mse_loss(v_pred, (h1 - h0).detach())

            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.96).add_(pm, alpha=0.04)
        sched.step()
    return ema, lfm


def fm_slot_eval(model, lfm, Xtr_t, ytr_t, Xev_t, yev_np, sev_np):
    """
    Compare:
      - Base (no test-time adaptation)
      - SLOT-Align (closed-form 64B user centroid shift)
      - FM-SLOT (centroid-init + SLOT entropy/diversity + Latent FM-TS manifold velocity consistency on cached H!)
      - SLOT-Stream (strictly causal online streaming)
    """
    base, al, slotpp, stream = eval_with_slot(model, Xtr_t, Xev_t, yev_np, sev_np)
    if lfm is None:
        return base, al, slotpp, stream

    # Compute FM-SLOT: optimize delta on cached H using SLOT (ent - div) + FM-TS latent flow velocity consistency!
    H_tr = get_hidden(model, Xtr_t)
    mu_tr = H_tr.mean(dim=0, keepdim=True)
    H_ev = get_hidden(model, Xev_t)
    lfm.eval()
    preds = np.zeros(len(yev_np), dtype=np.int64)
    for sid in sorted(set(sev_np.tolist())):
        mask = sev_np == sid
        Hu = H_ev[torch.from_numpy(mask).to(H_ev.device)].detach()
        d0 = (mu_tr - Hu.mean(dim=0, keepdim=True)).detach()
        delta = d0.clone().requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=0.06)
        torch.manual_seed(0)
        z0_fix = torch.randn_like(Hu)
        t_fix = torch.full((len(Hu),), 0.75, device=Hu.device)
        for _ in range(20):
            h_cur = Hu + delta
            logits = model.head(h_cur)
            probs = F.softmax(logits, dim=-1)
            logp = F.log_softmax(logits, dim=-1)
            ent = -(probs * logp).sum(dim=-1).mean()
            pm = probs.mean(dim=0)
            div = -(pm * pm.clamp(min=1e-8).log()).sum()
            # Pseudo-label weighted FM-TS velocity error at t=0.75 (pulls h+delta onto learned flow manifold!)
            yhat = logits.argmax(dim=-1).detach()
            ht = (1.0 - t_fix[:, None]) * z0_fix + t_fix[:, None] * h_cur
            v_pred = lfm(ht, t_fix, yhat)
            fm_loss = F.mse_loss(v_pred, h_cur - z0_fix)
            loss = ent - 1.0 * div + 0.15 * fm_loss + 0.25 * ((delta - d0) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            preds[mask] = model.head(Hu + delta).argmax(dim=-1).cpu().numpy()
    return base, al, float(accuracy_score(yev_np, preds)), stream


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Round 4: Clean Flow-ODE + Trend-Preserving Seasonal FM-TS + FM-SLOT | {device} ===", flush=True)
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
    gen_s, s_std = train_seasonal_fmts(Xtr_t, ytr_t, device, epochs=100)
    Xsyn, ysyn = sample_trend_preserving_fmts(gen_s, s_std, Xtr_t, ytr_t, n_samples=3600, t_min=0.68, t_max=0.90, steps=12, k_power=0.7)
    print(f"Trend-Preserving FM-TS Samples: {tuple(Xsyn.shape)} | mean={Xsyn.mean():.3f} std={Xsyn.std():.3f}", flush=True)

    exps = [
        ("D0: Clean TF d=16 K=1 (control)",                       lambda: FlowODETinyTransformer(16, 2, 32, n_steps=1), dict(syn=False, lfm=0.0, roll=False)),
        ("D1: Clean Flow-ODE TF d=16 K=2 (t-power)",              lambda: FlowODETinyTransformer(16, 2, 32, n_steps=2), dict(syn=False, lfm=0.0, roll=False)),
        ("D2: Clean Flow-ODE TF d=16 K=3 (t-power)",              lambda: FlowODETinyTransformer(16, 2, 32, n_steps=3), dict(syn=False, lfm=0.0, roll=False)),
        ("D3: Flow-ODE TF d=16 K=2 + Overlap Stem(k=12)",         lambda: MultiScaleStemFlowTF(16, 2, 32, n_steps=2, k_stem=12), dict(syn=False, lfm=0.0, roll=False)),
        ("D4: D3 + Trend-Preserving Seasonal FM-TS (20%)",        lambda: MultiScaleStemFlowTF(16, 2, 32, n_steps=2, k_stem=12), dict(syn=True,  lfm=0.0, roll=False)),
        ("D5: D3 + Trend-Preserving FM-TS + Phase Roll",          lambda: MultiScaleStemFlowTF(16, 2, 32, n_steps=2, k_stem=12), dict(syn=True,  lfm=0.0, roll=True)),
        ("D6: D4 + Latent FM-TS Reg + FM-SLOT",                   lambda: MultiScaleStemFlowTF(16, 2, 32, n_steps=2, k_stem=12), dict(syn=True,  lfm=0.15, roll=False)),
        ("D7: Clean Flow-ODE GDN d=16 K=1",                       lambda: FlowODETinyGDN(16, 2, 32, n_steps=1),         dict(syn=False, lfm=0.0, roll=False)),
        ("D8: Flow-ODE GDN d=16 K=2 + Overlap(k=12) + SeasFMTS",  lambda: MultiScaleStemFlowGDN(16, 2, 32, n_steps=2, k_stem=12), dict(syn=True, lfm=0.15, roll=False)),
        ("D9: Nano Flow-ODE TF d=8 K=2 + Overlap + SeasFMTS",     lambda: MultiScaleStemFlowTF(8, 2, 16, n_steps=2, k_stem=12),  dict(syn=True, lfm=0.15, roll=False)),
    ]
    print("\n--- Round 4 Validation Results (4 Unseen Subjects) ---", flush=True)
    for title, mk, cfg in exps:
        set_seed(42)
        m = mk().to(device)
        t0 = time.time()
        ema, lfm = train_r4(
            m, Xtr_t, ytr_t, epochs=65, lr=5e-3, wd=2e-2,
            Xsyn=Xsyn if cfg["syn"] else None, ysyn=ysyn if cfg["syn"] else None, syn_ratio=0.20,
            latent_fm_w=cfg["lfm"], roll_aug=cfg["roll"],
        )
        b, al, fm_s, st = fm_slot_eval(ema, lfm, Xtr_t, ytr_t, Xva_t, yva, sva)
        p = sum(x.numel() for x in m.parameters())
        print(
            f"  {title:54s} | p={p:4d} (INT4~{model_bytes(m,4):4d}B, INT8~{model_bytes(m,8):4d}B) | "
            f"base={b*100:.2f}% | Align={al*100:.2f}% | FM-SLOT={fm_s*100:.2f}% | Stream={st*100:.2f}% | {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

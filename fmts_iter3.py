#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 3 Iterative Research (Zero-Leakage 17-train / 4-unseen-val):
  Testing 4 breakthroughs on top of the clean B0 winner (89.84% -> 91.24% with SLOT):
    1. FM-TS Inter-Subject Rectified Flow Bridge (synthesizes realistic unseen-user gait by flowing
       same-class cross-subject interpolations back onto the physical MEMS manifold via t-power ODE!)
    2. Weight-Tied Continuous-Depth Flow Block (Flow-Transformer & Flow-GDN: reuse 1 tiny velocity block
       for K=2 or K=3 Euler ODE steps with FlowTS t-power step sizes -> 2-3x depth at ~0 extra bytes!)
    3. Multi-scale Architecture Check: Clean B0 Transformer vs Flow-ODE Transformer vs Clean GDN vs Flow-ODE GDN
    4. SLOT++ (Yang Hu 2025): Centroid-Aligned Initialization + Unsupervised Entropy/Diversity refinement on cached h,
       plus strict Causal Streaming SLOT++.
"""
import copy
import math
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from fmts_lab import (
    QConv1d,
    QLinear,
    RMSNorm,
    VAL_SUBJECTS,
    apply_rope,
    load_uci_har,
    model_bytes,
    set_seed,
    train_fmts_generator,
)
from fmts_iter2 import light_gait_aug


@torch.no_grad()
def fmts_intersubject_bridge(gen, Xtr_t, ytr_t, str_np, n_samples=5000, t_min=0.58, t_max=0.86, steps=12, k_power=0.7):
    """
    FM-TS Inter-Subject Rectified Flow Bridge:
      Pick two DIFFERENT training subjects performing the SAME activity y.
      Blend them with beta(2,2) weight -> add partial flow noise -> integrate back to t=1 along
      the learned FM-TS Rectified Flow velocity field with FlowTS t-power sampling.
      Unlike naive waveform Mixup (which cancels out-of-phase gait), the FM-TS velocity field
      snaps the bridge sample back onto crisp, physically realistic MEMS trajectories!
    """
    gen.eval()
    device = Xtr_t.device
    by_class = [np.where(ytr_t.cpu().numpy() == c)[0] for c in range(6)]
    idxA, idxB, ys = [], [], []
    per_c = n_samples // 6
    for c in range(6):
        pool = by_class[c]
        a = np.random.choice(pool, size=per_c, replace=True)
        b = np.random.choice(pool, size=per_c, replace=True)
        # Re-sample where subject matches so we encourage cross-subject bridges
        same = str_np[a] == str_np[b]
        if same.any():
            b[same] = np.random.choice(pool, size=int(same.sum()), replace=True)
        idxA.append(a); idxB.append(b); ys.append(np.full(per_c, c, dtype=np.int64))
    idxA = torch.from_numpy(np.concatenate(idxA)).to(device)
    idxB = torch.from_numpy(np.concatenate(idxB)).to(device)
    ys_t = torch.from_numpy(np.concatenate(ys)).to(device)

    lam = torch.distributions.Beta(2.0, 2.0).sample((len(ys_t), 1, 1)).to(device)
    z_mid = lam * Xtr_t[idxA] + (1.0 - lam) * Xtr_t[idxB]
    z0 = torch.randn_like(z_mid)

    outs = []
    chunk = 500
    for i in range(0, len(ys_t), chunk):
        cz1 = z_mid[i : i + chunk]
        cz0 = z0[i : i + chunk]
        cy = ys_t[i : i + chunk]
        t_start = random.uniform(t_min, t_max)
        z = (1.0 - t_start) * cz0 + t_start * cz1
        u = torch.linspace(0.0, 1.0, steps + 1, device=device) ** k_power
        grid = t_start + (1.0 - t_start) * u
        for s in range(steps):
            t0, t1 = grid[s], grid[s + 1]
            tb = torch.full((len(cy),), float(t0), device=device)
            z = z + gen(z, tb, cy) * (t1 - t0)
        outs.append(z)
    return torch.cat(outs, dim=0), ys_t


class FlowODETinyTransformer(nn.Module):
    """
    Weight-Tied Flow-ODE Super-Tiny Transformer:
      Integrates h_{k+1} = h_k + dt_k * Block(h_k + tau_emb[k]) for K steps using FlowTS t-power step sizes!
      Same byte footprint as a 1-layer Transformer, yet K=2..3x effective temporal reasoning depth!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_steps=1, k_power=0.7, patch=8, n_reg=0, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_steps = n_steps
        self.patch = patch
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(3, d_model, kernel_size=patch, stride=patch, bias=False)
        self.reg = nn.Parameter(torch.randn(1, n_reg, d_model) * 0.02) if n_reg > 0 else None
        self.tau_emb = nn.Parameter(torch.zeros(n_steps, 1, 1, d_model)) if n_steps > 1 else None
        # Compute FlowTS t-power step widths summing to 1.0 (or 1.0 if single step)
        if n_steps > 1:
            grid = torch.linspace(0.0, 1.0, n_steps + 1) ** k_power
            self.register_buffer("dts", grid[1:] - grid[:-1])
        else:
            self.register_buffer("dts", torch.ones(1))
        self.n1 = RMSNorm(d_model)
        self.qkv = QLinear(d_model, 3 * d_model, bias=False)
        self.wo = QLinear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = QLinear(d_model, d_ff, bias=False)
        self.w2 = QLinear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(drop)
        self.nf = RMSNorm(d_model)
        self.head = QLinear(d_model, n_classes, bias=True)

    def encode_hidden(self, x):
        h = self.stem(x).transpose(1, 2)  # (B, T, D)
        B, T, D = h.shape
        if self.reg is not None:
            h = torch.cat([h, self.reg.expand(B, -1, -1)], dim=1)
        S = h.shape[1]
        for k in range(self.n_steps):
            dt = self.dts[k]
            hk = h + self.tau_emb[k] if self.tau_emb is not None else h
            u = self.n1(hk)
            q, k_, v = self.qkv(u).chunk(3, dim=-1)
            q = apply_rope(q.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            k_ = apply_rope(k_.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            v = v.view(B, S, self.n_heads, self.d_head).transpose(1, 2)
            att = F.softmax((q @ k_.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(B, S, D)
            dh1 = self.drop(self.wo(out))
            dh2 = self.drop(self.w2(F.silu(self.w1(self.n2(hk + dt * dh1)))))
            h = h + dt * (dh1 + dh2)
        h = self.nf(h)
        return h.mean(dim=1)

    def forward(self, x):
        return self.head(self.encode_hidden(x))


class FlowODETinyGDN(nn.Module):
    """
    Clean Weight-Tied Flow-ODE Super-Tiny Gated DeltaNet (3ch, mean pool, O(1) streaming state!).
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_steps=1, k_power=0.7, patch=8, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_steps = n_steps
        self.patch = patch
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(3, d_model, kernel_size=patch, stride=patch, bias=False)
        self.tau_emb = nn.Parameter(torch.zeros(n_steps, 1, 1, d_model)) if n_steps > 1 else None
        if n_steps > 1:
            grid = torch.linspace(0.0, 1.0, n_steps + 1) ** k_power
            self.register_buffer("dts", grid[1:] - grid[:-1])
        else:
            self.register_buffer("dts", torch.ones(1))
        self.n1 = RMSNorm(d_model)
        self.sconv = QConv1d(d_model, d_model, kernel_size=3, padding=2, groups=d_model, bias=False)
        self.qkv = QLinear(d_model, 3 * d_model, bias=False)
        self.ab = QLinear(d_model, 2 * n_heads, bias=True)
        nn.init.constant_(self.ab.bias[:n_heads], 1.5)
        nn.init.constant_(self.ab.bias[n_heads:], -0.5)
        self.og = QLinear(d_model, d_model, bias=False)
        self.wo = QLinear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = QLinear(d_model, d_ff, bias=False)
        self.w2 = QLinear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(drop)
        self.nf = RMSNorm(d_model)
        self.head = QLinear(d_model, n_classes, bias=True)

    def encode_hidden(self, x):
        h = self.stem(x).transpose(1, 2)
        B, T, D = h.shape
        for k in range(self.n_steps):
            dt = self.dts[k]
            hk = h + self.tau_emb[k] if self.tau_emb is not None else h
            u = self.n1(hk)
            uc = F.silu(self.sconv(u.transpose(1, 2))[:, :, :T].transpose(1, 2))
            q, k_, v = self.qkv(uc).chunk(3, dim=-1)
            q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
            k_ = F.normalize(k_.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
            v = v.view(B, T, self.n_heads, self.d_head)
            ab = torch.sigmoid(self.ab(uc))
            alpha, beta = ab[:, :, : self.n_heads], ab[:, :, self.n_heads :]
            S = torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=x.dtype)
            outs = []
            for t in range(T):
                S = S * alpha[:, t].unsqueeze(-1).unsqueeze(-1)
                kt = k_[:, t]
                v_hat = torch.einsum("bhij,bhj->bhi", S, kt)
                S = S + torch.einsum("bhi,bhj->bhij", (v[:, t] - v_hat) * beta[:, t].unsqueeze(-1), kt)
                outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, t]))
            out = torch.stack(outs, dim=1).reshape(B, T, D) * F.silu(self.og(u))
            dh1 = self.drop(self.wo(out))
            dh2 = self.drop(self.w2(F.silu(self.w1(self.n2(hk + dt * dh1)))))
            h = h + dt * (dh1 + dh2)
        return self.nf(h).mean(dim=1)

    def forward(self, x):
        return self.head(self.encode_hidden(x))


@torch.no_grad()
def get_hidden(model, X_t, batch_size=512):
    model.eval()
    return torch.cat([model.encode_hidden(X_t[i : i + batch_size]) for i in range(0, len(X_t), batch_size)], dim=0)


def slot_pp_adapt(head, H_user, mu_train, steps=20, lr=0.08, ent_w=1.0, div_w=1.0, l2_w=0.15):
    """
    SLOT++ (Yang Hu 2025):
      Initialize delta at closed-form user centroid shift `delta_0 = mu_train - mean(H_user)`,
      then refine `delta` via lightweight SLOT optimization on cached hidden features H_user!
      Only `feat_dim` floats (64 B for d=16), ZERO backbone backprop, ZERO labels!
    """
    H = H_user.detach()
    delta0 = (mu_train - H.mean(dim=0, keepdim=True)).detach()
    delta = delta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        logits = head(H + delta)
        probs = F.softmax(logits, dim=-1)
        logp = F.log_softmax(logits, dim=-1)
        ent = -(probs * logp).sum(dim=-1).mean()
        pm = probs.mean(dim=0)
        div = -(pm * pm.clamp(min=1e-8).log()).sum()
        # Anchor to delta0 so SLOT refines around the aligned centroid without drifting
        loss = ent_w * ent - div_w * div + l2_w * ((delta - delta0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        preds = head(H + delta).argmax(dim=-1).cpu().numpy()
    return preds, delta.detach()


def eval_with_slot(model, Xtr_t, Xev_t, yev_np, sev_np):
    H_tr = get_hidden(model, Xtr_t)
    mu_tr = H_tr.mean(dim=0, keepdim=True)
    H_ev = get_hidden(model, Xev_t)
    with torch.no_grad():
        base_p = model.head(H_ev).argmax(dim=-1).cpu().numpy()
    p_align = np.zeros_like(base_p)
    p_slotpp = np.zeros_like(base_p)
    p_stream = np.zeros_like(base_p)
    for sid in sorted(set(sev_np.tolist())):
        mask = sev_np == sid
        Hu = H_ev[torch.from_numpy(mask).to(H_ev.device)]
        # 1) Closed-form SLOT centroid shift
        d0 = mu_tr - Hu.mean(dim=0, keepdim=True)
        with torch.no_grad():
            p_align[mask] = model.head(Hu + d0).argmax(dim=-1).cpu().numpy()
        # 2) SLOT++ (centroid-init + gradient refinement on cached H)
        pu, _ = slot_pp_adapt(model.head, Hu, mu_tr)
        p_slotpp[mask] = pu
        # 3) Strictly causal online streaming SLOT++ (updates running delta using ONLY past windows 0..k)
        idxs = np.where(mask)[0]
        cur_d = torch.zeros_like(d0)
        for k in range(len(idxs)):
            if k >= 16 and k % 16 == 0:
                _, cur_d = slot_pp_adapt(model.head, Hu[: k + 1], mu_tr, steps=15)
            elif k >= 8:
                # smooth online centroid blend before first gradient step
                cur_d = 0.5 * (mu_tr - Hu[: k + 1].mean(dim=0, keepdim=True))
            with torch.no_grad():
                p_stream[idxs[k]] = int(model.head(Hu[k : k + 1] + cur_d).argmax(dim=-1).item())
    return (
        float(accuracy_score(yev_np, base_p)),
        float(accuracy_score(yev_np, p_align)),
        float(accuracy_score(yev_np, p_slotpp)),
        float(accuracy_score(yev_np, p_stream)),
    )


def fit_clean(model, Xtr_t, ytr_t, epochs=60, lr=5e-3, wd=2e-2, use_aug=False, Xsyn=None, ysyn=None, syn_ratio=0.35, teacher=None, kd_w=0.0):
    device = Xtr_t.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ema = copy.deepcopy(model)
    N = len(Xtr_t)
    Nsyn = len(Xsyn) if Xsyn is not None else 0
    for ep in range(1, epochs + 1):
        model.train()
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
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            if teacher is not None and kd_w > 0:
                with torch.no_grad():
                    t_logits = teacher(xb)
                T_kd = 2.0
                kd = F.kl_div(F.log_softmax(logits / T_kd, dim=-1), F.softmax(t_logits / T_kd, dim=-1), reduction="batchmean") * (T_kd * T_kd)
                loss = (1.0 - kd_w) * loss + kd_w * kd
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.96).add_(pm, alpha=0.04)
        sched.step()
    return ema


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Round 3: FM-TS Inter-Subject Bridge + Flow-ODE Block + Distillation + SLOT++ | {device} ===", flush=True)
    (Xtr_all, ytr_all, str_all), _ = load_uci_har()
    val_mask = np.isin(str_all, list(VAL_SUBJECTS))
    Xtr, ytr, str_ = Xtr_all[~val_mask], ytr_all[~val_mask], str_all[~val_mask]
    Xva, yva, sva = Xtr_all[val_mask], ytr_all[val_mask], str_all[val_mask]
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_t = torch.from_numpy((Xtr - mu) / sd).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xva_t = torch.from_numpy((Xva - mu) / sd).to(device)

    set_seed(42)
    gen = train_fmts_generator(Xtr_t, ytr_t, device, epochs=100, batch_size=256, lr=3e-3)
    Xbr, ybr = fmts_intersubject_bridge(gen, Xtr_t, ytr_t, str_, n_samples=5400, t_min=0.58, t_max=0.86, steps=12, k_power=0.7)
    print(f"FM-TS Inter-Subject Flow Bridge: {tuple(Xbr.shape)} | mean={Xbr.mean():.3f} std={Xbr.std():.3f}", flush=True)

    # Strong teacher (d=48, 2-step Flow-ODE Transformer) trained ONLY on 17 train subjects + FM-TS Bridge
    set_seed(42)
    teacher = FlowODETinyTransformer(d_model=48, n_heads=4, d_ff=96, n_steps=2, k_power=0.7, n_reg=1, drop=0.15).to(device)
    teacher = fit_clean(teacher, Xtr_t, ytr_t, epochs=60, lr=4e-3, wd=2e-2, use_aug=True, Xsyn=Xbr, ysyn=ybr, syn_ratio=0.40)
    t_base, t_al, t_pp, t_st = eval_with_slot(teacher, Xtr_t, Xva_t, yva, sva)
    print(f"  [Teacher d=48 Flow-ODE-TF] p={sum(p.numel() for p in teacher.parameters())} | base={t_base*100:.2f}% | Align={t_al*100:.2f}% | SLOT++={t_pp*100:.2f}% | Stream={t_st*100:.2f}%", flush=True)

    exps = [
        ("C0: Clean TF d=16 (1-step baseline)",                    lambda: FlowODETinyTransformer(16, 2, 32, n_steps=1, n_reg=0), dict(use_aug=False, syn=False, kd=0.0)),
        ("C1: + FM-TS Inter-Subject Bridge + GaitAug",             lambda: FlowODETinyTransformer(16, 2, 32, n_steps=1, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.0)),
        ("C2: Flow-ODE TF d=16 (K=2 t-power steps) + Bridge",      lambda: FlowODETinyTransformer(16, 2, 32, n_steps=2, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.0)),
        ("C3: Flow-ODE TF d=16 (K=3 t-power steps) + Bridge",      lambda: FlowODETinyTransformer(16, 2, 32, n_steps=3, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.0)),
        ("C4: Flow-ODE TF d=16 (K=2) + Bridge + Teacher KD",       lambda: FlowODETinyTransformer(16, 2, 32, n_steps=2, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.4)),
        ("C5: Clean GDN d=16 (1-step) + FM-TS Bridge",             lambda: FlowODETinyGDN(16, 2, 32, n_steps=1),                  dict(use_aug=True,  syn=True,  kd=0.0)),
        ("C6: Flow-ODE GDN d=16 (K=2) + FM-TS Bridge + KD",        lambda: FlowODETinyGDN(16, 2, 32, n_steps=2),                  dict(use_aug=True,  syn=True,  kd=0.4)),
        ("C7: Nano Flow-ODE TF d=8 (K=2, ~700p) + Bridge + KD",    lambda: FlowODETinyTransformer(8,  2, 16, n_steps=2, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.4)),
        ("C8: Micro Flow-ODE TF d=12 (K=2, ~1.5Kp) + Bridge + KD", lambda: FlowODETinyTransformer(12, 2, 24, n_steps=2, n_reg=1), dict(use_aug=True,  syn=True,  kd=0.4)),
    ]
    print("\n--- Round 3 Validation Results (4 Unseen Subjects) ---", flush=True)
    for title, mk, cfg in exps:
        set_seed(42)
        m = mk().to(device)
        t0 = time.time()
        ema = fit_clean(
            m, Xtr_t, ytr_t, epochs=60, lr=5e-3, wd=2e-2,
            use_aug=cfg["use_aug"],
            Xsyn=Xbr if cfg["syn"] else None, ysyn=ybr if cfg["syn"] else None, syn_ratio=0.40,
            teacher=teacher if cfg["kd"] > 0 else None, kd_w=cfg["kd"],
        )
        b, al, pp, st = eval_with_slot(ema, Xtr_t, Xva_t, yva, sva)
        p = sum(x.numel() for x in m.parameters())
        print(
            f"  {title:54s} | p={p:4d} (INT4~{model_bytes(m,4):4d}B, INT8~{model_bytes(m,8):4d}B) | "
            f"base={b*100:.2f}% | Align={al*100:.2f}% | SLOT++={pp*100:.2f}% | Stream={st*100:.2f}% | {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

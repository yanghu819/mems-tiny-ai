#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 5 Breakthrough Iteration on 17-train / 4-unseen-val subjects (ZERO test leakage!):
  Root-cause fix discovered from Rounds 1-4:
    RMSNorm before classification erased absolute DC gravity offset (hurting Standing by -13% vs 136B tree!).
  True FlowTS (Hu et al.) Dual-Branch Physical Decomposition + Direct Rectified Flow Classification + SLOT (Hu 2025):
    1. Trend Branch (NO RMSNorm): exact DC gravity & stillness summary [mean_xyz, std_xyz, mean_mag, std_mag] (8 floats -> ~48B!)
    2. Seasonal Branch: detrended dynamic gait waveform (x - window_mean) -> Super-Tiny Transformer or Super-Tiny GDN!
    3. Direct Rectified Flow Prototype Transport (FM-Proto):
         Learn a tiny velocity field v_theta(h_t, t) transporting z_0 = h_enc toward target class prototype p_y along
         straight RF paths z_t = (1-t) h_enc + t p_y with FlowTS t-power ODE integration!
    4. Seasonal FM-TS Generative Augmentation (ONLY on detrended seasonal branch -> never corrupts static gravity!)
    5. SLOT (Hu et al. 2025) on fused final hidden [h_seq, trend]: literally auto-calibrates each unseen user's
       waist-holster mounting angle with ZERO labels and only ~80-96 bytes!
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
from fmts_iter4 import sample_trend_preserving_fmts, train_seasonal_fmts


def extract_trend_and_seasonal(x):
    """
    Physical FlowTS Decomposition (0 learnable parameters!):
      - Trend summary (8 dims, NO RMSNorm!): [mean_x, mean_y, mean_z, std_x, std_y, std_z, mean_mag, std_mag]
        Preserves exact DC gravity orientation + overall stillness/energy!
      - Seasonal dynamic signal (3, 128): x - mean(x, dim=-1) (pure zero-mean oscillatory gait!)
    """
    mean_xyz = x.mean(dim=-1)                        # (B, 3)
    std_xyz = x.std(dim=-1, unbiased=False)          # (B, 3)
    mag = torch.sqrt((x ** 2).sum(dim=1) + 1e-8)     # (B, 128)
    mean_mag = mag.mean(dim=-1, keepdim=True)        # (B, 1)
    std_mag = mag.std(dim=-1, unbiased=False, keepdim=True)  # (B, 1)
    trend_feat = torch.cat([mean_xyz, std_xyz, mean_mag, std_mag], dim=-1)  # (B, 8)
    seasonal = x - mean_xyz.unsqueeze(-1)            # (B, 3, 128)
    return trend_feat, seasonal


class FlowTSDualTransformer(nn.Module):
    """
    FlowTS Dual-Branch Super-Tiny Transformer:
      - Seasonal branch: Super-Tiny RoPE Transformer on detrended dynamic gait (x - mean_xyz)
      - Trend branch: unnormalized 8-dim gravity/posture vector skipped directly past RMSNorm
      - Optional FM-Proto: 3-step FlowTS t-power Rectified Flow velocity refinement in final latent space!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, patch=8, drop=0.1, use_fm_proto=False, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_fm_proto = use_fm_proto
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(3, d_model, kernel_size=patch, stride=patch, bias=False)
        self.n1 = RMSNorm(d_model)
        self.qkv = QLinear(d_model, 3 * d_model, bias=False)
        self.wo = QLinear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = QLinear(d_model, d_ff, bias=False)
        self.w2 = QLinear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(drop)
        self.nf = RMSNorm(d_model)
        self.feat_dim = d_model + 8
        if use_fm_proto:
            # Tiny Rectified Flow velocity field in fused (d_model + 8)-dim space!
            fd = self.feat_dim
            self.v_w1 = QLinear(fd + 1, fd, bias=True)
            self.v_w2 = QLinear(fd, fd, bias=True)
            self.protos = nn.Parameter(torch.randn(n_classes, fd) * 0.5)
        self.head = QLinear(self.feat_dim, n_classes, bias=True)

    def encode_raw(self, x):
        trend_feat, seas = extract_trend_and_seasonal(x)
        h = self.stem(seas).transpose(1, 2)  # (B, 16, D)
        B, T, D = h.shape
        u = self.n1(h)
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = apply_rope(k.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        h = h + self.drop(self.wo(out))
        h = h + self.drop(self.w2(F.silu(self.w1(self.n2(h)))))
        h_seq = self.nf(h).mean(dim=1)
        return torch.cat([h_seq, trend_feat], dim=-1)  # (B, D + 8)

    def velocity(self, ht, t):
        inp = torch.cat([ht, t[:, None]], dim=-1)
        return self.v_w2(F.silu(self.v_w1(inp)))

    def flow_refine(self, h0, steps=3, k_power=0.7):
        """Integrate h along learned Rectified Flow velocity field using FlowTS t-power step grid."""
        z = h0
        grid = torch.linspace(0.0, 1.0, steps + 1, device=h0.device) ** k_power
        for s in range(steps):
            t0, t1 = grid[s], grid[s + 1]
            tb = torch.full((len(z),), float(t0), device=h0.device)
            z = z + self.velocity(z, tb) * (t1 - t0)
        return z

    def encode_hidden(self, x):
        h0 = self.encode_raw(x)
        return self.flow_refine(h0) if self.use_fm_proto else h0

    def forward(self, x):
        return self.head(self.encode_hidden(x))


class FlowTSDualGDN(nn.Module):
    """
    FlowTS Dual-Branch Super-Tiny Gated DeltaNet (GDN):
      - Seasonal branch: O(1) streaming Gated DeltaNet on detrended dynamic gait (zero KV cache!)
      - Trend branch: 8-dim exact gravity/posture vector (computable via streaming running sums!)
      - Optional FM-Proto: 3-step FlowTS t-power Rectified Flow velocity refinement!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, patch=8, drop=0.1, use_fm_proto=False, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_fm_proto = use_fm_proto
        d_ff = d_ff or (d_model * 2)
        self.stem = QConv1d(3, d_model, kernel_size=patch, stride=patch, bias=False)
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
        self.feat_dim = d_model + 8
        if use_fm_proto:
            fd = self.feat_dim
            self.v_w1 = QLinear(fd + 1, fd, bias=True)
            self.v_w2 = QLinear(fd, fd, bias=True)
            self.protos = nn.Parameter(torch.randn(n_classes, fd) * 0.5)
        self.head = QLinear(self.feat_dim, n_classes, bias=True)

    def encode_raw(self, x):
        trend_feat, seas = extract_trend_and_seasonal(x)
        h = self.stem(seas).transpose(1, 2)
        B, T, D = h.shape
        u = self.n1(h)
        uc = F.silu(self.sconv(u.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q, k, v = self.qkv(uc).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        v = v.view(B, T, self.n_heads, self.d_head)
        ab = torch.sigmoid(self.ab(uc))
        alpha, beta = ab[:, :, : self.n_heads], ab[:, :, self.n_heads :]
        S = torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            S = S * alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            kt = k[:, t]
            v_hat = torch.einsum("bhij,bhj->bhi", S, kt)
            S = S + torch.einsum("bhi,bhj->bhij", (v[:, t] - v_hat) * beta[:, t].unsqueeze(-1), kt)
            outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, t]))
        out = torch.stack(outs, dim=1).reshape(B, T, D) * F.silu(self.og(u))
        h = h + self.drop(self.wo(out))
        h = h + self.drop(self.w2(F.silu(self.w1(self.n2(h)))))
        h_seq = self.nf(h).mean(dim=1)
        return torch.cat([h_seq, trend_feat], dim=-1)

    def velocity(self, ht, t):
        inp = torch.cat([ht, t[:, None]], dim=-1)
        return self.v_w2(F.silu(self.v_w1(inp)))

    def flow_refine(self, h0, steps=3, k_power=0.7):
        z = h0
        grid = torch.linspace(0.0, 1.0, steps + 1, device=h0.device) ** k_power
        for s in range(steps):
            t0, t1 = grid[s], grid[s + 1]
            tb = torch.full((len(z),), float(t0), device=h0.device)
            z = z + self.velocity(z, tb) * (t1 - t0)
        return z

    def encode_hidden(self, x):
        h0 = self.encode_raw(x)
        return self.flow_refine(h0) if self.use_fm_proto else h0

    def forward(self, x):
        return self.head(self.encode_hidden(x))


@torch.no_grad()
def get_h(model, X_t, bs=512):
    model.eval()
    return torch.cat([model.encode_hidden(X_t[i : i + bs]) for i in range(0, len(X_t), bs)], dim=0)


def slot_eval_dual(model, Xtr_t, Xev_t, yev_np, sev_np):
    """Evaluate Base, SLOT-Align (0-grad centroid shift), SLOT++ (cached delta opt), and Causal Streaming SLOT."""
    H_tr = get_h(model, Xtr_t)
    mu_tr = H_tr.mean(dim=0, keepdim=True)
    H_ev = get_h(model, Xev_t)
    with torch.no_grad():
        p_base = model.head(H_ev).argmax(dim=-1).cpu().numpy()

    p_al = np.zeros_like(p_base)
    p_pp = np.zeros_like(p_base)
    p_st = np.zeros_like(p_base)
    for sid in sorted(set(sev_np.tolist())):
        mask = sev_np == sid
        Hu = H_ev[torch.from_numpy(mask).to(H_ev.device)].detach()
        d0 = (mu_tr - Hu.mean(dim=0, keepdim=True)).detach()
        with torch.no_grad():
            p_al[mask] = model.head(Hu + d0).argmax(dim=-1).cpu().numpy()

        # SLOT++: centroid-initialized + light entropy-diversity refinement on cached H
        delta = d0.clone().requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=0.05)
        for _ in range(18):
            logits = model.head(Hu + delta)
            probs = F.softmax(logits, dim=-1)
            logp = F.log_softmax(logits, dim=-1)
            ent = -(probs * logp).sum(dim=-1).mean()
            pm = probs.mean(dim=0)
            div = -(pm * pm.clamp(min=1e-8).log()).sum()
            loss = ent - 1.0 * div + 0.3 * ((delta - d0) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p_pp[mask] = model.head(Hu + delta).argmax(dim=-1).cpu().numpy()

        # Strictly causal online streaming SLOT (only uses past windows 0..k of this user)
        idxs = np.where(mask)[0]
        for k in range(len(idxs)):
            if k < 8:
                dk = torch.zeros_like(d0)
            else:
                w = min(1.0, k / 48.0)
                dk = w * (mu_tr - Hu[: k + 1].mean(dim=0, keepdim=True))
            with torch.no_grad():
                p_st[idxs[k]] = int(model.head(Hu[k : k + 1] + dk).argmax(dim=-1).item())
    return (
        float(accuracy_score(yev_np, p_base)),
        float(accuracy_score(yev_np, p_al)),
        float(accuracy_score(yev_np, p_pp)),
        float(accuracy_score(yev_np, p_st)),
    )


def train_r5(model, Xtr_t, ytr_t, epochs=65, lr=5e-3, wd=2e-2, Xsyn=None, ysyn=None, syn_ratio=0.25, fm_proto_w=0.4):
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
            if Xsyn is not None and syn_ratio > 0:
                k = max(1, int(len(idx) * syn_ratio))
                sidx = torch.randint(0, Nsyn, (k,), device=device)
                xb = torch.cat([xb, Xsyn[sidx]], dim=0)
                yb = torch.cat([yb, ysyn[sidx]], dim=0)

            h0 = model.encode_raw(xb)
            if model.use_fm_proto:
                # Direct Rectified Flow Matching from h0 -> class prototype p_y!
                py = model.protos[yb]
                t = torch.sigmoid(torch.randn(len(xb), device=device))  # Logit-Normal t (FlowTS)
                ht = (1.0 - t[:, None]) * h0 + t[:, None] * py
                v_pred = model.velocity(ht, t)
                rf_loss = F.mse_loss(v_pred, py - h0.detach())
                # Classify after 3-step FlowTS t-power ODE transport
                h1 = model.flow_refine(h0, steps=3, k_power=0.7)
                logits = model.head(h1)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05) + fm_proto_w * rf_loss
            else:
                logits = model.head(h0)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)

            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.96).add_(pm, alpha=0.04)
        sched.step()
    return ema


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Round 5: FlowTS Dual-Branch (Trend+Seasonal) + FM-Proto + SLOT | {device} ===", flush=True)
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
    Xsyn, ysyn = sample_trend_preserving_fmts(gen_s, s_std, Xtr_t, ytr_t, n_samples=4000, t_min=0.65, t_max=0.90, steps=12, k_power=0.7)

    exps = [
        ("E1: FlowTS Dual-Branch TF d=16 (no FM-TS aug)",     lambda: FlowTSDualTransformer(16, 2, 32, use_fm_proto=False), False),
        ("E2: E1 + Seasonal FM-TS Flow Aug",                  lambda: FlowTSDualTransformer(16, 2, 32, use_fm_proto=False), True),
        ("E3: E2 + FM-Proto Rectified Flow (3-step t-power)", lambda: FlowTSDualTransformer(16, 2, 32, use_fm_proto=True),  True),
        ("E4: FlowTS Dual-Branch GDN d=16 (no aug)",          lambda: FlowTSDualGDN(16, 2, 32, use_fm_proto=False),         False),
        ("E5: E4 + Seasonal FM-TS Flow Aug",                  lambda: FlowTSDualGDN(16, 2, 32, use_fm_proto=False),         True),
        ("E6: E5 + FM-Proto Rectified Flow (3-step t-power)", lambda: FlowTSDualGDN(16, 2, 32, use_fm_proto=True),          True),
        ("E7: Nano Dual-Branch TF d=6 (~530p) + FM-TS",       lambda: FlowTSDualTransformer(6,  2, 12, use_fm_proto=False), True),
        ("E8: Nano Dual-Branch TF d=8 (~800p) + FM-TS",       lambda: FlowTSDualTransformer(8,  2, 16, use_fm_proto=False), True),
        ("E9: Nano Dual-Branch GDN d=8 (~960p) + FM-TS",      lambda: FlowTSDualGDN(8,  2, 16, use_fm_proto=False),         True),
        ("E10: Micro Dual-Branch TF d=12 + FM-Proto + FM-TS", lambda: FlowTSDualTransformer(12, 2, 24, use_fm_proto=True),  True),
    ]
    print("\n--- Round 5 Validation Results (4 Unseen Subjects) ---", flush=True)
    for title, mk, use_syn in exps:
        set_seed(42)
        m = mk().to(device)
        t0 = time.time()
        ema = train_r5(m, Xtr_t, ytr_t, epochs=65, lr=5e-3, wd=2e-2,
                       Xsyn=Xsyn if use_syn else None, ysyn=ysyn if use_syn else None, syn_ratio=0.25)
        b, al, pp, st = slot_eval_dual(ema, Xtr_t, Xva_t, yva, sva)
        p = sum(x.numel() for x in m.parameters())
        print(
            f"  {title:52s} | p={p:4d} (INT4~{model_bytes(m,4):4d}B, INT8~{model_bytes(m,8):4d}B) | "
            f"base={b*100:.2f}% | Align={al*100:.2f}% | SLOT++={pp*100:.2f}% | Stream={st*100:.2f}% | {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

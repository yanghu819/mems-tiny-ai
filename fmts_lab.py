#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FM-TS (FlowTS: Hu et al.) Inspired Iterative Research Lab for MEMS Tiny AI Pareto Frontier.

Strict zero-leakage protocol:
  - Validation split: 4 held-out subjects from the 21 train subjects ([5, 14, 22, 29]) -> 17 train / 4 val
  - All ablations & design choices are judged on unseen-subject val_acc first.
  - Final Pareto models are retrained on all 21 train subjects with the val-selected recipe and evaluated on the 9 unseen test subjects.

Core FM-TS components implemented:
  1. Trend-Seasonal Decomposition (moving avg -> gravity posture trend + dynamic gait residual) -> 6 channels, 0 extra params!
  2. Rectified Flow Matching (Z_t = (1-t) Z_0 + t Z_1, target v = Z_1 - Z_0, Logit-Normal t sampling)
  3. Class-Conditional FM-TS Generator (Transformer + RoPE + Attention Registers + AdaLN-Zero + t-power ODE sampling)
     for synthesizing diverse unseen-subject MEMS trajectories (ZERO inference bytes overhead!).
  4. Auxiliary Flow-Matching Velocity Regularization (discarded at inference -> ZERO inference bytes overhead!).
  5. STE Quantization-Aware Training (QAT) for INT8 / INT4 / INT2 across d_model in {8, 12, 16, 24}.
"""
import copy
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "UCI HAR Dataset")
LOG_DIR = os.path.join(HERE, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
VAL_SUBJECTS = {5, 14, 22, 29}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_uci_har():
    def _load(split):
        base = os.path.join(DATA, split, "Inertial Signals")
        xs = [np.loadtxt(os.path.join(base, f"total_acc_{a}_{split}.txt"), dtype=np.float32) for a in "xyz"]
        X = np.stack(xs, axis=1)  # (N, 3, 128)
        y = np.loadtxt(os.path.join(DATA, split, f"y_{split}.txt"), dtype=np.int64) - 1
        s = np.loadtxt(os.path.join(DATA, split, f"subject_{split}.txt"), dtype=np.int64)
        return X, y, s

    return _load("train"), _load("test")


def trend_seasonal_decomp(x, kernel=25):
    """
    FM-TS Trend-Seasonal Decomposition on (B, 3, T).
    For MEMS accelerometers, this has direct physical meaning:
      - Trend (low-pass moving average) = quasi-static gravity / posture vector
      - Seasonal (high-pass residual)   = pure dynamic gait oscillation
    Zero learnable parameters!
    """
    pad = kernel // 2
    trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), kernel_size=kernel, stride=1)
    seasonal = x - trend
    return torch.cat([trend, seasonal], dim=1)  # (B, 6, T)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x):
    _, _, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    freqs = 1.0 / (1000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    ang = torch.outer(pos, freqs)
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def fake_quant_ste(w, bits):
    """Symmetric per-channel/per-tensor STE fake quantization for QAT."""
    if bits is None or bits >= 32:
        return w
    qmax = 2 ** (bits - 1) - 1
    scale = w.detach().abs().max().clamp(min=1e-8) / qmax
    wq = torch.round(w / scale).clamp(-qmax, qmax) * scale
    return w + (wq - w).detach()


class QLinear(nn.Linear):
    def __init__(self, in_f, out_f, bias=False):
        super().__init__(in_f, out_f, bias=bias)
        self.qbits = None

    def forward(self, x):
        return F.linear(x, fake_quant_ste(self.weight, self.qbits), self.bias)


class QConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qbits = None

    def forward(self, x):
        return F._conv_forward(x, fake_quant_ste(self.weight, self.qbits), self.bias) if hasattr(F, "_conv_forward") else F.conv1d(
            x, fake_quant_ste(self.weight, self.qbits), self.bias, self.stride, self.padding, self.dilation, self.groups
        )


def set_qbits(model, bits):
    for m in model.modules():
        if isinstance(m, (QLinear, QConv1d)):
            m.qbits = bits


def model_bytes(model, bits=32):
    w_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, (QLinear, QConv1d, nn.Linear, nn.Conv1d)))
    other = sum(p.numel() for p in model.parameters()) - w_params
    if bits >= 32:
        return (w_params + other) * 4
    # Quantized weights at `bits`, small 1D norms/biases/registers at FP16 (2 B)
    return int(math.ceil(w_params * bits / 8.0) + other * 2)


# ============================================================
# 1. FM-TS Class-Conditional Rectified Flow Generator (Offline)
# ============================================================
class FMTSGenerator(nn.Module):
    """
    Faithful lightweight FM-TS (FlowTS) Rectified Flow Generator for 3-axis MEMS windows (3, 128).
    Uses:
      - Patch tokenization (patch=8 -> 16 tokens)
      - RoPE + 2 Attention Registers (FlowTS)
      - Class + timestep AdaLN conditioning
      - Dual Trend + Seasonal output heads (reconstructs velocity = v_trend + v_seasonal)
    """

    def __init__(self, d_model=64, n_heads=4, n_layers=3, patch=8, n_classes=6, n_reg=2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.patch = patch
        self.n_reg = n_reg
        self.in_proj = nn.Linear(3 * patch, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.c_emb = nn.Embedding(n_classes, d_model)
        self.reg = nn.Parameter(torch.randn(1, n_reg, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "n2": RMSNorm(d_model),
                "w1": nn.Linear(d_model, d_model * 2, bias=False),
                "w2": nn.Linear(d_model * 2, d_model, bias=False),
                "ada": nn.Linear(d_model, 4 * d_model),
            })
            for _ in range(n_layers)
        ])
        self.nf = RMSNorm(d_model)
        self.out_trend = nn.Linear(d_model, 3 * patch)
        self.out_seas = nn.Linear(d_model, 3 * patch)

    def _t_emb(self, t):
        half = self.d_model // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
        ang = t[:, None] * freqs[None, :]
        return self.t_mlp(torch.cat([ang.sin(), ang.cos()], dim=-1))

    def forward(self, zt, t, y):
        # zt: (B, 3, 128), t: (B,), y: (B,)
        B, C, L = zt.shape
        T = L // self.patch
        tok = zt.view(B, C, T, self.patch).permute(0, 2, 1, 3).reshape(B, T, C * self.patch)
        h = self.in_proj(tok)
        h = torch.cat([h, self.reg.expand(B, -1, -1)], dim=1)  # (B, T+reg, D)
        cond = self._t_emb(t) + self.c_emb(y)  # (B, D)
        for blk in self.blocks:
            s1, sh1, s2, sh2 = blk["ada"](F.silu(cond)).chunk(4, dim=-1)
            u = blk["n1"](h) * (1 + s1[:, None, :]) + sh1[:, None, :]
            q, k, v = blk["qkv"](u).chunk(3, dim=-1)
            S = h.shape[1]
            q = apply_rope(q.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            k = apply_rope(k.view(B, S, self.n_heads, self.d_head).transpose(1, 2))
            v = v.view(B, S, self.n_heads, self.d_head).transpose(1, 2)
            att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(B, S, self.d_model)
            h = h + blk["wo"](out)
            u2 = blk["n2"](h) * (1 + s2[:, None, :]) + sh2[:, None, :]
            h = h + blk["w2"](F.silu(blk["w1"](u2)))
        h = self.nf(h[:, :T, :])
        v_pred = self.out_trend(h) + self.out_seas(h)
        return v_pred.view(B, T, C, self.patch).permute(0, 2, 1, 3).reshape(B, C, L)


def train_fmts_generator(Xtr_t, ytr_t, device, epochs=120, batch_size=256, lr=3e-3, log_fn=print):
    """Train class-conditional FM-TS generator with Rectified Flow + Logit-Normal t sampling."""
    t0 = time.time()
    gen = FMTSGenerator(d_model=64, n_heads=4, n_layers=3, patch=8, n_classes=6, n_reg=2).to(device)
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    N = len(Xtr_t)
    for ep in range(1, epochs + 1):
        gen.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            z1 = Xtr_t[idx]
            yb = ytr_t[idx]
            z0 = torch.randn_like(z1)
            # Logit-Normal timestep sampling (FlowTS / SD3)
            t = torch.sigmoid(torch.randn(len(idx), device=device) * 1.0)
            t_v = t[:, None, None]
            zt = (1.0 - t_v) * z0 + t_v * z1
            target_v = z1 - z0
            pred_v = gen(zt, t, yb)
            loss = F.mse_loss(pred_v, target_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if ep in (1, 40, 80, epochs):
            log_fn(f"  [FM-TS Gen] epoch {ep:03d}/{epochs} | rf_mse={tot/N:.4f}")
    log_fn(f"  [FM-TS Gen] trained in {time.time()-t0:.1f}s ({sum(p.numel() for p in gen.parameters())} params)")
    return gen


@torch.no_grad()
def sample_fmts(gen, n_per_class, device, steps=20, k_power=0.7):
    """
    Generate synthetic MEMS windows via FlowTS t-power ODE sampling:
      t_grid = (linspace(0, 1, steps+1)) ** k_power  (k < 1 puts denser steps near t->1 detail refinement)
    """
    gen.eval()
    ys = torch.arange(6, device=device).repeat_interleave(n_per_class)
    z = torch.randn(len(ys), 3, 128, device=device)
    grid = torch.linspace(0.0, 1.0, steps + 1, device=device) ** k_power
    for s in range(steps):
        t0, t1 = grid[s], grid[s + 1]
        dt = t1 - t0
        tb = torch.full((len(ys),), float(t0), device=device)
        v = gen(z, tb, ys)
        z = z + v * dt
    return z, ys


# ============================================================
# 2. Tiny On-Chip Sequence Architectures (Transformer & GDN)
# ============================================================
class FlowTSMicroTransformer(nn.Module):
    """
    FM-TS Inspired Tiny Transformer:
      - Trend-Seasonal Decomposition (3ch -> 6ch, 0 extra params)
      - Patch Conv1d stem (or depthwise-separable patch stem for ultra-low bytes)
      - 1D RoPE + optional Attention Register token (FlowTS)
      - Optional training-only Flow-Matching velocity auxiliary head (discarded at inference -> 0 extra bytes!)
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_layers=1, patch=8, use_decomp=True, n_reg=1, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_decomp = use_decomp
        self.n_reg = n_reg
        self.patch = patch
        in_ch = 6 if use_decomp else 3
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
        self.head = QLinear(d_model, n_classes, bias=True)

    def encode(self, x):
        inp = trend_seasonal_decomp(x) if self.use_decomp else x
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
        # Pool both temporal tokens and register token
        return h[:, :T, :], h.mean(dim=1)

    def forward(self, x):
        _, pooled = self.encode(x)
        return self.head(pooled)


class FlowTSMicroGDN(nn.Module):
    """
    FM-TS Inspired Tiny Gated DeltaNet (GDN):
      - Trend-Seasonal Decomposition (3ch -> 6ch, 0 extra params)
      - Causal depthwise short conv + Gated Delta Rule O(1) streaming state (only H * Dh^2 floats!)
      - Zero KV Cache, linear complexity O(T)
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=None, n_layers=1, patch=8, use_decomp=True, drop=0.1, n_classes=6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_decomp = use_decomp
        self.patch = patch
        in_ch = 6 if use_decomp else 3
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
        self.head = QLinear(d_model, n_classes, bias=True)

    def encode(self, x):
        inp = trend_seasonal_decomp(x) if self.use_decomp else x
        h = self.stem(inp).transpose(1, 2)  # (B, T, D)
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
        return h, h.mean(dim=1)

    def forward(self, x):
        _, pooled = self.encode(x)
        return self.head(pooled)


class FlowAuxHead(nn.Module):
    """Training-only Rectified Flow velocity reconstruction head (discarded at inference -> 0 bytes)."""

    def __init__(self, d_model, patch=8):
        super().__init__()
        self.t_proj = nn.Linear(1, d_model)
        self.out = nn.Linear(d_model, 3 * patch)
        self.patch = patch

    def forward(self, tok_h, t):
        # tok_h: (B, T, D), t: (B,)
        B, T, _ = tok_h.shape
        v = self.out(F.silu(tok_h + self.t_proj(t[:, None])[:, None, :]))
        return v.view(B, T, 3, self.patch).permute(0, 2, 1, 3).reshape(B, 3, T * self.patch)


def sensor_augment(x):
    """Light physics-consistent MEMS sensor augmentation: small 3D tilt rotation + scale + time shift + sensor noise."""
    B, C, L = x.shape
    # Random circular shift (phase invariance for periodic gait)
    if random.random() < 0.7:
        shifts = torch.randint(-12, 13, (B,), device=x.device)
        # fast batched approx via a few shifts per batch
        s = int(shifts[0].item())
        x = torch.roll(x, shifts=s, dims=-1)
    # Small amplitude jitter (calibration/gain tolerance ~±8%)
    scale = 1.0 + (torch.rand(B, 3, 1, device=x.device) - 0.5) * 0.16
    x = x * scale
    # Small 3D rotation around random axis (phone waist-holster mounting tilt ±8 deg)
    ang = (torch.rand(B, device=x.device) - 0.5) * (16.0 * math.pi / 180.0)
    ca, sa = ang.cos(), ang.sin()
    # rotate y-z or x-z plane slightly
    x0, x1, x2 = x[:, 0], x[:, 1], x[:, 2]
    nx0 = x0 * ca[:, None] - x1 * sa[:, None]
    nx1 = x0 * sa[:, None] + x1 * ca[:, None]
    x = torch.stack([nx0, nx1, x2], dim=1)
    # Tiny MEMS white noise
    x = x + torch.randn_like(x) * 0.03
    return x


@torch.no_grad()
def eval_acc(model, X_t, y_np, batch_size=512):
    model.eval()
    preds = []
    for i in range(0, len(X_t), batch_size):
        preds.append(model(X_t[i : i + batch_size]).argmax(dim=-1).cpu().numpy())
    p = np.concatenate(preds)
    return float(accuracy_score(y_np, p)), float(f1_score(y_np, p, average="macro")), p


def run_train(
    model,
    Xtr,
    ytr,
    Xev,
    yev_np,
    epochs=70,
    lr=5e-3,
    wd=2e-2,
    batch_size=128,
    label_smooth=0.05,
    use_aug=False,
    fm_aux_w=0.0,
    Xsyn=None,
    ysyn=None,
    syn_ratio=0.3,
    qat_bits=None,
    qat_start_frac=0.5,
):
    device = Xtr.device
    aux_head = FlowAuxHead(model.d_model, patch=model.patch).to(device) if fm_aux_w > 0 else None
    params = list(model.parameters()) + (list(aux_head.parameters()) if aux_head else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    N = len(Xtr)
    Nsyn = len(Xsyn) if Xsyn is not None else 0
    # EMA weights for smooth generalization on unseen subjects
    ema = copy.deepcopy(model)
    ema_decay = 0.96

    for ep in range(1, epochs + 1):
        if qat_bits is not None and ep == int(epochs * qat_start_frac) + 1:
            set_qbits(model, qat_bits)
            set_qbits(ema, qat_bits)
        model.train()
        if aux_head:
            aux_head.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            if use_aug:
                xb = sensor_augment(xb)
            if Xsyn is not None and syn_ratio > 0:
                k = max(1, int(len(idx) * syn_ratio))
                sidx = torch.randint(0, Nsyn, (k,), device=device)
                xb = torch.cat([xb, Xsyn[sidx]], dim=0)
                yb = torch.cat([yb, ysyn[sidx]], dim=0)

            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=label_smooth)

            if aux_head is not None:
                # Self-supervised Rectified Flow auxiliary task on clean real batch
                z1 = Xtr[idx]
                z0 = torch.randn_like(z1)
                t = torch.sigmoid(torch.randn(len(idx), device=device))
                zt = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * z1
                tok_h, _ = model.encode(zt)
                v_pred = aux_head(tok_h, t)
                loss = loss + fm_aux_w * F.mse_loss(v_pred, z1 - z0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
        sched.step()

    if qat_bits is not None:
        set_qbits(ema, qat_bits)
    acc, f1, preds = eval_acc(ema, Xev, yev_np)
    return ema, acc, f1, preds


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== FM-TS Ablation Round 1 (Zero-Leakage 17-train / 4-val Subjects) | Device: {device} ===", flush=True)
    (Xtr_all, ytr_all, str_all), (Xte_all, yte_all, _) = load_uci_har()

    val_mask = np.isin(str_all, list(VAL_SUBJECTS))
    tr_mask = ~val_mask
    Xtr, ytr = Xtr_all[tr_mask], ytr_all[tr_mask]
    Xva, yva = Xtr_all[val_mask], ytr_all[val_mask]
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_t = torch.from_numpy((Xtr - mu) / sd).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xva_t = torch.from_numpy((Xva - mu) / sd).to(device)
    print(f"Split: train={len(Xtr)} (17 subj), val={len(Xva)} (4 unseen subj)", flush=True)

    # Train FM-TS Generator strictly on 17 train subjects
    set_seed(42)
    gen = train_fmts_generator(Xtr_t, ytr_t, device, epochs=100, batch_size=256, lr=3e-3)
    Xsyn, ysyn = sample_fmts(gen, n_per_class=600, device=device, steps=20, k_power=0.7)
    print(f"Sampled FM-TS synthetic dataset: {tuple(Xsyn.shape)} | mean={Xsyn.mean():.3f} std={Xsyn.std():.3f}", flush=True)

    # Ablation ladder on Super-Tiny Transformer (d=16, 1L, 2H)
    configs = [
        ("A0: Baseline Transformer (no decomp, no FM-TS)", dict(use_decomp=False, n_reg=0, use_aug=False, fm_aux_w=0.0, syn=False)),
        ("A1: + FM-TS Trend-Seasonal Decomp + Register",   dict(use_decomp=True,  n_reg=1, use_aug=False, fm_aux_w=0.0, syn=False)),
        ("A2: + Sensor Aug + EMA",                         dict(use_decomp=True,  n_reg=1, use_aug=True,  fm_aux_w=0.0, syn=False)),
        ("A3: + FM-TS Flow-Matching Aux Reg (w=0.15)",     dict(use_decomp=True,  n_reg=1, use_aug=True,  fm_aux_w=0.15, syn=False)),
        ("A4: + FM-TS Rectified Flow Synthetic Aug",       dict(use_decomp=True,  n_reg=1, use_aug=True,  fm_aux_w=0.15, syn=True)),
        ("A5: FM-TS Synthetic Aug ONLY (no aux loss)",     dict(use_decomp=True,  n_reg=1, use_aug=True,  fm_aux_w=0.0,  syn=True)),
    ]
    print("\n--- Validation Ablation Ladder (d=16, 1L, 2H Transformer) ---", flush=True)
    for title, cfg in configs:
        set_seed(42)
        m = FlowTSMicroTransformer(d_model=16, n_heads=2, d_ff=32, n_layers=1, patch=8,
                                   use_decomp=cfg["use_decomp"], n_reg=cfg["n_reg"], drop=0.1).to(device)
        t0 = time.time()
        _, acc, f1, _ = run_train(
            m, Xtr_t, ytr_t, Xva_t, yva, epochs=60, lr=5e-3, wd=2e-2,
            use_aug=cfg["use_aug"], fm_aux_w=cfg["fm_aux_w"],
            Xsyn=Xsyn if cfg["syn"] else None, ysyn=ysyn if cfg["syn"] else None, syn_ratio=0.30,
        )
        print(f"  {title:48s} | params={sum(p.numel() for p in m.parameters()):4d} | val_acc={acc*100:.2f}% | val_f1={f1*100:.2f}% | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

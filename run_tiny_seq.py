#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Super-Tiny Temporal Sequence Models on Real UCI HAR MEMS Accelerometer Data:
  1. Super-Tiny Transformer (1L, d=16, 2 heads, 1D RoPE, Pre-RMSNorm)
  2. Super-Tiny GDN — Gated DeltaNet (1L, d=16, 2 heads, O(1) streaming state, Yang et al. ICLR 2025)

Also runs Post-Training Quantization (FP32 / INT8 / INT4 / INT2) on both tiny sequence models,
merges results into results.json, and writes a full reproducible training log to logs/tiny_seq.log.
"""
import copy
import json
import math
import os
import platform
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "UCI HAR Dataset")
LOG_DIR = os.path.join(HERE, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
ACT = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    base = os.path.join(DATA, split, "Inertial Signals")
    xs = [np.loadtxt(os.path.join(base, f"total_acc_{a}_{split}.txt"), dtype=np.float32) for a in "xyz"]
    X = np.stack(xs, axis=1)  # (N, 3, 128)
    y = np.loadtxt(os.path.join(DATA, split, f"y_{split}.txt"), dtype=np.int64) - 1
    return X, y


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x):
    """1D Rotary Position Embedding on (B, H, T, Dh)."""
    _, _, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    freqs = 1.0 / (1000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    ang = torch.outer(pos, freqs)  # (T, half)
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SuperTinyTransformer(nn.Module):
    """Super-tiny patch Transformer for 3-axis 50 Hz MEMS time series."""

    def __init__(self, d_model=16, n_heads=2, d_ff=32, patch=8, n_classes=6):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.patch_emb = nn.Conv1d(3, d_model, kernel_size=patch, stride=patch)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: (B, 3, 128) -> (B, T=16, d_model)
        h = self.patch_emb(x).transpose(1, 2)
        B, T, D = h.shape
        u = self.norm1(h)
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = apply_rope(k.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        h = h + self.wo(out)
        h = h + self.w2(F.silu(self.w1(self.norm2(h))))
        h = self.norm_f(h)
        return self.head(h.mean(dim=1))


class SuperTinyGDN(nn.Module):
    """
    Super-Tiny Gated DeltaNet (GDN, Yang et al., ICLR 2025) for always-on streaming MEMS sensing.
    Recurrent state update per patch t:
        S <- alpha_t * S
        v_hat = S @ k_t
        S <- S + beta_t * outer(v_t - v_hat, k_t)
        o_t = S @ q_t
    Constant O(1) streaming state per head: (d_head x d_head) -> only 128 floats (512 B) total!
    """

    def __init__(self, d_model=16, n_heads=2, d_ff=32, patch=8, n_classes=6):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.patch_emb = nn.Conv1d(3, d_model, kernel_size=patch, stride=patch)
        self.norm1 = RMSNorm(d_model)
        # Causal depthwise short conv (k=3) for local motion slope
        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, groups=d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.ab_proj = nn.Linear(d_model, 2 * n_heads)  # per-head decay alpha & delta lr beta
        nn.init.constant_(self.ab_proj.bias[:n_heads], 1.5)  # start with slow decay (~0.82)
        nn.init.constant_(self.ab_proj.bias[n_heads:], -0.5)
        self.ogate = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        h = self.patch_emb(x).transpose(1, 2)  # (B, T=16, D)
        B, T, D = h.shape
        u = self.norm1(h)
        # causal depthwise conv
        uc = F.silu(self.short_conv(u.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q, k, v = self.qkv(uc).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        v = v.view(B, T, self.n_heads, self.d_head)
        ab = torch.sigmoid(self.ab_proj(uc))
        alpha = ab[:, :, : self.n_heads]  # (B, T, H)
        beta = ab[:, :, self.n_heads :]   # (B, T, H)

        # Streaming recurrent state S: (B, H, Dh, Dh)
        S = torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            qt = q[:, t]  # (B, H, Dh)
            kt = k[:, t]
            vt = v[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            bt = beta[:, t].unsqueeze(-1)                 # (B, H, 1)
            S = S * at
            v_hat = torch.einsum("bhij,bhj->bhi", S, kt)
            delta = (vt - v_hat) * bt
            S = S + torch.einsum("bhi,bhj->bhij", delta, kt)
            ot = torch.einsum("bhij,bhj->bhi", S, qt)
            outs.append(ot)
        out = torch.stack(outs, dim=1).reshape(B, T, D)
        out = out * F.silu(self.ogate(u))
        h = h + self.wo(out)
        h = h + self.w2(F.silu(self.w1(self.norm2(h))))
        h = self.norm_f(h)
        return self.head(h.mean(dim=1))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate(model, X_t, y_np, batch_size=512):
    model.eval()
    preds = []
    for i in range(0, len(X_t), batch_size):
        logits = model(X_t[i : i + batch_size])
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    p = np.concatenate(preds)
    return float(accuracy_score(y_np, p)), float(f1_score(y_np, p, average="macro")), p


@torch.no_grad()
def quantize_eval(model, X_t, y_np, bits):
    """Symmetric per-tensor post-training weight quantization (Conv1d + Linear weights)."""
    qm = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    for m in qm.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            w = m.weight.data
            scale = w.abs().max().clamp(min=1e-8) / qmax
            m.weight.data = torch.round(w / scale).clamp(-qmax, qmax) * scale
    acc, f1, _ = evaluate(qm, X_t, y_np)
    # Count quantized bytes: Linear/Conv weights at `bits`, small 1D norms/biases at FP16 (2 B)
    w_params = sum(m.weight.numel() for m in qm.modules() if isinstance(m, (nn.Linear, nn.Conv1d)))
    other_params = count_params(qm) - w_params
    total_bytes = int(math.ceil(w_params * bits / 8.0) + other_params * 2)
    return dict(acc=acc, f1=f1, bytes=total_bytes)


def train_model(name, model, Xtr_t, ytr_t, Xte_t, yte_np, epochs=80, lr=6e-3, wd=1e-2, batch_size=128, log_fn=print):
    t0 = time.time()
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    N = len(Xtr_t)
    log_fn(f"\n=== Training {name} | params={n_params} | fp32={n_params*4} B ({n_params*4/1024:.2f} KB) ===")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=Xtr_t.device)
        tot_loss, tot_ok = 0.0, 0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += (logits.argmax(dim=-1) == yb).sum().item()
        sched.step()
        if ep in (1, 10, 20, 40, 60, epochs):
            te_acc, te_f1, _ = evaluate(model, Xte_t, yte_np)
            log_fn(f"  epoch {ep:02d}/{epochs} | train_loss={tot_loss/N:.4f} | train_acc={tot_ok/N*100:.2f}% | test_acc={te_acc*100:.2f}% | test_f1={te_f1*100:.2f}%")
    te_acc, te_f1, preds = evaluate(model, Xte_t, yte_np)
    cm = confusion_matrix(yte_np, preds)
    qres = {"fp32": dict(acc=te_acc, f1=te_f1, bytes=n_params * 4)}
    for bits in (8, 4, 2):
        qres[f"int{bits}"] = quantize_eval(model, Xte_t, yte_np, bits)
    dt = round(time.time() - t0, 2)
    log_fn(f"  DONE {name} in {dt}s | FP32={te_acc*100:.2f}% ({n_params*4/1024:.2f} KB) | INT8={qres['int8']['acc']*100:.2f}% ({qres['int8']['bytes']/1024:.2f} KB) | INT4={qres['int4']['acc']*100:.2f}% ({qres['int4']['bytes']/1024:.2f} KB) | INT2={qres['int2']['acc']*100:.2f}%")
    rec = [round(cm[i, i] / cm[i].sum() * 100, 1) for i in range(6)]
    log_fn("  per-class recall (%): " + ", ".join(f"{ACT[i]}={rec[i]:.1f}%" for i in range(6)))
    return dict(
        name=name,
        params=n_params,
        bytes=n_params * 4,
        acc=te_acc,
        f1=te_f1,
        train_time_s=dt,
        quant=qres,
        confusion=cm.tolist(),
        per_class_recall=rec,
    )


def main():
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    set_seed(42)
    device = torch.device("cpu")  # For ~2.5K-param models on T=16, CPU is faster & 100% deterministic
    log(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    log(f"Platform: {platform.platform()} | Python {platform.python_version()} | PyTorch {torch.__version__} | Device: {device}")

    Xtr, ytr = load_split("train")
    Xte, yte = load_split("test")
    # Standardize strictly using train channel mean/std (zero test leakage)
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd
    log(f"Dataset: UCI HAR accelerometer-only (total_acc x,y,z) | train={Xtr.shape} | test={Xte.shape}")

    Xtr_t = torch.from_numpy(Xtr_n).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xte_t = torch.from_numpy(Xte_n).to(device)

    set_seed(42)
    tf_model = SuperTinyTransformer(d_model=16, n_heads=2, d_ff=32, patch=8, n_classes=6).to(device)
    res_tf = train_model("Super-Tiny Transformer (1L, d=16, 2H, RoPE)", tf_model, Xtr_t, ytr_t, Xte_t, yte, epochs=80, lr=6e-3, log_fn=log)

    set_seed(42)
    gdn_model = SuperTinyGDN(d_model=16, n_heads=2, d_ff=32, patch=8, n_classes=6).to(device)
    res_gdn = train_model("Super-Tiny GDN (Gated DeltaNet, 1L, d=16, 2H)", gdn_model, Xtr_t, ytr_t, Xte_t, yte, epochs=80, lr=6e-3, log_fn=log)

    # Save weights & merge into results.json
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    torch.save(tf_model.state_dict(), os.path.join(HERE, "checkpoints", "super_tiny_transformer.pt"))
    torch.save(gdn_model.state_dict(), os.path.join(HERE, "checkpoints", "super_tiny_gdn.pt"))

    res_path = os.path.join(HERE, "results.json")
    R = json.load(open(res_path))
    R["tiny_seq"] = {
        "seed": 42,
        "epochs": 80,
        "patch_size": 8,
        "n_tokens": 16,
        "transformer": res_tf,
        "gdn": res_gdn,
        "gdn_streaming_state_bytes": 2 * 8 * 8 * 4,  # 2 heads x (8x8) FP32 state = 512 B
    }
    json.dump(R, open(res_path, "w"), indent=2)
    log(f"\nMerged tiny_seq results into {res_path}")

    log_path = os.path.join(LOG_DIR, "tiny_seq.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("LOG SAVED:", log_path)


if __name__ == "__main__":
    main()

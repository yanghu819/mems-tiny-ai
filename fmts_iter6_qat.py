#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 6 Validation Check (17-train / 4-unseen-val, ZERO test leakage):
  1. Push extreme ultra-low-byte corner: Pico d=4 FlowTS Transformer (~160 B INT4!) & Pico d=4 GDN (~190 B INT4!)
  2. Clean ablation of Seasonal FM-TS directly on Nano d=8 Transformer & Nano d=8 GDN
  3. Verify STE Quantization-Aware Training (QAT) at INT8, INT4, and INT2!
"""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

from fmts_lab import VAL_SUBJECTS, load_uci_har, model_bytes, set_qbits, set_seed
from fmts_iter4 import sample_trend_preserving_fmts, train_seasonal_fmts
from fmts_iter5 import FlowTSDualGDN, FlowTSDualTransformer, slot_eval_dual


def train_qat(model, Xtr_t, ytr_t, epochs=70, lr=5e-3, wd=2e-2, Xsyn=None, ysyn=None, syn_ratio=0.25, qat_bits=None):
    device = Xtr_t.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    ema = copy.deepcopy(model)
    N = len(Xtr_t)
    Nsyn = len(Xsyn) if Xsyn is not None else 0
    qat_start = int(epochs * 0.45)

    for ep in range(1, epochs + 1):
        if qat_bits is not None and ep == qat_start + 1:
            set_qbits(model, qat_bits)
            set_qbits(ema, qat_bits)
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
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.96).add_(pm, alpha=0.04)
        sched.step()
    if qat_bits is not None:
        set_qbits(ema, qat_bits)
    return ema


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Round 6: Pico d=4 (<200B) + d=8 FM-TS Ablation + STE QAT | {device} ===", flush=True)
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
        ("F1: Nano TF d=8 (NO FM-TS aug, FP32)",        lambda: FlowTSDualTransformer(8, 2, 16), False, None),
        ("F2: Nano TF d=8 (+ Seasonal FM-TS, FP32)",    lambda: FlowTSDualTransformer(8, 2, 16), True,  None),
        ("F3: Nano TF d=8 (+ FM-TS, QAT INT8)",         lambda: FlowTSDualTransformer(8, 2, 16), True,  8),
        ("F4: Nano TF d=8 (+ FM-TS, QAT INT4)",         lambda: FlowTSDualTransformer(8, 2, 16), True,  4),
        ("F5: Nano TF d=8 (+ FM-TS, QAT INT2)",         lambda: FlowTSDualTransformer(8, 2, 16), True,  2),
        ("F6: Nano GDN d=8 (NO FM-TS aug, FP32)",       lambda: FlowTSDualGDN(8, 2, 16),        False, None),
        ("F7: Nano GDN d=8 (+ Seasonal FM-TS, FP32)",   lambda: FlowTSDualGDN(8, 2, 16),        True,  None),
        ("F8: Nano GDN d=8 (+ FM-TS, QAT INT4)",        lambda: FlowTSDualGDN(8, 2, 16),        True,  4),
        ("F9: Pico TF d=4 (+ FM-TS, QAT INT4)",         lambda: FlowTSDualTransformer(4, 1, 8),  True,  4),
        ("F10: Pico TF d=4 (+ FM-TS, QAT INT2)",        lambda: FlowTSDualTransformer(4, 1, 8),  True,  2),
        ("F11: Pico GDN d=4 (+ FM-TS, QAT INT4)",       lambda: FlowTSDualGDN(4, 1, 8),         True,  4),
    ]
    print("\n--- Round 6 Validation Results (4 Unseen Subjects) ---", flush=True)
    for title, mk, use_syn, qb in exps:
        set_seed(42)
        m = mk().to(device)
        t0 = time.time()
        ema = train_qat(m, Xtr_t, ytr_t, epochs=70, lr=5e-3, wd=2e-2,
                        Xsyn=Xsyn if use_syn else None, ysyn=ysyn if use_syn else None, syn_ratio=0.25, qat_bits=qb)
        b, al, pp, st = slot_eval_dual(ema, Xtr_t, Xva_t, yva, sva)
        p = sum(x.numel() for x in m.parameters())
        mem = model_bytes(m, qb or 32)
        print(
            f"  {title:44s} | p={p:4d} mem={mem:4d}B | "
            f"base={b*100:.2f}% | Align={al*100:.2f}% | SLOT++={pp*100:.2f}% | Stream={st*100:.2f}% | {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

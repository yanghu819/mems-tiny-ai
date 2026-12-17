#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Zero-Leakage Pareto Frontier Benchmark (21 Train Subjects -> 9 Unseen Test Subjects).

All architectural, FM-TS, QAT, and SLOT hyperparameters were strictly selected on the
internal 17-train / 4-val subject split across Rounds 1-6 (fmts_lab.py -> fmts_iter6_qat.py).
Here we train cleanly once on all 21 training subjects (seed=42, fixed 70 epochs) and
evaluate once on the 9 unseen test subjects with:
  - Base (zero test-time adaptation)
  - SLOT-Stream (strictly causal online streaming per-user adaptation, zero labels, zero future peeking)
  - SLOT-Align & SLOT++ (Yang Hu et al., 2025, arXiv:2505.12392: per-user cached hidden vector delta, zero labels)

Saves:
  - logs/fmts_pareto_final.log
  - checkpoints/fmts_*.pt
  - merges full `fmts_pareto` block into results.json
"""
import copy
import json
import os
import platform
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from fmts_lab import QConv1d, QLinear, load_uci_har, model_bytes, set_qbits, set_seed
from fmts_iter4 import sample_trend_preserving_fmts, train_seasonal_fmts
from fmts_iter5 import FlowTSDualGDN, FlowTSDualTransformer, get_h, slot_eval_dual
from fmts_iter6_qat import train_qat

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")
CKPT_DIR = os.path.join(HERE, "checkpoints")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
ACT = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]


@torch.no_grad()
def ptq_eval(model, Xte_t, yte_np, bits):
    qm = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    for m in qm.modules():
        if isinstance(m, (QLinear, QConv1d, nn.Linear, nn.Conv1d)):
            w = m.weight.data
            s = w.abs().max().clamp(min=1e-8) / qmax
            m.weight.data = torch.round(w / s).clamp(-qmax, qmax) * s
            if hasattr(m, "qbits"):
                m.qbits = None
    qm.eval()
    preds = []
    for i in range(0, len(Xte_t), 512):
        preds.append(qm(Xte_t[i : i + 512]).argmax(dim=-1).cpu().numpy())
    p = np.concatenate(preds)
    return float(accuracy_score(yte_np, p))


def detailed_eval(model, Xtr_t, Xte_t, yte_np, ste_np):
    """Return Base, SLOT-Align, SLOT++, SLOT-Stream accuracies + per-class recall & confusion matrices."""
    H_tr = get_h(model, Xtr_t)
    mu_tr = H_tr.mean(dim=0, keepdim=True)
    H_te = get_h(model, Xte_t)
    with torch.no_grad():
        p_base = model.head(H_te).argmax(dim=-1).cpu().numpy()

    p_al = np.zeros_like(p_base)
    p_pp = np.zeros_like(p_base)
    p_st = np.zeros_like(p_base)
    for sid in sorted(set(ste_np.tolist())):
        mask = ste_np == sid
        Hu = H_te[torch.from_numpy(mask).to(H_te.device)].detach()
        d0 = (mu_tr - Hu.mean(dim=0, keepdim=True)).detach()
        with torch.no_grad():
            p_al[mask] = model.head(Hu + d0).argmax(dim=-1).cpu().numpy()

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

        idxs = np.where(mask)[0]
        for k in range(len(idxs)):
            if k < 8:
                dk = torch.zeros_like(d0)
            else:
                w = min(1.0, k / 48.0)
                dk = w * (mu_tr - Hu[: k + 1].mean(dim=0, keepdim=True))
            with torch.no_grad():
                p_st[idxs[k]] = int(model.head(Hu[k : k + 1] + dk).argmax(dim=-1).item())

    cm_base = confusion_matrix(yte_np, p_base)
    cm_al = confusion_matrix(yte_np, p_al)
    rec_base = [round(cm_base[i, i] / cm_base[i].sum() * 100, 1) for i in range(6)]
    rec_al = [round(cm_al[i, i] / cm_al[i].sum() * 100, 1) for i in range(6)]
    return dict(
        base_acc=float(accuracy_score(yte_np, p_base)),
        base_f1=float(f1_score(yte_np, p_base, average="macro")),
        slot_align_acc=float(accuracy_score(yte_np, p_al)),
        slot_align_f1=float(f1_score(yte_np, p_al, average="macro")),
        slot_pp_acc=float(accuracy_score(yte_np, p_pp)),
        slot_pp_f1=float(f1_score(yte_np, p_pp, average="macro")),
        slot_stream_acc=float(accuracy_score(yte_np, p_st)),
        slot_stream_f1=float(f1_score(yte_np, p_st, average="macro")),
        per_class_recall_base=rec_base,
        per_class_recall_slot=rec_al,
        cm_base=cm_base.tolist(),
        cm_slot=cm_al.tolist(),
    )


def main():
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    log(f"Platform: {platform.platform()} | Python {platform.python_version()} | PyTorch {torch.__version__} | Device: {device}")

    (Xtr, ytr, str_), (Xte, yte, ste) = load_uci_har()
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr_t = torch.from_numpy((Xtr - mu) / sd).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xte_t = torch.from_numpy((Xte - mu) / sd).to(device)
    log(f"UCI HAR Final Split: train={len(Xtr)} (21 subjects), test={len(Xte)} (9 unseen subjects)")

    # 1) Train Seasonal FM-TS Rectified Flow Generator strictly on the 21 training subjects
    t0 = time.time()
    set_seed(42)
    gen_s, s_std = train_seasonal_fmts(Xtr_t, ytr_t, device, epochs=110)
    Xsyn, ysyn = sample_trend_preserving_fmts(gen_s, s_std, Xtr_t, ytr_t, n_samples=5000, t_min=0.65, t_max=0.90, steps=12, k_power=0.7)
    log(f"Seasonal FM-TS Generator trained & sampled {tuple(Xsyn.shape)} in {time.time()-t0:.1f}s | mean={Xsyn.mean():.3f} std={Xsyn.std():.3f}")

    # 2) Train full Pareto family (all recipes frozen from Rounds 1-6 validation!)
    specs = [
        # (key, label, maker, use_fmts, qat_bits, state_bytes, save_ckpt)
        ("pico_tf_int2",   "Pico FlowTS-TF d=4 (QAT INT2)",     lambda: FlowTSDualTransformer(4, 1, 8),   True,  2,    0,   False),
        ("pico_tf_int4",   "Pico FlowTS-TF d=4 (QAT INT4)",     lambda: FlowTSDualTransformer(4, 1, 8),   True,  4,    0,   True),
        ("pico_gdn_int4",  "Pico FlowTS-GDN d=4 (QAT INT4)",    lambda: FlowTSDualGDN(4, 1, 8),           True,  4,   64,   True),
        ("nano_tf_int2",   "Nano FlowTS-TF d=8 (QAT INT2)",     lambda: FlowTSDualTransformer(8, 2, 16),  True,  2,    0,   True),
        ("nano_tf_int4",   "Nano FlowTS-TF d=8 (QAT INT4)",     lambda: FlowTSDualTransformer(8, 2, 16),  True,  4,    0,   True),
        ("nano_gdn_int4",  "Nano FlowTS-GDN d=8 (QAT INT4)",    lambda: FlowTSDualGDN(8, 2, 16),          True,  4,  128,   True),
        ("nano_tf_int8",   "Nano FlowTS-TF d=8 (QAT INT8)",     lambda: FlowTSDualTransformer(8, 2, 16),  True,  8,    0,   True),
        ("nano_gdn_int8",  "Nano FlowTS-GDN d=8 (QAT INT8)",    lambda: FlowTSDualGDN(8, 2, 16),          True,  8,  128,   True),
        ("nano_tf_nofmts", "Nano Dual-TF d=8 (No FM-TS, FP32)", lambda: FlowTSDualTransformer(8, 2, 16),  False, None, 0,   False),
        ("nano_tf_fp32",   "Nano FlowTS-TF d=8 (+FM-TS, FP32)", lambda: FlowTSDualTransformer(8, 2, 16),  True,  None, 0,   False),
        ("tiny_tf_int8",   "Tiny FlowTS-TF d=16 (QAT INT8)",    lambda: FlowTSDualTransformer(16, 2, 32), True,  8,    0,   True),
        ("tiny_gdn_int8",  "Tiny FlowTS-GDN d=16 (QAT INT8)",   lambda: FlowTSDualGDN(16, 2, 32),         True,  8,  512,   True),
    ]

    out_models = {}
    ptq_vs_qat = {}
    log("\n--- Final Unbiased Test Results (9 Unseen Test Subjects, 2,947 Windows) ---")
    for key, label, mk, use_fmts, qb, state_b, save_ckpt in specs:
        set_seed(42)
        m = mk().to(device)
        ts = time.time()
        ema = train_qat(
            m, Xtr_t, ytr_t, epochs=70, lr=5e-3, wd=2e-2,
            Xsyn=Xsyn if use_fmts else None, ysyn=ysyn if use_fmts else None,
            syn_ratio=0.25, qat_bits=qb,
        )
        ev = detailed_eval(ema, Xtr_t, Xte_t, yte, ste)
        n_params = sum(p.numel() for p in m.parameters())
        mem_b = model_bytes(m, qb or 32)
        slot_b = ema.feat_dim * 4  # FP32 user delta vector size
        dt = round(time.time() - ts, 1)

        if key == "nano_tf_fp32":
            # Also record PTQ INT8 / INT4 / INT2 directly on the exact same FP32 model for clean PTQ vs QAT comparison!
            ptq_vs_qat["fp32"] = dict(ptq=ev["base_acc"], qat=ev["base_acc"], bytes=mem_b)
            for b in (8, 4, 2):
                ptq_vs_qat[f"int{b}"] = dict(ptq=ptq_eval(ema, Xte_t, yte, b), bytes=model_bytes(m, b))

        if save_ckpt:
            torch.save(ema.state_dict(), os.path.join(CKPT_DIR, f"fmts_{key}.pt"))

        rec = dict(
            key=key,
            label=label,
            params=n_params,
            bits=qb or 32,
            bytes=mem_b,
            state_bytes=state_b,
            slot_delta_bytes=slot_b,
            use_fmts=use_fmts,
            train_time_s=dt,
            **ev,
        )
        out_models[key] = rec
        log(
            f"  {label:36s} | p={n_params:4d} mem={mem_b:5d}B | "
            f"Base={ev['base_acc']*100:.2f}% | Stream={ev['slot_stream_acc']*100:.2f}% | "
            f"SLOT={ev['slot_align_acc']*100:.2f}% | SLOT++={ev['slot_pp_acc']*100:.2f}% | {dt}s"
        )
        if key in ("pico_tf_int4", "nano_tf_int4", "nano_gdn_int4", "tiny_tf_int8"):
            log("    recall Base (%): " + ", ".join(f"{ACT[i]}={ev['per_class_recall_base'][i]:.1f}" for i in range(6)))
            log("    recall SLOT (%): " + ", ".join(f"{ACT[i]}={ev['per_class_recall_slot'][i]:.1f}" for i in range(6)))

    # Complete PTQ vs QAT table for Nano FlowTS-TF d=8
    for b, k in [(8, "nano_tf_int8"), (4, "nano_tf_int4"), (2, "nano_tf_int2")]:
        ptq_vs_qat[f"int{b}"]["qat"] = out_models[k]["base_acc"]
        ptq_vs_qat[f"int{b}"]["qat_slot"] = out_models[k]["slot_align_acc"]
    ptq_vs_qat["fp32"]["qat_slot"] = out_models["nano_tf_fp32"]["slot_align_acc"]

    log("\n--- PTQ vs QAT Comparison on Nano FlowTS-TF d=8 (830 params) ---")
    for k in ("fp32", "int8", "int4", "int2"):
        r = ptq_vs_qat[k]
        log(f"  {k.upper():4s} ({r['bytes']:4d}B) | PTQ={r['ptq']*100:.2f}% | QAT Base={r['qat']*100:.2f}% | QAT+SLOT={r['qat_slot']*100:.2f}%")

    # Merge into results.json
    res_path = os.path.join(HERE, "results.json")
    R = json.load(open(res_path))
    R["fmts_pareto"] = {
        "protocol": "Zero-leakage: all ablations selected on 17-train/4-val split (Rounds 1-6), then retrained once on 21 train subjects and tested on 9 unseen test subjects.",
        "seed": 42,
        "epochs": 70,
        "models": out_models,
        "ptq_vs_qat_nano_tf": ptq_vs_qat,
    }
    json.dump(R, open(res_path, "w"), indent=2)
    log_path = os.path.join(LOG_DIR, "fmts_pareto_final.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"\nSaved final Pareto results to {res_path} and log to {log_path}")


if __name__ == "__main__":
    main()

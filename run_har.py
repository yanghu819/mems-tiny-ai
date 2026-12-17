#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real experiments on UCI HAR (smartphone MEMS accelerometer): tiny in-sensor models vs larger models."""
import json, os, time, zipfile, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
ACT = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
SEED = 0


def load():
    root = None
    for dp, dn, fn in os.walk(DATA):
        if "Inertial Signals" in dn and dp.endswith("train"):
            root = os.path.dirname(dp); break
    if root is None:
        outer = zipfile.ZipFile(os.path.join(DATA, "har.zip"))
        inner_name = [n for n in outer.namelist() if n.endswith(".zip")][0]
        zipfile.ZipFile(io.BytesIO(outer.read(inner_name))).extractall(DATA)
        return load()
    out = {}
    for split in ("train", "test"):
        sig = [np.loadtxt(os.path.join(root, split, "Inertial Signals", f"total_acc_{a}_{split}.txt")) for a in "xyz"]
        X = np.stack(sig, axis=1).astype(np.float32)  # (N, 3, 128), unit g
        y = np.loadtxt(os.path.join(root, split, f"y_{split}.txt")).astype(int) - 1
        s = np.loadtxt(os.path.join(root, split, f"subject_{split}.txt")).astype(int)
        out[split] = (X, y, s)
    return out


def feats(X):
    mag = np.sqrt((X ** 2).sum(1, keepdims=True))
    S = np.concatenate([X, mag], 1)  # (N,4,128)
    f = [S.mean(2), S.std(2), S.min(2), S.max(2), S.max(2) - S.min(2), (S ** 2).mean(2)]
    return np.concatenate(f, 1)  # 24 features


def mlp_params(m):
    return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))


def mlp_macs(m):
    return int(sum(w.size for w in m.coefs_))


def eval_m(name, m, Xte, yte, params, macs, bytes_, kind):
    p = m.predict(Xte)
    return dict(model=name, kind=kind, acc=float(accuracy_score(yte, p)), f1=float(f1_score(yte, p, average="macro")),
                params=int(params), macs=int(macs), bytes=int(bytes_))


t0 = time.time()
D = load()
Xtr, ytr, str_ = D["train"]; Xte, yte, ste = D["test"]
Ftr, Fte = feats(Xtr), feats(Xte)
sc = StandardScaler().fit(Ftr); Ftr_s, Fte_s = sc.transform(Ftr), sc.transform(Fte)
Rtr, Rte = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
rs = StandardScaler().fit(Rtr); Rtr_s, Rte_s = rs.transform(Rtr), rs.transform(Rte)
res = []

# decision trees of increasing depth (in-sensor friendly: comparisons only)
dt_curve = []
for d in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
    m = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(Ftr, ytr)
    nodes = m.tree_.node_count
    r = eval_m(f"DecisionTree d={d}", m, Fte, yte, nodes * 3, d, nodes * 8, "tree")
    r["depth"] = d; r["nodes"] = int(nodes); dt_curve.append(r)
dt6 = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(Ftr, ytr)
res.append([r for r in dt_curve if r["depth"] == 4][0])

lr = LogisticRegression(max_iter=3000).fit(Ftr_s, ytr)
res.append(eval_m("Logistic regression (24 feat.)", lr, Fte_s, yte, lr.coef_.size + lr.intercept_.size, lr.coef_.size, (lr.coef_.size + 6) * 4, "linear"))

mf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=800, random_state=SEED, early_stopping=True).fit(Ftr_s, ytr)
res.append(eval_m("Small MLP (24 feat., 32 hidden)", mf, Fte_s, yte, mlp_params(mf), mlp_macs(mf), mlp_params(mf) * 4, "mlp"))

mr = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=SEED, early_stopping=True).fit(Rtr_s, ytr)
res.append(eval_m("MLP on raw signal (384→128→64)", mr, Rte_s, yte, mlp_params(mr), mlp_macs(mr), mlp_params(mr) * 4, "mlp"))

rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Ftr, ytr)
rf_nodes = sum(e.tree_.node_count for e in rf.estimators_)
res.append(eval_m("Random forest (200 trees)", rf, Fte, yte, rf_nodes * 3, 200 * 20, rf_nodes * 8, "tree"))

# int8 post-training quantization of the raw-signal MLP (CS336-style)
def quant_eval(m, X, y, bits=8):
    W = [w.copy() for w in m.coefs_]; B = [b.copy() for b in m.intercepts_]
    Wq = []
    for w in W:
        s = np.abs(w).max() / (2 ** (bits - 1) - 1)
        Wq.append(np.round(w / s).clip(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s)
    h = X
    for i, (w, b) in enumerate(zip(Wq, B)):
        h = h @ w + b
        if i < len(Wq) - 1:
            h = np.maximum(h, 0)
    p = h.argmax(1)
    return float(accuracy_score(y, p)), float(f1_score(y, p, average="macro"))

q = {}
for bits in (8, 4, 2):
    a, f = quant_eval(mr, Rte_s, yte, bits)
    q[f"int{bits}"] = dict(acc=a, f1=f, bytes=int(mlp_params(mr) * bits / 8))
q["fp32"] = dict(acc=res[3]["acc"], f1=res[3]["f1"], bytes=res[3]["bytes"])

cm = confusion_matrix(yte, dt6.predict(Fte))
imp = sorted(zip(dt6.feature_importances_,
                 [f"{s}_{a}" for s in ["mean", "std", "min", "max", "p2p", "energy"] for a in ["x", "y", "z", "mag"]]),
             reverse=True)[:6]
out = dict(n_train=int(len(ytr)), n_test=int(len(yte)), train_subjects=int(len(set(str_))), test_subjects=int(len(set(ste))),
           window="128 samples @ 50 Hz (2.56 s), accelerometer only (total_acc x,y,z)",
           models=res, dt_curve=dt_curve, quant=q, confusion_dt6=cm.tolist(),
           top_features_dt6=[(n, float(v)) for v, n in imp], runtime_s=round(time.time() - t0, 1))
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=2)
for r in res:
    print(f"{r['model']:36s} acc={r['acc']:.4f} f1={r['f1']:.4f} params={r['params']} bytes={r['bytes']}")
print("DT curve:", [(r['depth'], round(r['acc'], 4), r['nodes']) for r in dt_curve])
print("quant:", {k: (round(v['acc'], 4), v['bytes']) for k, v in q.items()})
print("top feats:", out["top_features_dt6"]); print("runtime", out["runtime_s"])

# ---------------- figures (Chinese) ----------------
plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 12.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
NAVY, BLUE, TEAL, CORAL, GOLD, GREY, PURPLE = "#0F294A", "#2563EB", "#0D9488", "#DC2626", "#D97706", "#64748B", "#7C3AED"
ACT_ZH = ["走路", "上楼", "下楼", "坐着", "站着", "躺着"]
LBL_ZH = {
    "DecisionTree": "4 层决策树",
    "Logistic regression": "逻辑回归",
    "Small MLP": "轻量 MLP",
    "MLP on raw signal": "原始信号 MLP",
    "Random forest": "随机森林",
}

# F1: real signals per activity
fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
for k, ax in enumerate(axs.flat):
    i = np.where(ytr == k)[0][5]
    t = np.arange(128) / 50
    ax.plot(t, Xtr[i, 0], color=BLUE, lw=1.3, label="x")
    ax.plot(t, Xtr[i, 1], color=TEAL, lw=1.3, label="y")
    ax.plot(t, Xtr[i, 2], color=CORAL, lw=1.3, label="z")
    ax.set_title(ACT_ZH[k], color=NAVY, fontsize=13.5, weight="bold")
    ax.grid(alpha=0.2)
    if k >= 3: ax.set_xlabel("时间 (秒)")
    if k % 3 == 0: ax.set_ylabel("加速度 (g)")
axs[0, 0].legend(frameon=False, fontsize=10, loc="lower left")
fig.suptitle("UCI HAR 真实手机 MEMS 加速度计信号（每段 2.56 秒）", color=NAVY, fontsize=14, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_signals.png"), dpi=200); plt.close(fig)

# F2: accuracy vs memory
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for r in res:
    c = TEAL if r["kind"] == "tree" and "forest" not in r["model"] else (CORAL if "forest" in r["model"] else (BLUE if r["kind"] == "mlp" else GOLD))
    ax.scatter(r["bytes"] / 1024, r["acc"] * 100, s=140, color=c, zorder=3)
    key = r["model"].split(" (")[0].split(" d=")[0]
    ax.annotate(LBL_ZH.get(key, key), (r["bytes"] / 1024, r["acc"] * 100), textcoords="offset points", xytext=(8, -4), fontsize=11.5, color=NAVY)
ax.set_xscale("log"); ax.set_xlim(0.008, 16000)
ax.set_xticks([10/1024, 100/1024, 1, 10, 100, 1024, 10240])
ax.set_xticklabels(["10 B", "100 B", "1 KB", "10 KB", "100 KB", "1 MB", "10 MB"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("模型内存占用（对数刻度）"); ax.set_ylabel("测试准确率 (%)")
ax.set_title("测试准确率 vs. 模型体积（9 位陌生测试者）", color=NAVY, weight="bold"); ax.grid(alpha=0.25)
ax.axvspan(0.01, 4, color="#ECFDF5", zorder=0); ax.text(0.025, ax.get_ylim()[0] + 0.9, "可直接塞进\n传感器芯片", color=TEAL, fontsize=11.5, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f2_acc_vs_size.png"), dpi=200); plt.close(fig)

# F3: tree depth curve
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot([r["depth"] for r in dt_curve], [r["acc"] * 100 for r in dt_curve], "-o", color=TEAL, lw=3)
for r in dt_curve:
    if r["depth"] in (2, 3, 4, 10):
        ax.annotate(f"{r['nodes']} 节点", (r["depth"], r["acc"] * 100), textcoords="offset points", xytext=(4, -17), fontsize=10.5, color=GREY)
ax.set_xlabel("决策树深度"); ax.set_ylabel("测试准确率 (%)"); ax.grid(alpha=0.25)
ax.set_title("树越深准确率越高，但很快到达收益拐点", color=NAVY, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f3_tree_depth.png"), dpi=200); plt.close(fig)

# F4: confusion matrix
fig, ax = plt.subplots(figsize=(6.2, 5.2))
cmn = cm / cm.sum(1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(ACT_ZH, rotation=28, ha="right", fontsize=11.5); ax.set_yticklabels(ACT_ZH, fontsize=11.5)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else NAVY, fontsize=11.5)
ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别"); ax.set_title("4 层决策树混淆矩阵 (%)", color=NAVY, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f4_confusion.png"), dpi=200); plt.close(fig)

# F5: quantization
fig, ax = plt.subplots(figsize=(7, 4.4))
ks = ["fp32", "int8", "int4", "int2"]
klbl = ["FP32", "INT8", "INT4", "INT2"]
accs = [q[k]["acc"] * 100 for k in ks]; kbs = [q[k]["bytes"] / 1024 for k in ks]
bars = ax.bar(klbl, accs, color=[GREY, TEAL, GOLD, CORAL])
for b, a, s in zip(bars, accs, kbs):
    ax.text(b.get_x() + b.get_width() / 2, a + 1.0, f"{a:.1f}%\n{s:.0f} KB", ha="center", fontsize=11.5)
ax.set_ylim(0, 108); ax.set_ylabel("测试准确率 (%)")
ax.set_title("原始信号 MLP 训练后量化（PTQ）对比", color=NAVY, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f5_quant.png"), dpi=200); plt.close(fig)
print("FIGS ZH OK")

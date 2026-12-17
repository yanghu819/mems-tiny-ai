#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate all upgraded Chinese figures showcasing the FM-TS + SLOT + QAT Pareto Frontier."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(HERE, "results.json")))

plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 12.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
NAVY, BLUE, TEAL, CORAL, GOLD, GREY, PURPLE = "#0F294A", "#2563EB", "#0D9488", "#DC2626", "#D97706", "#64748B", "#7C3AED"
ACT_ZH = ["走路", "上楼", "下楼", "坐着", "站着", "躺着"]

tf_v1 = R["tiny_seq"]["transformer"]
gdn_v1 = R["tiny_seq"]["gdn"]
FP = R["fmts_pareto"]["models"]

# ----------------------------------------------------------------------
# 1) F2: OLD vs NEW Pareto Frontier (Accuracy vs Model Size, 9 Unseen Test Users)
# ----------------------------------------------------------------------
old_pts = [
    ("4 层决策树", R["models"][0]["bytes"] / 1024, R["models"][0]["acc"] * 100, GREY, (7, -14)),
    ("逻辑回归", R["models"][1]["bytes"] / 1024, R["models"][1]["acc"] * 100, GREY, (7, -10)),
    ("初版 TF (INT8)", tf_v1["quant"]["int8"]["bytes"] / 1024, tf_v1["quant"]["int8"]["acc"] * 100, GREY, (8, -10)),
    ("原始 MLP", R["models"][3]["bytes"] / 1024, R["models"][3]["acc"] * 100, GREY, (-8, 8)),
    ("随机森林", R["models"][4]["bytes"] / 1024, R["models"][4]["acc"] * 100, GREY, (-8, 8)),
]
new_pts = [
    ("Pico TF 110 B\nINT2 (84.8%)", FP["pico_tf_int2"]["bytes"] / 1024, FP["pico_tf_int2"]["slot_align_acc"] * 100, TEAL, (-10, -4), "right"),
    ("Pico TF 184 B\nINT4 (89.6%)", FP["pico_tf_int4"]["bytes"] / 1024, FP["pico_tf_int4"]["slot_align_acc"] * 100, TEAL, (-10, 12), "right"),
    ("Nano TF 460 B\nINT4 (90.0%)", FP["nano_tf_int4"]["bytes"] / 1024, FP["nano_tf_int4"]["slot_stream_acc"] * 100, PURPLE, (0, 14), "center"),
    ("Nano GDN 528 B\nINT4 (89.7%)", FP["nano_gdn_int4"]["bytes"] / 1024, FP["nano_gdn_int4"]["slot_stream_acc"] * 100, BLUE, (12, -24), "left"),
    ("Nano TF 3.2 KB\nFP32 (90.8%)", FP["nano_tf_nofmts"]["bytes"] / 1024, FP["nano_tf_nofmts"]["slot_stream_acc"] * 100, PURPLE, (12, 2), "left"),
]

fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.axvspan(0.012, 4.5, color="#ECFDF5", zorder=0)

# Draw old Pareto curve (dashed)
old_fx = [R["models"][0]["bytes"] / 1024, R["models"][1]["bytes"] / 1024, tf_v1["quant"]["int8"]["bytes"] / 1024]
old_fy = [R["models"][0]["acc"] * 100, R["models"][1]["acc"] * 100, tf_v1["quant"]["int8"]["acc"] * 100]
ax.plot(old_fx, old_fy, "--", color=GREY, lw=2.0, alpha=0.8, zorder=2, label="迭代前 Pareto 前沿")

# Draw new Pareto curve (solid)
new_fx = [
    FP["pico_tf_int2"]["bytes"] / 1024,
    FP["pico_tf_int4"]["bytes"] / 1024,
    FP["nano_tf_int4"]["bytes"] / 1024,
    FP["nano_tf_nofmts"]["bytes"] / 1024,
]
new_fy = [
    FP["pico_tf_int2"]["slot_align_acc"] * 100,
    FP["pico_tf_int4"]["slot_align_acc"] * 100,
    FP["nano_tf_int4"]["slot_stream_acc"] * 100,
    FP["nano_tf_nofmts"]["slot_stream_acc"] * 100,
]
ax.plot(new_fx, new_fy, "-", color=PURPLE, lw=2.8, zorder=3, label="新前沿：FlowTS + QAT + SLOT")

for name, xkb, acc, col, ofs in old_pts:
    ax.scatter(xkb, acc, s=90, color=col, alpha=0.75, zorder=3)
    ha = "right" if ofs[0] < 0 else "left"
    ax.annotate(name, (xkb, acc), textcoords="offset points", xytext=ofs, ha=ha, fontsize=9.5, color=GREY)

for name, xkb, acc, col, ofs, ha in new_pts:
    ax.scatter(xkb, acc, s=210, marker="*", color=col, zorder=5)
    ax.annotate(name, (xkb, acc), textcoords="offset points", xytext=ofs, ha=ha, fontsize=9.2, color=col, weight="bold")

# Up-left arrow highlighting Pareto jump in open space
ax.annotate("", xy=(0.24, 88.2), xytext=(0.65, 81.4), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.4))
ax.text(0.42, 85.4, "前沿外推\n+10%", color=TEAL, fontsize=9.6, weight="bold", ha="left")

ax.set_xscale("log")
ax.set_xlim(0.012, 8000)
ax.set_ylim(72.5, 94.8)
ax.set_xticks([100 / 1024, 1, 10, 100, 1024])
ax.set_xticklabels(["100 B", "1 KB", "10 KB", "100 KB", "1 MB"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("模型内存占用（对数刻度）")
ax.set_ylabel("9 位陌生测试者准确率 (%)")
ax.set_title("Pareto 前沿跃升：准确率 vs. 内存体积", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=9.8, loc="lower right")
ax.grid(alpha=0.23)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f2_acc_vs_size.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------
# 2) F8: 6-Class Recall Breakthrough (Tree -> v1 TF -> FlowTS-TF 460B + SLOT -> FlowTS-GDN 528B + SLOT)
# ----------------------------------------------------------------------
cm_dt = np.array(R["confusion_dt6"], dtype=float)
rec_dt = (np.diag(cm_dt) / cm_dt.sum(axis=1)) * 100
rec_v1 = tf_v1["per_class_recall"]
rec_ftf = FP["nano_tf_int4"]["per_class_recall_slot"]
rec_fgdn = FP["nano_gdn_int4"]["per_class_recall_slot"]

x = np.arange(6)
w = 0.20
fig, ax = plt.subplots(figsize=(7.6, 4.8))
b1 = ax.bar(x - 1.5 * w, rec_dt, width=w, color=GREY, label="4 层决策树 (136 B)")
b2 = ax.bar(x - 0.5 * w, rec_v1, width=w, color="#A78BFA", label="初版 TF (2.6 KB)")
b3 = ax.bar(x + 0.5 * w, rec_ftf, width=w, color=PURPLE, label="FlowTS-TF+SLOT (460 B)")
b4 = ax.bar(x + 1.5 * w, rec_fgdn, width=w, color=TEAL, label="FlowTS-GDN+SLOT (528 B)")
for bars in (b1, b2, b3, b4):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", fontsize=7.6, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(ACT_ZH, fontsize=11.5)
ax.set_ylim(0, 124)
ax.set_ylabel("分动作召回率 (%)")
ax.set_title("FlowTS 双分支破解站姿掉点（66% → 88%）与上下楼", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=8.8, loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.22)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f8_seq_recall.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------
# 3) F9 (NEW): SLOT (Yang Hu et al. 2025) Zero-Label Test-Time Gain Across Byte Budgets
# ----------------------------------------------------------------------
slot_keys = ["pico_tf_int4", "pico_gdn_int4", "nano_tf_int4", "nano_gdn_int4", "nano_tf_nofmts"]
slot_lbls = ["Pico TF\n184 B", "Pico GDN\n206 B", "Nano TF\n460 B", "Nano GDN\n528 B", "Nano TF\n3.2 KB"]
v_base = [FP[k]["base_acc"] * 100 for k in slot_keys]
v_str = [FP[k]["slot_stream_acc"] * 100 for k in slot_keys]
v_usr = [FP[k]["slot_align_acc"] * 100 for k in slot_keys]

x = np.arange(len(slot_keys))
w = 0.26
fig, ax = plt.subplots(figsize=(7.5, 4.7))
b1 = ax.bar(x - w, v_base, width=w, color=GREY, label="无适配 (Base)")
b2 = ax.bar(x, v_str, width=w, color=BLUE, label="因果流式 SLOT")
b3 = ax.bar(x + w, v_usr, width=w, color=TEAL, label="每用户 SLOT (48–64 B)")
for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.1f}", ha="center", fontsize=8.4, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(slot_lbls, fontsize=10.8)
ax.set_ylim(84.0, 93.2)
ax.set_ylabel("9 位陌生测试者准确率 (%)")
ax.set_title("SLOT（Hu et al., 2025）测试时零标签自适应增益", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=9.0, loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.22)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f9_slot_ttt.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------
# 4) F4_NEW: Confusion Matrix of Nano FlowTS-TF (460 B INT4) + SLOT
# ----------------------------------------------------------------------
cm = np.array(FP["nano_tf_int4"]["cm_slot"], dtype=float)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(ACT_ZH, rotation=28, ha="right", fontsize=11.5)
ax.set_yticklabels(ACT_ZH, fontsize=11.5)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else NAVY, fontsize=11.5)
ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
ax.set_title("460 B FlowTS-TF (INT4) + SLOT 混淆矩阵 (%)", color=NAVY, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f4_confusion_new.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------
# 5) F5: PTQ Collapse vs STE QAT Rescue vs QAT+SLOT on Nano FlowTS-TF d=8
# ----------------------------------------------------------------------
PQ = R["fmts_pareto"]["ptq_vs_qat_nano_tf"]
ks = ["fp32", "int8", "int4", "int2"]
klbl = ["FP32\n(3.2 KB)", "INT8\n(860 B)", "INT4\n(460 B)", "INT2\n(260 B)"]
x = np.arange(4)
w = 0.25
y_ptq = [PQ[k]["ptq"] * 100 for k in ks]
y_qat = [PQ[k]["qat"] * 100 for k in ks]
y_qsl = [PQ[k]["qat_slot"] * 100 for k in ks]

fig, ax = plt.subplots(figsize=(7.5, 4.7))
b1 = ax.bar(x - w, y_ptq, width=w, color=GREY, label="训练后量化 PTQ")
b2 = ax.bar(x, y_qat, width=w, color=PURPLE, label="量化感知训练 STE QAT")
b3 = ax.bar(x + w, y_qsl, width=w, color=TEAL, label="STE QAT + SLOT 自适应")
for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.8, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(klbl, fontsize=11.2)
ax.set_ylim(0, 110)
ax.set_ylabel("9 位陌生测试者准确率 (%)")
ax.set_title("Nano FlowTS-TF (830 参)：PTQ 崩塌 vs. QAT 拯救", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.22)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f5_quant.png"), dpi=200)
plt.close(fig)

print("ALL PARETO FIGS OK")

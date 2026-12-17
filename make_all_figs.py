#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate updated Chinese figures from results.json (including Super-Tiny Transformer & Super-Tiny GDN)."""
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
    "font.size": 12.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
NAVY, BLUE, TEAL, CORAL, GOLD, GREY, PURPLE = "#0F294A", "#2563EB", "#0D9488", "#DC2626", "#D97706", "#64748B", "#7C3AED"
ACT_ZH = ["走路", "上楼", "下楼", "坐着", "站着", "躺着"]

tf = R["tiny_seq"]["transformer"]
gdn = R["tiny_seq"]["gdn"]

# 1) Upgraded F2: Accuracy vs. Model Size (all 7 models, highlighting INT8 Transformer & GDN)
pts = [
    ("4 层决策树", R["models"][0]["bytes"] / 1024, R["models"][0]["acc"] * 100, TEAL, (8, -3)),
    ("逻辑回归", R["models"][1]["bytes"] / 1024, R["models"][1]["acc"] * 100, GOLD, (8, -4)),
    ("轻量 MLP", R["models"][2]["bytes"] / 1024, R["models"][2]["acc"] * 100, GREY, (8, -10)),
    ("超微 Transformer\n(INT8, 2.6 KB)", tf["quant"]["int8"]["bytes"] / 1024, tf["quant"]["int8"]["acc"] * 100, PURPLE, (9, -8)),
    ("超微 GDN\n(INT8, 3.0 KB)", gdn["quant"]["int8"]["bytes"] / 1024, gdn["quant"]["int8"]["acc"] * 100, BLUE, (10, -24)),
    ("原始信号 MLP", R["models"][3]["bytes"] / 1024, R["models"][3]["acc"] * 100, NAVY, (-8, 8)),
    ("随机森林", R["models"][4]["bytes"] / 1024, R["models"][4]["acc"] * 100, CORAL, (-10, 8)),
]
fig, ax = plt.subplots(figsize=(7.6, 4.9))
ax.axvspan(0.008, 4.5, color="#ECFDF5", zorder=0)
for name, xkb, acc, col, ofs in pts:
    star = "超微" in name
    ax.scatter(xkb, acc, s=210 if star else 135, marker="*" if star else "o", color=col, zorder=4)
    ha = "right" if ofs[0] < 0 else "left"
    ax.annotate(name, (xkb, acc), textcoords="offset points", xytext=ofs, ha=ha, fontsize=10.8,
                color=col if star else NAVY, weight="bold" if star else "normal")
ax.set_xscale("log")
ax.set_xlim(0.008, 12000)
ax.set_ylim(73.2, 87.4)
ax.set_xticks([10 / 1024, 100 / 1024, 1, 10, 100, 1024, 10240])
ax.set_xticklabels(["10 B", "100 B", "1 KB", "10 KB", "100 KB", "1 MB", "10 MB"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("模型内存占用（对数刻度）")
ax.set_ylabel("测试准确率 (%)")
ax.set_title("7 种模型：测试准确率 vs. 内存体积（9 位陌生人）", color=NAVY, weight="bold")
ax.grid(alpha=0.25)
ax.text(0.015, 75.5, "可塞进传感器\n或微控制器片上", color=TEAL, fontsize=11, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f2_acc_vs_size.png"), dpi=200)
plt.close(fig)

# 2) NEW F8: Per-class recall comparison (Depth-4 Tree vs Super-Tiny Transformer vs Super-Tiny GDN)
cm_dt = np.array(R["confusion_dt6"], dtype=float)
rec_dt = (np.diag(cm_dt) / cm_dt.sum(axis=1)) * 100
rec_tf = tf["per_class_recall"]
rec_gdn = gdn["per_class_recall"]

x = np.arange(6)
w = 0.26
fig, ax = plt.subplots(figsize=(7.6, 4.7))
b1 = ax.bar(x - w, rec_dt, width=w, color=GREY, label="4 层决策树 (136 B)")
b2 = ax.bar(x, rec_tf, width=w, color=PURPLE, label="超微 Transformer (10.1 KB)")
b3 = ax.bar(x + w, rec_gdn, width=w, color=BLUE, label="超微 GDN (11.7 KB)")
for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", fontsize=8.8, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(ACT_ZH, fontsize=12)
ax.set_ylim(0, 122)
ax.set_ylabel("分动作召回率 (%)")
ax.set_title("时序建模显著攻克走路与上下楼（6 类动作召回率）", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=9.2, loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.22)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f8_seq_recall.png"), dpi=200)
plt.close(fig)

# 3) Upgraded F5: Post-training quantization comparison across MLP, Super-Tiny Transformer, Super-Tiny GDN
ks = ["fp32", "int8", "int4", "int2"]
klbl = ["FP32", "INT8", "INT4", "INT2"]
x = np.arange(4)
w = 0.25
a_mlp = [R["quant"][k]["acc"] * 100 for k in ks]
a_tf = [tf["quant"][k]["acc"] * 100 for k in ks]
a_gdn = [gdn["quant"][k]["acc"] * 100 for k in ks]

fig, ax = plt.subplots(figsize=(7.5, 4.6))
b1 = ax.bar(x - w, a_mlp, width=w, color=GREY, label="原始 MLP (226 KB)")
b2 = ax.bar(x, a_tf, width=w, color=PURPLE, label="超微 Transformer (10.1 KB)")
b3 = ax.bar(x + w, a_gdn, width=w, color=TEAL, label="超微 GDN (11.7 KB)")
for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.8, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(klbl, fontsize=12)
ax.set_ylim(0, 114)
ax.set_ylabel("测试准确率 (%)")
ax.set_title("三类神经网络训练后量化（PTQ）对比", color=NAVY, weight="bold")
ax.legend(frameon=False, fontsize=9.2, loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.22)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "f5_quant.png"), dpi=200)
plt.close(fig)
print("UPDATED FIGS OK")

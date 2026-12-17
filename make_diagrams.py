#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagram figures in clean Chinese (no data needed)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs"); os.makedirs(FIG, exist_ok=True)
NAVY, BLUE, TEAL, CORAL, GOLD, GREY, PURPLE = "#0F294A", "#2563EB", "#0D9488", "#DC2626", "#D97706", "#64748B", "#7C3AED"
plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 13,
})


def box(ax, x, y, w, h, txt, fc, ec, fs=12.5, color=NAVY, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, c=GREY):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=c))


# f6: pipeline inside the sensor
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 3.6)
t = np.linspace(0, 1, 100)
ax.add_patch(FancyBboxPatch((0.1, 0.55), 2.35, 2.35, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#EFF6FF", ec=BLUE, lw=2))
for k, c in enumerate([BLUE, TEAL, CORAL]):
    ax.plot(0.3 + 1.95 * t, 2.52 - k * 0.44 + 0.11 * np.sin(2 * np.pi * (3 + k) * t), color=c, lw=1.6)
ax.text(1.275, 0.92, "x, y, z 三轴信号\n128 采样点（2.56 秒）", ha="center", va="center", fontsize=10.5, color=NAVY)
arrow(ax, 2.55, 1.75, 3.1, 1.75)
box(ax, 3.15, 0.75, 2.6, 2.0, "24 个轻量统计特征\n均值 · 标准差 · 最值\n极差 · 能量", "#ECFDF5", TEAL, 12)
arrow(ax, 5.85, 1.75, 6.45, 1.75)
# tiny tree
ax.add_patch(FancyBboxPatch((6.5, 0.55), 3.0, 2.35, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#FFFBEB", ec=GOLD, lw=2))
nodes = [(8.0, 2.58), (7.25, 2.0), (8.75, 2.0), (6.9, 1.45), (7.6, 1.45), (8.4, 1.45), (9.1, 1.45)]
for (a, b) in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
    ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color=GOLD, lw=2)
for i, (x, y) in enumerate(nodes):
    ax.add_patch(plt.Circle((x, y), 0.12, color=GOLD if i < 3 else TEAL))
ax.text(8.0, 0.90, "极简决策树\n仅需 “若 特征 > 阈值” 比较", ha="center", va="center", fontsize=10.5, color=NAVY)
arrow(ax, 9.6, 1.75, 10.2, 1.75)
box(ax, 10.25, 1.0, 1.65, 1.5, "识别“走路”\n→ 按需唤醒\n主 CPU", "#F5F3FF", PURPLE, 11.5)
ax.text(6.0, 3.3, "以下全部流程在 MEMS 传感器芯片内部运行 —— 无需唤醒主处理器", ha="center", fontsize=13.5, color=NAVY, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f6_pipeline.png"), dpi=200); plt.close(fig)

# f7: where to run AI
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.2)
cols = [
    ("云端服务器", "#FEF2F2", CORAL, ["无线上传全部原始数据", "模型大、上限精度高", "高延迟、必须保持联网", "隐私风险大、能耗最高"]),
    ("手机主 CPU / MCU", "#EFF6FF", BLUE, ["主芯片必须全天候清醒", "可运行中等规模模型", "本地响应快、不依赖网络", "持续监测会迅速掉电"]),
    ("MEMS 传感器内部", "#ECFDF5", TEAL, ["主 CPU 休眠，事件才唤醒", "极小模型（决策树，字节级）", "延迟最低、功耗最低", "原始数据完全不出芯片"]),
]
for i, (title, fc, ec, lines) in enumerate(cols):
    x = 0.2 + i * 3.65
    ax.add_patch(FancyBboxPatch((x, 0.2), 3.3, 3.7, boxstyle="round,pad=0.02,rounding_size=0.2", fc=fc, ec=ec, lw=2.5))
    ax.text(x + 1.65, 3.45, title, ha="center", fontsize=16, color=ec, weight="bold")
    for k, ln in enumerate(lines):
        ax.text(x + 0.22, 2.75 - k * 0.62, "• " + ln, fontsize=12.5, color=NAVY)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f7_where.png"), dpi=200); plt.close(fig)

# f0: MEMS in one picture (junior-high)
fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.5)
ax.add_patch(Rectangle((0.3, 0.9), 9.4, 4.8, fill=False, lw=3, ec=NAVY))
ax.text(5, 6.02, "手机里的微型芯片（小于 1 毫米）", ha="center", color=NAVY, fontsize=12.5, weight="bold")
xs = np.linspace(0.3, 3.7, 200)
ax.plot(xs, 3.3 + 0.35 * np.sin((xs - 0.3) * 9), color=TEAL, lw=3)
ax.add_patch(Rectangle((3.7, 2.3), 2.5, 2.0, fc="#DBEAFE", ec=BLUE, lw=3))
ax.text(4.95, 3.3, "极微小\n质量块", ha="center", va="center", fontsize=14, color=NAVY, weight="bold")
ax.text(2.0, 4.1, "微弹簧", ha="center", color=TEAL, fontsize=13, weight="bold")
ax.add_patch(Rectangle((6.6, 2.3), 0.25, 2.0, fc=CORAL))
ax.text(8.2, 3.3, "固定极板：\n缝隙变化\n→ 电信号", ha="center", va="center", color=CORAL, fontsize=11.5, weight="bold")
ax.annotate("", xy=(9.4, 1.4), xytext=(7.2, 1.4), arrowprops=dict(arrowstyle="->", lw=3, color=GOLD))
ax.text(8.3, 1.62, "手机移动", ha="center", color=GOLD, fontsize=12, weight="bold")
ax.text(5, 0.35, "手机一动 → 小方块因惯性滞后 → 缝隙改变 → 输出数字", ha="center", fontsize=12.2, color=NAVY, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "f0_mems_simple.png"), dpi=200); plt.close(fig)
print("DIAGRAMS ZH OK")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13-slide Chinese PPTX for EST4800 MEMS Final Project (with Super-Tiny Transformer, Super-Tiny GDN & GitHub OSS)."""
import json, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from script_zh import ZH

FIG = os.path.join(HERE, "figs")
R = json.load(open(os.path.join(HERE, "results.json")))
OUT = os.path.join(HERE, "20251203376_EST4800_AI_in_MEMS_Sensor_中文版.pptx")
OUT_LEGACY = os.path.join(HERE, "20251203376_EST4800_AI_in_MEMS_Sensor.pptx")
REPO_URL = "https://github.com/yanghu819/mems-tiny-ai"

M = {m["model"].split(" (")[0].split(" d=")[0]: m for m in R["models"]}
DT4 = [r for r in R["dt_curve"] if r["depth"] == 4][0]
DT3 = [r for r in R["dt_curve"] if r["depth"] == 3][0]
LR = M["Logistic regression"]; MS = M["Small MLP"]; MR = M["MLP on raw signal"]; RF = M["Random forest"]
TF = R["tiny_seq"]["transformer"]
GDN = R["tiny_seq"]["gdn"]
Q = R["quant"]
cm = R["confusion_dt6"]
sit_as_stand = cm[3][4] / sum(cm[3]) * 100
stand_as_sit = cm[4][3] / sum(cm[4]) * 100
up_rec = cm[1][1] / sum(cm[1]) * 100
up_as_walk = cm[1][0] / sum(cm[1]) * 100
pct = lambda x: f"{x*100:.1f}%"
kb = lambda b: f"{b/1024:.1f} KB" if b >= 1024 else f"{b} B"

NAVY = RGBColor(0x0F, 0x29, 0x4A); BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x0D, 0x94, 0x88); CORAL = RGBColor(0xDC, 0x26, 0x26)
GOLD = RGBColor(0xD9, 0x77, 0x06); DARK = RGBColor(0x1E, 0x29, 0x3B)
GREY = RGBColor(0x64, 0x74, 0x8B); LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); TINT = RGBColor(0xEF, 0xF6, 0xFF)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
TOTAL = 13


def tb(slide, x, y, w, h, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, ln in enumerate(text if isinstance(text, list) else [text]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = ln
        for f in (p.font, r.font):
            f.size = Pt(size); f.bold = bold; f.color.rgb = color; f.name = FONT
        p.alignment = align; p.space_after = Pt(6)
    return box


def bullets(slide, x, y, w, h, items, size=17.5):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        a, b = it if isinstance(it, tuple) else ("", it)
        for txt, bold, col in (("• " + a, True, NAVY), (b, False, DARK)):
            if not txt.strip("• ") and txt != "• ":
                continue
            r = p.add_run(); r.text = txt
            r.font.size = Pt(size); r.font.name = FONT; r.font.bold = bold; r.font.color.rgb = col
        p.space_after = Pt(10)


def card(slide, x, y, w, h, fill=LIGHT, line=BLUE):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.color.rgb = line; s.line.width = Pt(1.5)
    s.adjustments[0] = 0.06


def header(slide, title, sub, n):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    tb(slide, 0.55, 0.28, 12.2, 0.7, title, 27.5, True, NAVY)
    if sub: tb(slide, 0.55, 0.96, 12.2, 0.5, sub, 15.5, False, GREY)
    tb(slide, 0.55, 7.0, 10.2, 0.35, "EST4800 MEMS 期末汇报 · 胡洋 (20251203376) · 开源仓库：github.com/yanghu819/mems-tiny-ai", 10.5, False, GREY)
    tb(slide, 11.8, 7.0, 1.0, 0.35, f"{n} / {TOTAL}", 11, False, GREY, PP_ALIGN.RIGHT)


def pic(slide, name, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    slide.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), **kw)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# 1 封面
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb(s, 0.9, 1.05, 11.5, 0.5, "EST4800 · 微机电系统设计与制造 · 期末调研汇报", 17.5, False, RGBColor(0x99, 0xF6, 0xE4))
tb(s, 0.9, 1.7, 11.8, 2.2, ["传感器里的 AI：", "MEMS 加速度计上的微型机器学习与时序建模"], 35, True, WHITE)
tb(s, 0.9, 3.9, 11.5, 0.6, "从 136 B 决策树到 2.6 KB 超微 Transformer 与 Gated DeltaNet（GDN）", 19.5, False, RGBColor(0xBF, 0xDB, 0xFE))
tb(s, 0.9, 5.0, 11.5, 0.5, "胡洋（Yang HU）· 20251203376 · 人工智能专业 · 西湖大学", 17.5, False, WHITE)
tb(s, 0.9, 5.52, 11.5, 0.5, "授课教师：王伟教授 · 2026 年 12 月 18 日", 15.5, False, RGBColor(0x99, 0xF6, 0xE4))
card(s, 0.9, 6.18, 11.4, 0.65, RGBColor(0x16, 0x3A, 0x63), TEAL)
tb(s, 1.15, 6.28, 10.9, 0.45, f"全部代码、训练日志、模型权重与实验报告已开源：{REPO_URL}", 14.5, True, RGBColor(0x99, 0xF6, 0xE4))

# 2 动机
s = prs.slides.add_slide(BLANK)
header(s, "研究动机：让全天候 AI 搬进传感器芯片内部", "数十亿颗 MEMS 运动传感器全天候开机 —— 但主处理器应当休眠", 2)
bullets(s, 0.6, 1.65, 7.0, 5.0, [
    ("无处不在：", "手机、手表、耳机、游戏手柄里都装着 MEMS 加速度计"),
    ("全天候运行：", "计步、运动识别、跌倒监测需要 24 小时持续工作"),
    ("核心痛点：", "把原始数据不断传给主 CPU 或云端会让大芯片无法休眠 → 掉电快、延迟高、隐私风险"),
    ("解决思路：", "在传感器内部跑一个极小模型，只有检测到关键事件时再唤醒主 CPU"),
], 18.5)
card(s, 8.0, 1.7, 4.8, 4.6, TINT, TEAL)
tb(s, 8.25, 1.9, 4.35, 0.5, "和大模型系统一脉相承", 19.5, True, TEAL)
tb(s, 8.25, 2.55, 4.35, 3.6, [
    "搬运数据的代价，远大于就地计算的代价。",
    "",
    "大模型系统：把张量留在片上（省内存带宽）。",
    "智能传感器：把判断留在片上（省无线传输与 CPU 唤醒）。",
], 17, False, DARK)

# 3 唯一的 5% 硬件页
s = prs.slides.add_slide(BLANK)
header(s, "一页看懂 MEMS 器件（初中物理版）", "电容式加速度计 —— 不讲微纳工艺，只看输入输出直觉", 3)
pic(s, "f0_mems_simple.png", 0.5, 1.5, w=6.6)
bullets(s, 7.4, 1.85, 5.5, 4.6, [
    ("芯片内部：", "一个比沙粒还小的小方块，被几根极细的弹簧吊在中间"),
    ("运动瞬间：", "手机移动时，小方块因为惯性稍微滞后，与旁边金属板的缝隙随之改变"),
    ("数字输出：", "芯片把缝隙变化转成电信号 —— 每秒输出 50 组 (x, y, z) 三个数字"),
    ("对 AI 而言：", "这就是一段最标准的三通道时间序列"),
], 18.5)

# 4 架构对比
s = prs.slides.add_slide(BLANK)
header(s, "AI 模型应该跑在哪里？", "全天候运动感知的三种部署架构对比", 4)
pic(s, "f7_where.png", 0.5, 1.5, w=12.3)
tb(s, 0.6, 6.32, 12.2, 0.5, "工业界最新商用智能 MEMS 传感器已内置专门运行极小模型的片上机器学习核（如 ST LSM6DSOX 系列惯性传感器）。", 14.5, False, GREY)

# 5 任务与真实数据
s = prs.slides.add_slide(BLANK)
header(s, "实验任务与真实数据：人体活动识别", "UCI HAR 公开数据集 —— 智能手机佩戴于腰间，30 位志愿者，6 种日常动作", 5)
pic(s, "f1_signals.png", 0.4, 1.45, w=8.2)
card(s, 8.85, 1.6, 4.0, 4.9, TINT, BLUE)
bullets(s, 9.0, 1.8, 3.75, 4.6, [
    ("输入信号：", "仅使用加速度计三轴 (x, y, z)"),
    ("时间窗口：", "128 采样点 = 2.56 秒 @ 50 Hz"),
    ("六类动作：", "走路、上楼、下楼、坐着、站着、躺着"),
    ("严格划分：", f"{R['train_subjects']} 人训练（{R['n_train']} 段），{R['test_subjects']} 位陌生人测试（{R['n_test']} 段）"),
], 15.5)

# 6 片上模型基线
s = prs.slides.add_slide(BLANK)
header(s, "片上基线方案：轻量特征 + 决策树", "专为几乎没有内存、缺少硬件乘法器的传感器芯片设计", 6)
pic(s, "f6_pipeline.png", 0.4, 1.5, w=12.5)
bullets(s, 0.7, 5.3, 12.0, 1.65, [
    ("极简优势：", "决策树只做阈值比较（仅几百字节），均值/最值/极差可用滑动累加完成"),
    ("核心局限：", "全局统计特征会丢掉波形的时间先后顺序 —— 这正是超微型时序模型的切入点"),
], 16.5)

# 7 核心实验总对比（7 种模型）
s = prs.slides.add_slide(BLANK)
header(s, "7 种模型对比：准确率 vs. 内存体积", "全部指标均在 9 位陌生测试者数据上实测（代码与日志均已开源）", 7)
pic(s, "f2_acc_vs_size.png", 0.35, 1.45, w=7.45)
rows = [
    ("模型", "准确率", "内存占用"),
    ("决策树（深度 4）", pct(DT4["acc"]), kb(DT4["bytes"])),
    ("逻辑回归（24 特征）", pct(LR["acc"]), kb(LR["bytes"])),
    ("超微 Transformer (INT8)", pct(TF["quant"]["int8"]["acc"]), kb(TF["quant"]["int8"]["bytes"])),
    ("超微 GDN (INT8)", pct(GDN["quant"]["int8"]["acc"]), kb(GDN["quant"]["int8"]["bytes"])),
    ("轻量 MLP（24 特征）", pct(MS["acc"]), kb(MS["bytes"])),
    ("原始信号 MLP", pct(MR["acc"]), kb(MR["bytes"])),
    ("随机森林（200 棵）", pct(RF["acc"]), kb(RF["bytes"])),
]
tbl = s.shapes.add_table(len(rows), 3, Inches(7.92), Inches(1.55), Inches(5.06), Inches(4.35)).table
for j, wd in enumerate([2.96, 0.95, 1.15]): tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j); c.text = v; p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        hl = i in (3, 4)
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (RGBColor(0xF3, 0xE8, 0xFF) if i == 3 else (RGBColor(0xEC, 0xFD, 0xF5) if i == 4 else (WHITE if i % 2 else LIGHT)))
        for f in [p.font] + [x.font for x in p.runs]:
            f.size = Pt(12.5); f.name = FONT; f.bold = (i == 0 or hl); f.color.rgb = WHITE if i == 0 else (PURPLE if i == 3 else (TEAL if i == 4 else DARK))
tb(s, 7.95, 6.02, 5.0, 0.85, f"仅 {kb(TF['quant']['int8']['bytes'])} 的超微 Transformer 达 {pct(TF['quant']['int8']['acc'])}，比 {kb(MR['bytes'])} MLP 小 87 倍且高出 5.1%。", 13.8, True, PURPLE)

# 8 新增核心页：Super-Tiny Transformer vs Super-Tiny GDN
s = prs.slides.add_slide(BLANK)
header(s, "超微型时序建模：Transformer vs. GDN（Gated DeltaNet）", "直接建模三轴时间序列（Patch=8 → 16 个时间块），告别手工统计特征", 8)
pic(s, "f8_seq_recall.png", 0.35, 1.48, w=7.55)
card(s, 8.05, 1.55, 4.9, 5.15, TINT, PURPLE)
bullets(s, 8.22, 1.7, 4.6, 4.9, [
    ("超微 Transformer（2,598 参数）：", f"1 层 16 维 2 头 + RoPE，FP32 {pct(TF['acc'])}（{kb(TF['bytes'])}），INT8 {pct(TF['quant']['int8']['acc'])}（{kb(TF['quant']['int8']['bytes'])}）"),
    ("超微 GDN（2,986 参数）：", f"Gated DeltaNet 门控增量规则，FP32 {pct(GDN['acc'])}（{kb(GDN['bytes'])}），INT4 仅 {kb(GDN['quant']['int4']['bytes'])} 仍保 {pct(GDN['quant']['int4']['acc'])}"),
    ("时序收益巨大：", f"上楼召回率由 {up_rec:.0f}% 飙升至 {TF['per_class_recall'][1]:.1f}% / {GDN['per_class_recall'][1]:.1f}%，下楼升至 94%–96%"),
    ("GDN 流式优势：", "无需 KV Cache，仅需 512 B 恒定状态矩阵按时间步增量更新，天然契合 24 小时流式传感器"),
], 14.8)

# 9 决策树缩放曲线
s = prs.slides.add_slide(BLANK)
header(s, "纯片上决策树究竟能压到多小？", "决策树深度与测试准确率 —— 性价比拐点出现得非常早", 9)
pic(s, "f3_tree_depth.png", 0.4, 1.5, w=7.3)
card(s, 8.0, 1.7, 4.8, 4.6, TINT, TEAL)
bullets(s, 8.2, 1.9, 4.45, 4.3, [
    ("深度 3：", f"仅 {DT3['nodes']} 个节点就达到 {pct(DT3['acc'])}"),
    ("深度 4：", f"{DT4['nodes']} 个节点（{kb(DT4['bytes'])}）达到 {pct(DT4['acc'])}"),
    ("继续加深（至 12 层）：", "准确率横盘在 74%–75%，白占内存无明显收益"),
    ("核心启示：", "与大模型 Scaling Law 相同 —— 边际收益递减，选在曲线拐点最划算"),
], 16.5)

# 10 误差分析
s = prs.slides.add_slide(BLANK)
header(s, "误差分析：算法能解决什么，硬件上限在哪里？", "4 层决策树混淆矩阵与时序模型的对比洞察", 10)
pic(s, "f4_confusion.png", 0.5, 1.45, h=5.4)
card(s, 7.3, 1.65, 5.5, 4.9, LIGHT, CORAL)
bullets(s, 7.5, 1.8, 5.15, 4.65, [
    ("动静区分（100% 干净）：", "运动类与静止类之间 0% 交叉误判；躺着召回率 100%（重力方向明显改变）"),
    ("误差 1 — 上下楼与走路（已由时序模型攻克）：", f"4 层树上楼召回仅 {up_rec:.0f}%，换上超微 Transformer / GDN 后跃升至 84%–87%"),
    ("误差 2 — 坐着与站着（传感器物理上限）：", f"两者均为静止状态，重力向量几乎相同，单加速度计难以彻底分开（互混 {sit_as_stand:.0f}%–{stand_as_sit:.0f}%）"),
    ("系统级解法：", "小树常开判动静 → 按需唤醒超微 GDN 细判步态 / 融合陀螺仪区分坐站"),
], 15.0)

# 11 CS336 量化（三模型对比）
s = prs.slides.add_slide(BLANK)
header(s, "压缩神经网络：把 CS336 量化搬到传感器模型上", "原始 MLP、超微 Transformer 与超微 GDN 的训练后量化（PTQ）实测", 11)
pic(s, "f5_quant.png", 0.35, 1.48, w=7.45)
card(s, 8.0, 1.65, 4.85, 4.75, TINT, BLUE)
bullets(s, 8.18, 1.82, 4.5, 4.45, [
    ("INT8 全线免费：", f"三类模型体积均缩 4 倍且零掉点（超微 Transformer 达 {pct(TF['quant']['int8']['acc'])} @ {kb(TF['quant']['int8']['bytes'])}）"),
    ("INT4 惊喜 — GDN 最抗压：", f"超微 GDN 压至仅 {kb(GDN['quant']['int4']['bytes'])} 仍保 {pct(GDN['quant']['int4']['acc'])}，领先 INT4 Transformer（{pct(TF['quant']['int4']['acc'])}）5.2%"),
    ("INT2 全线崩塌：", f"三者骤降至 25%–35%，直接截断破坏决策边界"),
    ("与大模型一致：", "8-bit 即开即用；低于 4-bit 必须引入量化感知训练（QAT）"),
], 15.2)

# 12 未来方向
s = prs.slides.add_slide(BLANK)
header(s, "开放挑战与未来方向", "人工智能研究者可以为智能 MEMS 传感器贡献什么", 12)
items = [
    (CORAL, "跨用户个性化", "每个人走路步态不同 → 如何在片上仅用极少量样本完成快速微调"),
    (GOLD, "抗传感器漂移", "温度变化与器件老化会让输出偏移 → 算法侧自校准与鲁棒特征设计"),
    (PURPLE, "GDN 流式硬件协同", "将 512 B 恒定状态的门控增量规则直接映射到超低功耗片上电路"),
    (TEAL, "极限字节预算 QAT", "结合量化感知训练，把超微序列模型进一步压缩至 1 KB 以内"),
]
for i, (col, a, b) in enumerate(items):
    y = 1.6 + i * 1.25
    card(s, 0.7, y, 11.9, 1.05, LIGHT, col)
    tb(s, 0.95, y + 0.2, 3.3, 0.7, a, 19, True, col)
    tb(s, 4.25, y + 0.22, 8.15, 0.7, b, 16.5, False, DARK)

# 13 总结与开源声明
s = prs.slides.add_slide(BLANK)
header(s, "总结与全面开源", "感谢各位老师同学，欢迎提问与复现！", 13)
for i, (col, t) in enumerate([
    (BLUE, "从 AI 视角看，MEMS 加速度计本质上是把物理运动转化为三通道时间序列"),
    (TEAL, f"极致轻量基线可行：{kb(DT4['bytes'])} 决策树达 {pct(DT4['acc'])}（动静 0% 误判），{kb(LR['bytes'])} 线性模型达 {pct(LR['acc'])}"),
    (PURPLE, f"超微时序模型领跑：Transformer（{kb(TF['quant']['int8']['bytes'])} INT8）达 {pct(TF['quant']['int8']['acc'])}；GDN（512 B 流式状态）INT4 仅 {kb(GDN['quant']['int4']['bytes'])} 仍达 {pct(GDN['quant']['int4']['acc'])}"),
    (GOLD, "INT8 量化三类模型零掉点缩 4 倍；剩余坐站瓶颈需靠陀螺仪/气压计硬件协同"),
]):
    y = 1.52 + i * 1.08
    card(s, 0.8, y, 11.7, 0.88, LIGHT, col)
    tb(s, 1.08, y + 0.18, 11.2, 0.56, t, 16.8, True, NAVY)
card(s, 0.8, 5.9, 11.7, 0.78, TINT, TEAL)
tb(s, 1.08, 6.1, 11.2, 0.45, "全面开源：全部代码、训练日志、模型权重与实验报告 → github.com/yanghu819/mems-tiny-ai", 15, True, TEAL)

for sl, txt in zip(prs.slides, ZH):
    notes(sl, txt)

prs.save(OUT)
prs.save(OUT_LEGACY)
print("SAVED", OUT)

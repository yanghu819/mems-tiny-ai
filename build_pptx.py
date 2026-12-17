#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13-slide Chinese PPTX: AI Inside the MEMS Sensor — FM-TS + Super-Tiny TF/GDN + SLOT (2025) + STE QAT."""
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
LR = M["Logistic regression"]; MR = M["MLP on raw signal"]
TF1 = R["tiny_seq"]["transformer"]
FP = R["fmts_pareto"]["models"]
PQ = R["fmts_pareto"]["ptq_vs_qat_nano_tf"]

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


def bullets(slide, x, y, w, h, items, size=17.0):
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
    tb(slide, 0.55, 0.28, 12.2, 0.7, title, 27, True, NAVY)
    if sub: tb(slide, 0.55, 0.96, 12.2, 0.5, sub, 15, False, GREY)
    tb(slide, 0.55, 7.0, 10.5, 0.35, "EST4800 MEMS 期末汇报 · 胡洋 (20251203376) · 开源仓库：github.com/yanghu819/mems-tiny-ai", 10.5, False, GREY)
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
tb(s, 0.9, 1.0, 11.5, 0.5, "EST4800 · 微机电系统设计与制造 · 期末调研汇报", 17.5, False, RGBColor(0x99, 0xF6, 0xE4))
tb(s, 0.9, 1.65, 11.8, 2.2, ["传感器里的 AI：", "FM-TS 流匹配、超微时序模型与 SLOT 测试时适配"], 34, True, WHITE)
tb(s, 0.9, 3.85, 11.5, 0.6, "推动 MEMS 加速度计 Pareto 前沿：184 B 达 89.6%，460 B 达 90.0%，3.2 KB 破 90.8%", 18.5, False, RGBColor(0xBF, 0xDB, 0xFE))
tb(s, 0.9, 4.95, 11.5, 0.5, "胡洋（Yang HU）· 20251203376 · 人工智能专业 · 西湖大学", 17.5, False, WHITE)
tb(s, 0.9, 5.48, 11.5, 0.5, "授课教师：王伟教授 · 2026 年 12 月 18 日", 15.5, False, RGBColor(0x99, 0xF6, 0xE4))
card(s, 0.9, 6.16, 11.4, 0.66, RGBColor(0x16, 0x3A, 0x63), TEAL)
tb(s, 1.15, 6.28, 10.9, 0.45, f"全部 6 轮迭代代码、训练日志、模型权重与报告已开源：{REPO_URL}", 14.5, True, RGBColor(0x99, 0xF6, 0xE4))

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

# 5 真实数据与零泄漏协议
s = prs.slides.add_slide(BLANK)
header(s, "真实数据与严谨评测协议：UCI HAR", "智能手机佩戴于腰间，30 位志愿者，6 种日常动作 —— 严格按人划分、零测试泄漏", 5)
pic(s, "f1_signals.png", 0.4, 1.45, w=8.2)
card(s, 8.85, 1.58, 4.05, 5.0, TINT, BLUE)
bullets(s, 9.0, 1.75, 3.8, 4.75, [
    ("输入信号：", "仅用单加速度计三轴 (x, y, z)，128 点 = 2.56 秒 @ 50 Hz"),
    ("六类动作：", "走路、上楼、下楼、坐着、站着、躺着"),
    ("零泄漏迭代：", "先在 21 名训练者内划 17 训 / 4 验完成 6 轮消融与选型"),
    ("最终评测：", f"锁定配方后用全量 21 人重训，在 {R['test_subjects']} 位陌生测试者（{R['n_test']} 段）上一次出分"),
], 14.8)

# 6 极简基线与瓶颈
s = prs.slides.add_slide(BLANK)
header(s, "片上极简基线：轻量特征 + 决策树", "专为几乎没有内存、缺少硬件乘法器的传感器芯片设计", 6)
pic(s, "f6_pipeline.png", 0.4, 1.5, w=12.5)
bullets(s, 0.7, 5.28, 12.0, 1.65, [
    ("基线表现：", f"4 层 17 节点决策树仅 {kb(DT4['bytes'])} 达 {pct(DT4['acc'])}（加深至 12 层仍停滞于 74–75% 拐点）；逻辑回归 {kb(LR['bytes'])} 达 {pct(LR['acc'])}"),
    ("两大瓶颈：", "全局统计特征丢掉步态时序，且无法自适应新用户腰部佩戴倾角 → 引入 FM-TS 与 SLOT 突破前沿"),
], 16.0)

# 7 Pareto 前沿大跃升
s = prs.slides.add_slide(BLANK)
header(s, "Pareto 前沿大跃升：准确率 vs. 内存体积", "全部指标均在 9 位陌生测试者上实测 —— 体积缩百倍至千倍、精度反升近 10%", 7)
pic(s, "f2_acc_vs_size.png", 0.3, 1.42, w=7.5)
rows = [
    ("模型（9 位陌生人实测）", "内存", "Base", "SLOT"),
    ("4 层决策树（旧基线）", kb(DT4["bytes"]), pct(DT4["acc"]), "—"),
    ("逻辑回归（旧基线）", kb(LR["bytes"]), pct(LR["acc"]), "—"),
    ("Pico FlowTS-TF (INT2)", kb(FP["pico_tf_int2"]["bytes"]), pct(FP["pico_tf_int2"]["base_acc"]), pct(FP["pico_tf_int2"]["slot_align_acc"])),
    ("Pico FlowTS-TF (INT4)", kb(FP["pico_tf_int4"]["bytes"]), pct(FP["pico_tf_int4"]["base_acc"]), pct(FP["pico_tf_int4"]["slot_align_acc"])),
    ("Pico FlowTS-GDN (INT4)", kb(FP["pico_gdn_int4"]["bytes"]), pct(FP["pico_gdn_int4"]["base_acc"]), pct(FP["pico_gdn_int4"]["slot_stream_acc"])),
    ("Nano FlowTS-TF (INT4)", kb(FP["nano_tf_int4"]["bytes"]), pct(FP["nano_tf_int4"]["base_acc"]), pct(FP["nano_tf_int4"]["slot_stream_acc"])),
    ("Nano FlowTS-GDN (INT4)", kb(FP["nano_gdn_int4"]["bytes"]), pct(FP["nano_gdn_int4"]["base_acc"]), pct(FP["nano_gdn_int4"]["slot_stream_acc"])),
    ("Nano FlowTS-TF (FP32)", kb(FP["nano_tf_nofmts"]["bytes"]), pct(FP["nano_tf_nofmts"]["base_acc"]), pct(FP["nano_tf_nofmts"]["slot_stream_acc"])),
]
tbl = s.shapes.add_table(len(rows), 4, Inches(7.92), Inches(1.48), Inches(5.06), Inches(4.65)).table
for j, wd in enumerate([2.38, 0.88, 0.90, 0.90]): tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j); c.text = v; p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        hl = i in (4, 6, 8)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY if i == 0 else (RGBColor(0xF3, 0xE8, 0xFF) if i in (6, 8) else (RGBColor(0xEC, 0xFD, 0xF5) if i in (4, 5, 7) else (WHITE if i % 2 else LIGHT)))
        for f in [p.font] + [x.font for x in p.runs]:
            f.size = Pt(11.3); f.name = FONT; f.bold = (i == 0 or hl)
            f.color.rgb = WHITE if i == 0 else (PURPLE if i in (6, 8) else (TEAL if i in (4, 5, 7) else DARK))
tb(s, 7.92, 6.22, 5.06, 0.65, "184 B 达 89.6%（比 226 KB MLP 小 1230×）；460 B 流式达 90.0%；3.2 KB 破 90.8%！", 12.8, True, PURPLE)

# 8 核心突破 1：FM-TS 物理双分支 + 超微 Transformer & GDN
s = prs.slides.add_slide(BLANK)
header(s, "突破 1：FM-TS 物理双分支 + 超微 Transformer / GDN", "参考 Hu et al. FlowTS 趋势季节解耦与 Rectified Flow 流匹配，破解站姿掉点与上下楼", 8)
pic(s, "f8_seq_recall.png", 0.3, 1.48, w=7.55)
card(s, 8.0, 1.52, 4.95, 5.2, TINT, PURPLE)
bullets(s, 8.18, 1.68, 4.65, 4.95, [
    ("消融定位根因：", "初版 TF 站着召回仅 66.5%（低于 136 B 小树），因分类前 RMSNorm 抹平了直流重力偏置"),
    ("FlowTS 物理双分支：", "8 维重力 Trend 绕开 RMSNorm 直连输出；去趋势动态 Seasonal 送入超微 Transformer / GDN"),
    ("Seasonal FM-TS 流匹配：", "仅在动态分支用 Rectified Flow + t-power ODE 做流形扩增（零推理字节开销，验证集 +1.4%～2.4%）"),
    ("超微 GDN 流式优势：", "Gated DeltaNet 无需 KV Cache，仅需 64–128 B 恒定状态矩阵按步更新，下楼召回高达 98.3%"),
], 14.3)

# 9 核心突破 2：SLOT (Yang Hu et al., 2025) 测试时零标签适配
s = prs.slides.add_slide(BLANK)
header(s, "突破 2：SLOT（Hu et al., 2025）测试时零标签自适应", "冻结片上主干、缓存隐藏向量 h，仅用 48–64 B 偏置向量 δ 自动校准新用户佩戴倾角", 9)
pic(s, "f9_slot_ttt.png", 0.35, 1.48, w=7.45)
card(s, 7.98, 1.55, 4.95, 5.1, TINT, TEAL)
bullets(s, 8.16, 1.72, 4.65, 4.85, [
    ("源自 SLOT（arXiv:2505.12392）：", "不改主干权重、不做主干反向传播，仅在输出头前优化极轻量向量 δ：logits = head(h + δ)"),
    ("MEMS 物理意义：", "不同用户腰部佩戴倾角使重力特征整体偏移，δ 仅占 48–64 B 即可自动完成零标签倾角校准"),
    ("因果流式同样有效：", "严格按时间顺序仅用历史窗口在线更新 δ（零未来窥探），460 B 冲至 90.0%、3.2 KB 冲破 90.8%"),
    ("全字节档位普适涨点：", "110 B (+4.0%)、184 B (+2.1%)、206 B GDN (+1.8%)、460 B (+1.3%) 全线稳定提升"),
], 14.4)

# 10 误差分析
s = prs.slides.add_slide(BLANK)
header(s, "误差分析：算法把单加速度计推到了什么极限？", "460 B Nano FlowTS-TF (INT4) + SLOT 在 9 位陌生测试者上的真实混淆矩阵", 10)
pic(s, "f4_confusion_new.png", 0.5, 1.45, h=5.4)
card(s, 7.3, 1.62, 5.5, 4.95, LIGHT, CORAL)
bullets(s, 7.5, 1.78, 5.15, 4.7, [
    ("动态动作全面攻克：", "走路 96.6%、上楼 84.7%（GDN 达 86.8%）、下楼高达 99.5%，彻底解决最初决策树上下楼 45% 的痛点"),
    ("静态站姿大幅回升：", "FlowTS 双分支 + SLOT 把站着召回从初版 TF 的 66.5% 推升至 87.8%（+21.3%），坐着升至 76.6%（Pico 达 81.5%）"),
    ("物理上限清晰可见：", "剩余误差高度集中于坐着 ↔ 站着（两者静止重力向量几乎重合），说明已逼近单加速度计物理上限"),
    ("系统级终极解法：", "460 B 模型常开值守 → 识别到静态不确定时按需唤醒陀螺仪 / 气压计做 1 秒核验"),
], 14.5)

# 11 CS336 量化突破：PTQ vs STE QAT
s = prs.slides.add_slide(BLANK)
header(s, "压缩至极限字节：CS336 量化 PTQ vs. STE QAT", "830 参数 Nano FlowTS-TF 实测 —— QAT 拯救 INT2 崩塌超 53 个百分点", 11)
pic(s, "f5_quant.png", 0.35, 1.48, w=7.45)
card(s, 7.98, 1.62, 4.95, 4.85, TINT, BLUE)
bullets(s, 8.16, 1.78, 4.62, 4.6, [
    ("INT8 (860 B)：", f"PTQ 与 QAT 均几乎零掉点（{pct(PQ['int8']['ptq'])} / {pct(PQ['int8']['qat'])}），叠 SLOT 达 {pct(PQ['int8']['qat_slot'])}"),
    ("INT4 (460 B)：", f"PTQ 掉至 {pct(PQ['int4']['ptq'])}，STE QAT 拉回 {pct(PQ['int4']['qat'])}（反超 FP32！），叠 SLOT 达 {pct(PQ['int4']['qat_slot'])}"),
    ("INT2 (260 B) 惊天逆转：", f"直接 PTQ 崩塌至 {pct(PQ['int2']['ptq'])}；STE QAT 暴力救回 {pct(PQ['int2']['qat'])}（+53.7%），叠 SLOT 达 {pct(PQ['int2']['qat_slot'])}"),
    ("工程启示：", "和 CS336 大模型结论完全一致：低于 4-bit 必须引入量化感知训练（QAT）"),
], 14.8)

# 12 未来方向
s = prs.slides.add_slide(BLANK)
header(s, "开放挑战与未来方向", "人工智能研究者可以为智能 MEMS 传感器贡献什么", 12)
items = [
    (TEAL, "在线持续 SLOT", "将零标签 SLOT 扩展至日常持续佩戴场景，前 30 秒自动完成跨用户倾角与步态校准"),
    (GOLD, "抗传感器温漂", "利用轻量 SLOT 偏置向量跟踪温度变化与器件老化带来的长期漂移，实现算法侧自校准"),
    (PURPLE, "GDN 流式硬件协同", "将仅需 64–128 B 恒定状态的门控增量规则映射至超低功耗 ASIC 电路，实现全天候流式感知"),
    (BLUE, "100 B 级全定点部署", "把 INT4 / INT2 QAT 权重编译到真实微控制器与智能 IMU 上实测微瓦级功耗"),
]
for i, (col, a, b) in enumerate(items):
    y = 1.6 + i * 1.25
    card(s, 0.7, y, 11.9, 1.05, LIGHT, col)
    tb(s, 0.95, y + 0.2, 3.3, 0.7, a, 18.5, True, col)
    tb(s, 4.25, y + 0.22, 8.15, 0.7, b, 16.0, False, DARK)

# 13 总结与全面开源
s = prs.slides.add_slide(BLANK)
header(s, "总结与全面开源", "感谢各位老师同学，欢迎提问与复现！", 13)
for i, (col, t) in enumerate([
    (BLUE, "MEMS 加速度计在 AI 视角下即三通道时间序列；严格 17 训/4 验迭代、9 位陌生人终测零泄漏"),
    (PURPLE, "FM-TS（FlowTS）双分支 + 流匹配扩增 + 超微 TF/GDN（64–128 B 流式状态）攻克站姿与上下楼"),
    (TEAL, "SLOT（Hu et al., 2025）仅用 48–64 B 零标签校准佩戴倾角，流式/每用户全线稳定涨点"),
    (GOLD, "STE QAT 救回 INT2 崩塌 +53.7%；前沿推至 184 B (89.6%)、460 B (90.0%)、3.2 KB (90.8%)"),
]):
    y = 1.52 + i * 1.08
    card(s, 0.8, y, 11.7, 0.88, LIGHT, col)
    tb(s, 1.08, y + 0.22, 11.2, 0.52, t, 16.2, True, NAVY)
card(s, 0.8, 5.9, 11.7, 0.78, TINT, TEAL)
tb(s, 1.08, 6.1, 11.2, 0.45, "全面开源：全部 6 轮迭代代码、训练日志、权重与实验报告 → github.com/yanghu819/mems-tiny-ai", 14.8, True, TEAL)

for sl, txt in zip(prs.slides, ZH):
    notes(sl, txt)

prs.save(OUT)
prs.save(OUT_LEGACY)
print("SAVED FINAL PARETO PPTX:", OUT)

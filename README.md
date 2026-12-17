# AI Inside the MEMS Sensor: FM-TS (FlowTS), Super-Tiny Transformer/GDN, SLOT (2025) & STE QAT

> **EST4800 · Design and Fabrication of MEMS · Final Project (Westlake University)**  
> Author: **Yang HU (胡洋, 20251203376)** · Artificial Intelligence  
> Instructor: **Prof. Wei Wang** · December 18, 2026

本项目将 **FM-TS / FlowTS 趋势-季节流匹配（Hu et al.）**、**超微型时序模型（Super-Tiny Transformer & Super-Tiny Gated DeltaNet）**、**SLOT 测试时零标签优化（Hu et al., 2025, arXiv:2505.12392）** 与 **STE 量化感知训练（QAT）** 系统结合于真实智能手机 MEMS 三轴加速度计数据集（**UCI HAR**, Anguita et al., 2013），通过 **6 轮零泄漏迭代（17 人训 / 4 人验选型 → 21 人全量重训 / 9 位陌生人终测）** 大幅外推了 **精度 vs. 内存字节数 Pareto 前沿**。

本仓库**完全开源**了全部 6 轮迭代脚本、真实训练与评测日志、训练权重、高清中文图表与 13 页全中文汇报 PPT。

![13-Slide Presentation Overview](slides/sheet.png)

---

## 终极 Pareto 前沿（9 位未见过的陌生测试者，2,947 段单加速度计波形，零测试泄漏）

| 模型（均仅使用单加速度计 `x, y, z`） | 参数量 / 流式状态 | 权重存储 | Base 准确率 | 因果流式 SLOT | 每用户无标签 SLOT | 关键突破 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 4 层决策树（旧基线） | 17 nodes | 136 B | 74.1% | — | — | 零乘法；动静 0% 混淆 |
| 逻辑回归（旧基线） | 150 params | 600 B | 80.2% | — | — | 手工 24 特征线性上限 |
| 原始信号 MLP（旧基线） | 57,926 params | 226.3 KB | 80.6% | — | — | 展平波形，丢失时序 |
| 初版 Super-Tiny TF (INT8) | 2,598 params | 2.6 KB | 85.7% | — | — | RMSNorm 抹平重力，站姿仅 66.5% |
| **Pico FlowTS-TF `d=4` (QAT INT2)** | 314 params | **110 B** | **80.7%** | — | **84.8%** | **比 136 B 树更小却高 +10.6%** |
| **Pico FlowTS-TF `d=4` (QAT INT4)** | 314 params | **184 B** | **87.5%** | **88.6%** | **89.6%** | **比 226 KB MLP 小 1,230× 且高 +9.0%** |
| **Pico FlowTS-GDN `d=4` (QAT INT4)** | 352 params / **64 B 状态** | **206 B** | **87.2%** | **89.0%** | **88.4%** | **O(1) 恒定流式状态，无 KV Cache** |
| **Nano FlowTS-TF `d=8` (QAT INT4)** | 830 params | **460 B** | **88.7%** | **90.0%** | **89.9%** | **比 600 B 逻辑回归更小却高 +9.8%**；下楼 99.5% |
| **Nano FlowTS-GDN `d=8` (QAT INT4)** | 954 params / **128 B 状态** | **528 B** | **88.8%** | **89.7%** | **89.7%** | **O(1) 流式状态**；上楼 86.8%、下楼 98.3% |
| **Nano FlowTS-TF `d=8` (FP32)** | 830 params | **3.2 KB** | **88.9%** | **90.8%** | **90.6%** | **单加速度计冲破 90.8%** |

### PTQ vs. STE QAT 对比（Nano FlowTS-TF `d=8`, 830 params）

| 位宽 | 存储占用 | 训练后量化 (PTQ) | 量化感知训练 (STE QAT) | STE QAT + SLOT |
| --- | :---: | :---: | :---: | :---: |
| FP32 | 3.2 KB | 88.36% | 88.36% | 89.51% |
| INT8 | 860 B | 88.39% | 88.02% | 89.48% |
| **INT4** | **460 B** | 85.88% | **88.67%** (+2.79%) | **89.89%** (流式 **89.99%**) |
| **INT2** | **260 B** | 27.32% *(崩塌)* | **81.00% (+53.68% 拯救!)** | **84.36%** |

---

## 6 轮严谨迭代日志总览（全部在 `logs/` 公开可查）

1. **Round 1 (`fmts_lab.py`)**：搭建 FM-TS Rectified Flow 生成器（17 训 / 4 验），发现 6 通道直接拼进 `RMSNorm` 反而过拟合。
2. **Round 2 (`fmts_iter2.py`)**：首次接入 **SLOT（Hu et al., 2025）**，全部 6 组模型 100% 稳定正增益（最高 `+1.40%`）。
3. **Round 3–4 (`fmts_iter3.py`, `fmts_iter4.py`)**：验证权重共享 Flow-ODE 与趋势保留 Seasonal FM-TS，定位单加速度计初版 TF 站姿掉点（`66.5%`）根因在于 `RMSNorm` 抹平直流重力。
4. **Round 5 (`fmts_iter5.py`)**：提出 **FlowTS 物理双分支**（8 维重力 Trend 绕开 RMSNorm + 去趋势 Seasonal 送入超微 TF/GDN）+ **Seasonal FM-TS 流匹配扩增** + **SLOT**，4 位陌生验证者从 `88% → 94.7%`！
5. **Round 6 (`fmts_iter6_qat.py`)**：探索 `Pico d=4`（110–206 B）与 **STE QAT（INT8/INT4/INT2）**，验证集 `Nano TF 460 B INT4 + SLOT` 达 `95.89%`。
6. **Final Benchmark (`run_fmts_pareto.py`)**：锁定最佳配方在全部 21 位训练者重训，在 9 位未见过的陌生测试者上一次性无泄漏出分，完整日志见 `logs/fmts_pareto_final.log`。

---

## 一键复现

```bash
# 1. 下载 UCI HAR 公开数据集 (~58 MB)
mkdir -p data
curl -L -o data/har.zip "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
unzip -q data/har.zip -d data/

# 2. 复现传统基线 (DT / LR / MLP / RF)
uv run --with numpy --with matplotlib --with scikit-learn python3 run_har.py | tee logs/classical_models.log

# 3. 复现初版 Super-Tiny Transformer & GDN
uv run --with torch --with numpy --with scikit-learn python3 run_tiny_seq.py

# 4. 复现最终 FM-TS + FlowTS 双分支 + STE QAT + SLOT Pareto 总评测
uv run --with torch --with numpy --with scikit-learn python3 run_fmts_pareto.py

# 5. 重新生成全部中文图表与 13 页全中文 PPT
uv run --with numpy --with matplotlib python3 make_diagrams.py
uv run --with numpy --with matplotlib python3 make_all_figs.py
uv run --with python-pptx python3 build_pptx.py
```

---

## 参考文献

1. **Hu, Y., Wang, X., Ding, Z., Wu, L., Zhang, H., Li, S. Z., et al.** *FlowTS (FM-TS): Time Series Generation via Rectified Flow*.
2. **Hu, Y., Zhang, X., Fang, X., Chen, Z., Wang, X., Zhang, H., & Qi, G.** *SLOT: Sample-specific Language Model Optimization at Test-time*. arXiv:2505.12392, May 2025.
3. **Yang, S., Kautz, J., & Hatamizadeh, A.** *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025.
4. **Anguita, D. et al.** *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN 2013 (UCI HAR Dataset).

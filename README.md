# AI Inside the MEMS Sensor: Tiny ML, Super-Tiny Transformer & Super-Tiny Gated DeltaNet (GDN)

> **EST4800 · Design and Fabrication of MEMS · Final Project (Westlake University)**  
> Author: **Yang HU (胡洋, 20251203376)** · Artificial Intelligence  
> Instructor: **Prof. Wei Wang** · December 18, 2026

本项目将**微型机器学习（TinyML）**与**超微型时序神经网络（Super-Tiny Transformer & Super-Tiny Gated DeltaNet）**系统评测于真实智能手机 MEMS 三轴加速度计公开数据集（**UCI HAR**, Anguita et al., 2013），回答一个核心问题：

> **一个体积小到几百字节～几 KB 的极小模型，能否在仅用单加速度计的条件下准确识别人体日常动作？**

本仓库**完全开源**了全部实验代码、真实运行日志、训练权重、可视化图表与 13 页全中文汇报 PPT。

![13-Slide Presentation Overview](slides/sheet.png)

---

## 核心实验结果（全部在 9 位陌生测试者上实测，严格按人划分无泄漏）

数据：UCI HAR **单加速度计三轴**（`total_acc_x/y/z`），`128` 采样点 @ `50 Hz`（`2.56 s`），`21` 人训练（`7,352` 段）/ `9` 位未见过的新用户测试（`2,947` 段），6 类日常动作（走路、上楼、下楼、坐着、站着、躺着）。

| 模型 | 参数量 / 结构 | 测试准确率 (Unseen 9 Users) | Macro F1 | 理论权重存储 | 关键特点 |
| --- | --- | :---: | :---: | :---: | --- |
| **DecisionTree (depth=4)** | 17 nodes, 24 cheap features | **74.14%** | 73.88% | **136 B** | 零乘法纯比较；**动静区分 0% 误判**，躺着 100% |
| **Logistic Regression** | 150 params, 24 features | **80.22%** | 80.03% | **600 B** | 追平 226 KB 原始信号 MLP |
| **Small MLP (24 feat.)** | 998 params (24→32→6) | 78.08% | 77.85% | 3.9 KB | 手工统计特征上限 |
| **Raw-Signal MLP** | 57,926 params (384→128→64) | 80.56% | 80.68% | 226.3 KB | 展平波形，丢失时序 |
| **Random Forest (200 trees)** | 394,686 params | 77.88% | 77.61% | 1027.8 KB | 体积大且收益有限 |
| **Super-Tiny Transformer (FP32)** | **2,598 params** (1L, d=16, 2H, RoPE) | **85.41%** | **85.38%** | 10.1 KB | 直接建模 16 个时序块；上楼召回 `45% → 84.1%` |
| **Super-Tiny Transformer (INT8)** | PTQ 8-bit | **85.68%** | **85.63%** | **2.6 KB** | 比 226 KB MLP **小 87× 且高 +5.1%** |
| **Super-Tiny GDN (FP32)** | **2,986 params** (1L, d=16, 2H, Gated DeltaNet) | **84.80%** | **84.78%** | 11.7 KB | **O(1) 流式恒定状态仅 512 B（无 KV Cache）**；下楼 95.5% |
| **Super-Tiny GDN (INT8)** | PTQ 8-bit | **84.70%** | **84.67%** | **3.0 KB** | 4× 压缩几乎零掉点 |
| **Super-Tiny GDN (INT4)** | PTQ 4-bit | **83.47%** | **83.41%** | **1.6 KB** | **4-bit 抗量化极强**（领先 INT4 Transformer +5.2%） |

### 训练后量化（PTQ）对比汇总

| 模型 | FP32 | INT8 | INT4 | INT2 |
| --- | :---: | :---: | :---: | :---: |
| Raw-Signal MLP (226.3 KB) | 80.56% | 80.62% (56.6 KB) | 78.08% (28.3 KB) | 25.52% (14.1 KB) |
| Super-Tiny Transformer (10.1 KB) | 85.41% | **85.68%** (2.6 KB) | 78.28% (1.4 KB) | 33.25% (0.8 KB) |
| Super-Tiny GDN (11.7 KB) | 84.80% | **84.70%** (3.0 KB) | **83.47%** (1.6 KB) | 34.98% (0.9 KB) |

---

## 仓库目录结构

```text
.
├── run_har.py                                      # 传统微型模型 (DT/LR/MLP/RF) + 树深度扫描 + MLP 量化
├── run_tiny_seq.py                                 # Super-Tiny Transformer (RoPE) & Super-Tiny GDN (Gated DeltaNet) + PTQ
├── make_diagrams.py                                # MEMS 原理与片上流水线示意图生成
├── make_all_figs.py                                # 论文级中文对比图表生成
├── build_pptx.py                                   # 13 页全中文汇报 PPT 自动构建脚本
├── render_slides.py                                # PPTX -> 高清 PNG 预览渲染器
├── script_zh.py                                    # 逐页中文口语讲稿（与 PPT 备注同步）
├── results.json                                    # 全部实测原始指标 JSON（PPT 由此自动读取）
├── logs/
│   ├── classical_models.log                        # 经典模型与树深度曲线完整运行日志
│   └── tiny_seq.log                                # Super-Tiny Transformer & GDN 完整逐轮训练与量化日志
├── checkpoints/
│   ├── super_tiny_transformer.pt                   # 训练好的 Super-Tiny Transformer 权重 (2,598 params)
│   └── super_tiny_gdn.pt                           # 训练好的 Super-Tiny GDN 权重 (2,986 params)
├── figs/                                           # 全部 9 张高清中文实验图表
├── 20251203376_EST4800_AI_in_MEMS_Sensor_中文版.pptx  # 13 页全中文汇报 PPT
└── 20251203376_MEMS_AI_中文讲稿与QA.md                # 中文口语讲稿与 Q&A 速查表
```

---

## 一键复现

```bash
# 1. 下载并解压 UCI HAR 公开数据集 (~58 MB)
mkdir -p data
curl -L -o data/har.zip "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
unzip -q data/har.zip -d data/

# 2. 复现经典微型模型 + 树深度曲线 + MLP 量化 (~2 秒)
uv run --with numpy --with matplotlib --with scikit-learn python3 run_har.py | tee logs/classical_models.log

# 3. 复现 Super-Tiny Transformer & Super-Tiny GDN 训练与 PTQ 量化 (~2-3 分钟 CPU)
uv run --with torch --with numpy --with scikit-learn python3 run_tiny_seq.py

# 4. 重新生成全部中文图表与 13 页中文 PPT
uv run --with numpy --with matplotlib python3 make_diagrams.py
uv run --with numpy --with matplotlib python3 make_all_figs.py
uv run --with python-pptx python3 build_pptx.py
```

---

## 参考文献

1. Anguita, D. et al. *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN 2013 (UCI HAR Dataset).
2. Yang, S., Kautz, J., & Hatamizadeh, A. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025.
3. STMicroelectronics. *LSM6DSOX: Always-on 3D accelerometer and 3D gyroscope with Machine Learning Core*.

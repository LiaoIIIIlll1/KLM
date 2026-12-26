# KLM (Kinematic Language Model)

[![CI & Benchmarks](https://github.com/LiaoIIIIlll1/KLM/actions/workflows/ci.yml/badge.svg)](https://github.com/LiaoIIIIlll1/KLM/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**KLM** 是一个将 **文字/语义生成** 与 **3D 物理空间推演** 统一为连续空间动力学轨迹预测的轻量级 PyTorch 架构。

它试图用结构性设计正面解决小参数模型的四大经典难题：

1. **高频虚词锯齿震荡** $\to$ **3D 正交解耦 + Multi-Token Patch**：实义内容/3D 空间坐标走主轨迹子空间（`d_sem`），虚词与语法修饰走独立正交轴（`d_syn`）；按 $K=4$ 打包短语块后进一步吸收词间抖动并带来 $K^2 = 16\times$ 注意力算力压缩。
2. **碰撞与逻辑转折模糊** $\to$ **广义 Householder 反射冲量算子**：偏差注意力输出碰撞/转折开关 $g_t \in [0, 1]$ 与单位法线 $n_t$，执行 $v_{\text{ref}} = v - (1+r)(v \cdot n)n$，单步干净拐弯且精确守恒切向动量（$r=1$ 时精确保范）。
3. **自回归滚雪球漂移** $\to$ **子步辛积分 + 流形吸附**：`KLM3DBlock` v3 引入子步辛积分（$\Delta t = 1/L$）消除多轮循环速度过冲，3D 物理采用相空间辛积分与量纲无关 TOI 反射，文本端配合流形吸附清零单步误差。
4. **长尾死事实容量上限** $\to$ **3D 外部语义星图（Octree3DStarMap）**：权重 **0% 硬背冷门事实**，100% 学习动力学与 3D 寻路；冷门知识交由可无限扩容、支持零重训练实时热更新的外部 3D 八叉树星图。

## 核心实测总览（KLM v0.3.0）

| 阶段 | 任务与对比基准 | 参数对比（KLM vs Baseline） | 核心结果 |
| :--- | :--- | :--- | :--- |
| **Stage 1 (v4.1)** | 3D 重力 + 5 面墙体碰撞 1,000 步自回归推演 | `2,756` vs `2,870` (MLP) | 20/120/1000 步 MSE 全面胜出（`0.038/0.259/1.496` vs `0.322/1.451/1.793`）；穿模 `0.00%`；门控脉冲比 **`23.5×`**（`0.038` vs `0.889`）；端到端学出全部 5 面法线 |
| **Stage 2A (v3)** | TinyShakespeare 单 Token 离散文本建模 | `81,473` vs `80,240` (TF) | PPL 从旧版 `92.76` 大幅优化至 **`72.88`**（vs TF `60.53`），定位单 Token 离散跳变边界 |
| **Stage 2B (v2)** | TinyShakespeare 24 维连续语义流形轨迹 | `9,913` vs `11,496` (TF) | 更少参数**全维度反超** Transformer：1 步 `0.6025` vs `0.5550`，8 步 `0.1577` vs `0.1510`，16 步 `0.1172` vs `0.1027`；门控零惩罚自发稀疏 **`0.117`** |
| **Stage 2C (v2.1)** | Multi-Token Patch（$K=4$：并行 MTP & 分层局部因果） | M1: `64.9k` vs `71.1k`<br>M2: `84.9k` vs `86.9k` | M1 以少 9% 参数打平 `ParallelPatchTF`（`99.47` vs `98.36`）；M2 PPL 从 `84.23` 降至 **`65.56`**；$T=512$ 前向吞吐达单 Token TF 的 **`3.13×`（分层）/ `4.04×`（并行）** |
| **Stage 3 (v1.1)** | 连续演化 + 外部 3D 八叉树星图端到端闭环 | 3A: `11.1k` vs `10.6k`<br>3B: `3.03k` vs `3.01k` | 3A 未见场景 1 步余弦 `0.6060` vs `0.4789`、纯 3D 召回 `2.2×`；3B 在 `100→10,000` 冷门事实扩容中以 **0 新增参数**保持 **`100.0%`** Top-5 命中（同参 MLP 从 `97%` 崩塌至 `14%`）；3C 在 10,000 节点下剪枝 **`99.6%`** |

## 仓库结构

```text
KLM/
├── .github/
│   ├── workflows/ci.yml                 # Lint/Test 快速门禁 + Stage 1–3 全套基准 CI
│   ├── PULL_REQUEST_TEMPLATE.md         # 标准 PR 检查清单模板
│   └── ISSUE_TEMPLATE/                  # Bug 报告与实验提案模板
├── klm/
│   ├── __init__.py                      # 统一导出所有核心模块与版本号
│   ├── py.typed                         # PEP 561 类型注解包标记
│   ├── config.py                        # KLMConfig 与 PatchKLMConfig 配置类
│   ├── block.py                         # KLM3DBlock v3（子步辛积分 + 块内因果误差 + 残差适配 + Householder 反射）
│   ├── model.py                         # MinimalKLM3D、KLMLatentTrajectory 与相空间 KLM3DPhysics v4
│   ├── patch.py                         # PatchKLMBackbone、ParallelPatchKLM 与 HierarchicalPatchKLM
│   ├── starmap_model.py                 # KLMUnifiedStarMap（连续轨迹导航 + 3D 星图对齐检索）
│   ├── losses.py                        # KLMTextLoss（尺度不变 Boosting/正交）与解耦 KLMPhysicsLoss
│   └── octree_starmap.py                # Octree3DStarMap（精确 kNN、实时热更新与剪枝遥测）
├── experiments/
│   ├── stage1_physics_3d.py             # 阶段 1：3D 物理 1,000 步碰撞反弹与法线自发现
│   ├── stage2_text_tiny.py              # 阶段 2A：单 Token 离散文本基准对比
│   ├── stage2b_latent_trajectory.py     # 阶段 2B：24 维连续语义流形 1–16 步外推反超验证
│   ├── stage2c_multitoken_klm.py        # 阶段 2C：K=4 多 Token 并行/分层解码与长序列吞吐基准
│   └── stage3_unified_starmap.py        # 阶段 3：连续演化 + 外部 3D 八叉树星图万级事实扩容闭环
├── docs/
│   ├── KLM_Architecture_Design.md       # KLM 3D 动力学架构设计文档
│   ├── Stage1_Physics_Results.md        # Stage 1（v1–v4.1）实验报告
│   ├── Stage2_Text_and_Latent_Results.md # Stage 2A / 2B / 2C 实验报告
│   └── Stage3_Unified_StarMap_Results.md # Stage 3 端到端星图闭环实验报告
├── tests/
│   └── test_klm.py                      # 8 项严格单元测试（因果零泄露、Householder 守恒、辛积分、Octree、StarMap）
├── pyproject.toml                       # PEP 621 打包、pytest 与 ruff 规范配置
├── .editorconfig                        # 跨平台统一缩进与换行规范
├── CONTRIBUTING.md                      # 贡献指南与科研实验公平性规范
├── CHANGELOG.md                         # Keep a Changelog 版本变更日志
├── CITATION.cff                         # GitHub 原生学术引用元数据
├── CODE_OF_CONDUCT.md                   # 社区行为准则
└── SECURITY.md                          # 安全漏洞披露规范
```

## 快速开始

### 1. 安装（支持标准可编辑安装）

```bash
# 完整安装（含绘图与开发测试工具）
pip install -e ".[plot,dev]"

# 或仅安装核心运行依赖
pip install -r requirements.txt
```

### 2. 代码规范检查与单元测试

```bash
# 静态规范检查（Ruff）与工作流 YAML 校验
ruff check klm experiments tests
python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"

# 运行全部 8 项单元测试
pytest -v
```

### 3. 运行全阶段基准实验

```bash
# 阶段 1：3D 自由落体与 5 面墙体碰撞反弹（1,000 步）
python experiments/stage1_physics_3d.py --epochs 100 --rollout-steps 1000

# 阶段 2A：单 Token 离散文本基准（MinimalKLM3D v3 vs TinyTransformer）
python experiments/stage2_text_tiny.py --steps 250

# 阶段 2B：24 维连续语义流形轨迹（KLMLatentTrajectory vs Transformer）
python experiments/stage2b_latent_trajectory.py --steps 200

# 阶段 2C：Multi-Token Patch KLM（K=4 并行/分层模式 + T=48..512 长序列吞吐）
python experiments/stage2c_multitoken_klm.py --steps 250

# 阶段 3：连续演化 + 外部 3D 八叉树星图（真实场景检索 + 万级事实零参数扩容 + 热更新）
python experiments/stage3_unified_starmap.py --steps 200
```

## 贡献与引用

- 参与开发与提交新实验请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（包含严格因果零泄露、参数 1:1 对齐与无验证集泄漏规范）。
- 版本演进记录见 [CHANGELOG.md](CHANGELOG.md)，安全问题反馈见 [SECURITY.md](SECURITY.md)。
- 学术或项目引用可直接点击 GitHub 右侧 **Cite this repository**（基于 [CITATION.cff](CITATION.cff)）。

## License

MIT License — 详见 [LICENSE](LICENSE)。

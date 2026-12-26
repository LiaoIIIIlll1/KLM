# KLM Stage 2 实验结果报告：单 Token 跃升、连续流形惊奇门控与 FiLM Multi-Token 突破

<p align="right">
  <a href="en/Stage2_Text_and_Latent_Results.md">English</a> | <strong>简体中文</strong>
</p>

**实验目标**：在真实、非重复的 TinyShakespeare 语料与严格时间切分的未见验证集上，系统检验 KLM v0.4.0 在三个递进抽象层级上的泛化精度、因果惊奇门控与长序列/增量缓存扩展性（KLM 与 Transformer 基线均统一采用公平 `1/sqrt(d)` 词表初始化）：

- **Stage 2A（离散单 Token）**：`MinimalKLM3D` v4 vs `TinyTransformer`（~80k 参数）
- **Stage 2B（24 维连续语义流形）**：`KLMLatentTrajectory` v4 vs `TransformerLatentBaseline`（~10k 参数）
- **Stage 2C（$K=4$ FiLM Multi-Token Patch）**：`ParallelPatchKLM` / `HierarchicalPatchKLM` v4 vs `ParallelPatchTF` / `SingleTokenTF`（~65k–87k 参数）

---

## 1. Stage 2A：离散单 Token 文本基准（TinyShakespeare，512 词表）

- **数据与切分**：TinyShakespeare 前 120,000 词（词 + 标点分词，Top-512 词表，`<unk>` 占比 `20.4%`），严格前 90% 训练 / 后 10% 未见验证。

| 版本 | 关键改动 | KLM / TF 参数量 | KLM val_CE (PPL) | TF val_CE (PPL) | 门控均值 $g_t$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| v2.0 | 词级 TinyShakespeare，`w_gate_sparse=0.04` | 73,142 / 80,240 | 4.4672 (87.11) | 4.1288 (62.10) | 0.021（过压） |
| v2.1 | 尺度不变余弦惯性/单位球面平滑，`w_gate_sparse=0.002` | 77,878 / 80,240 | 4.4899 (89.11) | 4.1658 (64.44) | 0.237 |
| v2.3 | 缩放距离头 + `vocab_bias` + 句法位置编码（存在 3-loop 重复积分） | 80,350 / 80,240 | 4.5300 (92.76) | 4.1522 (63.57) | 0.951（饱和） |
| v3 | `KLM3DBlock` v3（$\Delta t=1/L$ 子步积分 + 块内因果误差 + 速度阻尼）+ 残差读出 | 81,473 / 80,240 | 4.2888 (72.88) | 4.1032 (60.53) | 0.908（实词 < 虚词 < 转折） |
| **v4（当前）** | **`KLM3DBlock` v4（`CausalSDPA` + 因果惊奇门控 + KV-Cache）+ 公平 `1/sqrt(d)` 初始化** | **81,475 / 80,240** | **4.0227 (55.85)** | **3.9930 (54.22)** | **0.102（彻底脱饱和，稀疏惯性巡航）** |

**Stage 2A 结论**：引入 `1/sqrt(rank)` 嵌入尺度与 `KLM3DBlock` v4 后，单 Token `MinimalKLM3D` 验证 PPL 从 `72.88` 暴降 **-17.03** 至 **`55.85`**；即便同步为 `TinyTransformer` 补齐公平的 `1/sqrt(d)` 初始化（使 TF 从 `60.53` 强化至 `54.22`），两者的差距依然从 `+12.35` PPL 大幅收窄至 **`+1.63` PPL**，且反射门控彻底脱离 `0.908` 饱和区、稳定在健康稀疏的 **`0.102`**。

---

## 2. Stage 2B：24 维连续语义流形轨迹（TinyShakespeare 未见场景）

将 TinyShakespeare 切分为 16 词语义块（步长 8；训练 15,399 块 / 未见验证 2,099 块），严格仅在训练集上拟合 TF-IDF + SVD 投影至 24 维单位球面（零验证集泄漏）。

| 评估指标（严格未见验证场景） | KLMLatent v2（旧版）<br>`9,866` 参数 | KLMLatent v3<br>`9,913` 参数 | **KLMLatent v4（当前）**<br>**`9,915` 核心参数** | TransformerLatent<br>`11,496` 参数 | Copy-Last 基线 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Step 40 · 1 步余弦相似度 | 0.5726 | 0.6000 | **0.5992** (gate=0.104) | 0.5471 | — |
| Step 120 · 1 步余弦相似度 | 0.5805 | 0.6008 | **0.6008** (gate=0.142) | 0.5549 | — |
| Step 200 · 1 步余弦相似度 | 0.5854 | 0.6025 | **0.6025** (gate=0.162) | 0.5573 | — |
| **8 步自回归外推（cos / MSE）** | 0.1271 / 0.07274 | 0.1577 / 0.07019 | **0.1581 / 0.07016** | 0.1479 / 0.07101 | 0.1291 |
| **16 步自回归外推（cos / MSE）** | 0.0964 / 0.07530 | 0.1172 / 0.07357 | **0.1176 / 0.07354** | 0.1037 / 0.07470 | 0.0798 |
| **门控转折选择性（Smooth / Sharp Turn，零惩罚）** | — | 0.118 / 0.115（无区分） | **0.148 / 0.182（`+23%` 显著抬升）** | — | — |

**Stage 2B 结论**：在保持 **少 14% 参数（`9,915` vs `11,496`）全面反超 Transformer（1/8/16 步均创历史最佳：`0.6025 / 0.1581 / 0.1176`）** 的同时，v4 仅增加 **2 个标量参数**的严格因果惊奇门控通道（$s_t = 1 - \cos(p_{\text{obs}}[t], \hat{p}[t-1])$），在零监督、零稀疏惩罚条件下成功让语义急转场景的反射门控比平滑延续高出 **`+23%`**（`0.182` vs `0.148`），一举补齐 v3 唯一短板。

---

## 3. Stage 2C：Multi-Token Patch KLM（$K=4$ FiLM 短语块）

把连续 $K=4$ 个词打包为短语级运动学块，使主干序列长度压缩 $4\times$、全局注意力开销降至原来的 $1/16$。v4 为局部解码器引入 **FiLM 上下文调制（`ctx_film`）+ `CausalSDPA` + 增量 KV-Cache**，并在两条路线上执行严格参数对齐：
- **Mode 1（Parallel MTP）**：`ParallelPatchKLM`（`64,980` 参数） vs `ParallelPatchTransformer`（`71,089` 参数）
- **Mode 2（FiLM Hierarchical Local-AR）**：`HierarchicalPatchKLM`（**`86,883` 参数**） vs `SingleTokenTransformer`（**`86,884` 参数**，严格 1:1 对齐至 1 参数误差内）

### 3.1 泛化 PPL 与生成延迟对比

| 模型 | 参数量 | Step 250 未见验证 PPL | 相对 v0.3.0 提升 | 64-Token KV-Cache 生成耗时 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `ParallelPatchKLM` (v4, Mode 1) | **64,980** | **96.27** | `99.47 -> 96.27` (-3.20) | **47.8 ms** (~1,339 tok/s) | 少 9% 参数，门控健康激活 `g=0.48` |
| `ParallelPatchTransformer` (Mode 1) | 71,089 | 93.96 | — | — | 同任务公平初始化并行 4 词 TF |
| `HierarchicalPatchKLM` (v4, Mode 2) | **86,883** | **56.37** | `65.56 -> 56.37` (**-9.19**) | **90.8 ms**（旧版无缓存 `113.1 ms`） | FiLM 局部解码器，距公平 1T-TF 仅差 `1.60` PPL，门控恢复 `g=0.09` |
| `SingleTokenTransformer` (Mode 2) | 86,884 | 54.77 | — | — | 公平初始化全长度 $O(T^2)$ 注意力基线 |

### 3.2 长序列前向吞吐扩展性实测（CPU，tokens / sec）

| 上下文长度 $T$ | `ParallelPatchKLM` ($K=4$) | `HierarchicalPatchKLM` ($K=4$) | `SingleTokenTransformer` | KLM 相对单 Token TF 加速比 |
| :---: | :---: | :---: | :---: | :---: |
| $T = 48$ | 47,473 tok/s | 31,636 tok/s | 125,321 tok/s | 0.38× / 0.25×（短序列以 Python 调度为主） |
| $T = 128$ | 119,742 tok/s | 91,157 tok/s | 191,227 tok/s | 0.63× / 0.48× |
| $T = 256$ | **193,913 tok/s** | 124,381 tok/s | 172,087 tok/s | **1.13×** / 0.72×（并行模式率先反超） |
| **$T = 512$** | **255,667 tok/s** | **236,952 tok/s** | 78,875 tok/s | **`3.24×`（并行）/ `3.00×`（分层）** |

**Stage 2C 核心结论**：升级 FiLM 调制与 `CausalSDPA` 后，`HierarchicalPatchKLM` v4 验证 PPL 再降 **-9.19** 至 **`56.37`**（几乎追平同等参数量的公平初始化单 Token Transformer `54.77`），同时在 $T=512$ 保持 **`3.00×`–`3.24×`** 长序列吞吐优势，并实现经单元测试 `< 1e-5` 精确验证的增量 KV-Cache 自回归生成。
# KLM Stage 2 实验结果报告：单 Token 诊断、连续流形全维度反超与 Multi-Token Patch 突破

<p align="right">
  <a href="en/Stage2_Text_and_Latent_Results.md">English</a> | <strong>简体中文</strong>
</p>

**实验目标**：在真实、非重复的 TinyShakespeare 语料与严格时间切分的未见验证集上，系统检验 KLM 在三个递进抽象层级上的泛化精度、门控动力学与计算扩展性：

- **Stage 2A（离散单 Token）**：`MinimalKLM3D` v3 vs `TinyTransformer`（~80k 参数）
- **Stage 2B（24 维连续语义流形）**：`KLMLatentTrajectory` v3 vs `TransformerLatentBaseline`（~10k 参数）
- **Stage 2C（$K=4$ Multi-Token Patch）**：`ParallelPatchKLM` / `HierarchicalPatchKLM` vs `ParallelPatchTF` / `SingleTokenTF`（~65k–87k 参数）

---

## 1. Stage 2A：离散单 Token 文本基准（TinyShakespeare，512 词表）

- **数据与切分**：TinyShakespeare 前 120,000 词（词 + 标点分词，Top-512 词表，`<unk>` 占比 `20.4%`），严格前 90% 训练 / 后 10% 未见验证。

| 版本 | 关键改动 | KLM / TF 参数量 | KLM val_CE (PPL) | TF val_CE (PPL) | 门控均值 $g_t$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| v2.0 | 词级 TinyShakespeare，`w_gate_sparse=0.04` | 73,142 / 80,240 | 4.4672 (87.11) | 4.1288 (62.10) | 0.021（过压） |
| v2.1 | 尺度不变余弦惯性/单位球面平滑，`w_gate_sparse=0.002` | 77,878 / 80,240 | 4.4899 (89.11) | 4.1658 (64.44) | 0.237 |
| v2.3 | 缩放距离头 + `vocab_bias` + 句法位置编码（存在 3-loop 重复积分） | 80,350 / 80,240 | 4.5300 (92.76) | 4.1522 (63.57) | 0.951（饱和） |
| **v3（最终版）** | **`KLM3DBlock` v3（$\Delta t=1/L$ 子步积分 + 块内因果误差 + `q_state+corr_feat` 残差 + 速度阻尼）+ 残差读出映射** | **81,473 / 80,240** | **4.2888 (72.88)** | **4.1032 (60.53)** | **0.908**（实词 `0.871` < 虚词 `0.918` < 转折 `0.961`） |

**Stage 2A 结论**：修复 `KLM3DBlock` v3 后单 Token PPL 从 `92.76` 大降 **-19.88** 至 **`72.88`**，且门控首次出现与词性一致的单调排序（实词 `0.871` < 虚词 `0.918` < 转折标点 `0.961`）；同时仍清晰印证了单 Token 离散跳变对连续动量归纳偏置的天然逆风——这直接引出 Stage 2B 与 Stage 2C。

---

## 2. Stage 2B：24 维连续语义流形轨迹（TinyShakespeare 未见场景）

将 TinyShakespeare 切分为 16 词语义块（步长 8；训练 15,399 块 / 未见验证 2,099 块），严格仅在训练集上拟合 TF-IDF + SVD 投影至 24 维单位球面（零验证集泄漏）。

| 评估指标（严格未见验证场景） | KLMLatent v2（旧版）<br>`9,866` 参数 | **KLMLatent v3（最终版）**<br>**`9,913` 核心参数** | TransformerLatent<br>`11,496` 参数 | Copy-Last 基线 |
| :--- | :---: | :---: | :---: | :---: |
| Step 40 · 1 步余弦相似度 | 0.5726 | **0.6000** (gate=0.102) | 0.5433 | — |
| Step 120 · 1 步余弦相似度 | 0.5805 | **0.6008** (gate=0.117) | 0.5530 | — |
| Step 200 · 1 步余弦相似度 | 0.5854 | **0.6025** (gate=0.117) | 0.5550 | — |
| **8 步自回归外推（cos / MSE）** | 0.1271 / 0.07274 | **0.1577 / 0.07019** | 0.1510 / 0.07075 | 0.1291 |
| **16 步自回归外推（cos / MSE）** | 0.0964 / 0.07530 | **0.1172 / 0.07357** | 0.1027 / 0.07477 | 0.0798 |
| 反射门控 $g_t$（零正则惩罚） | 0.151 | **0.117** | — | — |

**Stage 2B 结论**：升级 `KLM3DBlock` v3 消除双轮过冲后，旧版第 2–5 步外推 V 型骤降彻底消失。`KLMLatentTrajectory` 以 **少 14% 的参数量（`9,913` vs `11,496`）** 在 **1 步（`+0.0475`）、8 步（`+0.0067`）和 16 步（`+0.0145`）全部外推尺度上全面反超 Transformer**，且无任何门控惩罚下自发稀疏至 `0.117`（~88% 推进由平滑惯性完成）。

---

## 3. Stage 2C：Multi-Token Patch KLM（$K=4$ 短语块）

把连续 $K=4$ 个词打包为短语级运动学块，使主干序列长度压缩 $4\times$、全局注意力开销降至原来的 $1/16$。同步测试两条路线：
- **Mode 1（Parallel MTP）**：`ParallelPatchKLM`（`64,977` 参数） vs `ParallelPatchTransformer`（`71,088` 参数）
- **Mode 2（Hierarchical Local-AR）**：`HierarchicalPatchKLM`（`84,921` 参数，块级 KLM v3 主干 + 严格因果边界回看局部注意力解码器） vs `SingleTokenTransformer`（`86,884` 参数，同目标集）

### 3.1 泛化 PPL 与逐位交叉熵对比

| 模型 | 参数量 | Step 250 未见验证 PPL | 相对旧版 Stage 2C 提升 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| `ParallelPatchKLM` (v2, Mode 1) | **64,977** | **99.47** | `101.44 -> 99.47` (-1.97) | 参数少 9%，$t+3 / t+4$ 远步位反超 TF（`4.624/4.638` vs `4.635/4.649`） |
| `ParallelPatchTransformer` (Mode 1) | 71,088 | 98.36 | — | 同任务并行 4 词 Transformer 基线 |
| `HierarchicalPatchKLM` (v2, Mode 2) | **84,921** | **65.56** | `84.23 -> 65.56` (**-18.67**) | 消除盲 `<bos>` 跨块断层，与单 Token TF 仅差 7.5 PPL 且长序列快 3.1× |
| `SingleTokenTransformer` (Mode 2) | 86,884 | 58.05 | — | 全长度 $O(T^2)$ 注意力基线 |

### 3.2 长序列前向吞吐扩展性实测（CPU，tokens / sec）

| 上下文长度 $T$ | `ParallelPatchKLM` ($K=4$) | `HierarchicalPatchKLM` ($K=4$) | `SingleTokenTransformer` | KLM 相对单 Token TF 加速比 |
| :---: | :---: | :---: | :---: | :---: |
| $T = 48$ | 49,454 tok/s | 26,387 tok/s | 156,156 tok/s | 0.32× / 0.17×（短序列以 Python 算子调度为主） |
| $T = 128$ | 134,803 tok/s | 100,624 tok/s | 215,670 tok/s | 0.63× / 0.47× |
| $T = 256$ | **225,338 tok/s** | 163,969 tok/s | 187,405 tok/s | **1.20×** / 0.87×（开始反超拐点） |
| **$T = 512$** | **322,066 tok/s** | **249,419 tok/s** | 79,735 tok/s | **`4.04×`（并行）/ `3.13×`（分层）** |

**Stage 2C 核心结论**：随着上下文长度进入 $T \ge 256$，单 Token Transformer 的 $O(T^2)$ 注意力迅速形成吞吐悬崖（$T=512$ 跌至 `79.7k tok/s`），而 `PatchKLM` 凭借 $K=4$ 带来的 $16\times$ 注意力压缩在 $T=512$ 实现 **`3.13×`–`4.04×`** 真实端到端加速，同时通过因果边界回看解码器把分层模式验证 PPL 大幅压低至 `65.56`。
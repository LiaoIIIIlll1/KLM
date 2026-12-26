# KLM（Kinematic Language Model）架构设计文档（v2 · 3D 动力学版）

<p align="right">
  <a href="en/KLM_Architecture_Design.md">English</a> | <strong>简体中文</strong>
</p>

> **核心定位**：以 **3D 正交解耦坐标空间** 为底座，用“轻量惯性外推 + 偏差注意力与反射冲量 + 辛积分与流形吸附 + 3D 外部语义星图”重构 Transformer，将文字生成与 3D 物理空间推演统一为连续空间中的动力学轨迹预测，用极小参数实现高知识与推理密度。

## 一、问题起源与核心动机

传统大模型动辄上百 M 甚至数十 B 参数，根源在于三点：

1. **算术上的平方膨胀**：标准 Transformer 单层参数量约为 $12d^2$（Attention 约 $4d^2$，FFN 约 $8d^2$），维度与层数翻倍时参数量直接放大 8 倍。
2. **训练期脚手架冗余**：大量参数本质上是“训练时帮优化器收敛的脚手架”，推理期存在显著低秩与稀疏冗余。
3. **信息论存储上限**：如果让模型用权重硬背不可压缩的随机事实，每个参数能稳定存储的信息量存在物理上限（研究估算约 2 bit/参数）；但**规律与动力学方程**的压缩率极高，极少参数即可推演无穷变化。

**KLM 的核心破局思路**：不再把语言当成“在词表上做静态概率抽签”，也不靠庞大的 $8d^2$ FFN 硬背所有模式，而是把**平滑惯性**、**突变/碰撞反射**、**防漂移锁定**与**3D 外部星图查表**彻底拆开，让极小模型只当“3D 动力学与寻路引擎”。

## 二、核心哲学：3D 正交轨迹（文字与物理空间的统一）

KLM 的核心直觉是**连贯性计算**：不直接连接按词频随机编号的原始整数 Token ID（那只是锯齿噪声），而是将每个 Token 映射到连续的 **3D 解耦坐标空间** 中，使一句话与 3D 物体的运动轨迹在数学上完全等价——**轨迹由一连串坐标点连成，相邻两点的位移就是一次“运动”**：

$$v_t = p_t - p_{t-1} \quad (\text{局部速度 / 语义位移})$$

$$a_t = v_t - v_{t-1} \quad (\text{加速度 / 语义转折})$$

为了从几何上消灭语言中的高频虚词震荡，KLM 在坐标层直接做**3D 正交解耦**：
- **主轨迹子空间（内容 / 物理空间位置）**：承载实义语义推进（如“苹果 $\to$ 砸中 $\to$ 牛顿”）或 3D 物体的 $(x, y, z)$ 空间位置，全程保持平滑连续。
- **独立正交语法轴（修饰 / 虚词通道）**：“的、了、在、the、of”等高频虚词只在与主轨迹正交的独立轴上做轻量脉冲触发，**绝不拉扯主轨迹的运动方向**。

| 概念维度 | 3D 物理空间场景（如下落、碰撞与反弹） | 文字语义场景（如连续对话与推理） |
| :--- | :--- | :--- |
| **当前坐标 $p_t$** | 物体当前的 3D 空间位置 $(x, y, z)$ | 当前 Token 在 3D 解耦语义流形上的坐标 |
| **一段运动 $v_t$** | 物体在相邻时间步的 3D 位移向量 | 相邻实义词或意群之间的语义推进方向 |
| **惯性外推** | 自由落体、惯性滑行等平滑连续变化 | 顺着当前语境与话题自然往下接话 |
| **突变 / 反射** | 触地反弹、撞击 3D 障碍物瞬间反向 | 逻辑转折（“但是”）、呼应前文伏笔与约束 |
| **最终输出** | 下一帧精确 3D 空间坐标 $p_{t+1}$ | 落点坐标经流形吸附后，查外部 3D 星图吐字 |

## 三、KLM 整体架构（兼容 Transformer 并行训练）

为了保留 Transformer 在 GPU 上**训练期 100% 全序列并行**的优势，KLM 不采用串行 RNN，而是在标准因果 Transformer 骨架上做四处核心改造。

### 1. 输入层：低秩 3D 解耦坐标 + 并行运动编码

- **低秩分解坐标表**：将词表参数从 $V \times d$ 拆分为 $V \times r$ 与 $r \times d$（$r \ll d$），并显式拆出主语义子空间与正交语法轴。
- **并行差分运动特征**：在进入主干前，对整条序列直接切片差分，一行代码并行算出所有位置的速度 $v_t$ 与加速度 $a_t$：

$$h_t^{(0)} = p_t + W_v v_t + W_a a_t$$

### 2. 核心计算单元：KLM 3D Block（辛积分 + 反射偏差注意力）

将标准 Transformer 的 `Self-Attention + 大 FFN` 重构为分工严密的**“预测编码 + 物理冲量”**闭环：

1. **轻量惯性预测器（InertiaNet，取代 $8d^2$ 大 FFN）**
   用局部因果深度卷积（Causal Depthwise 1D Conv，只看最近 2–3 步）根据当前状态外推局部加速度与粗速度：
   $$\hat{v}_{t+1} = v_t + \text{InertiaNet}(h_{t-2:t})$$

2. **偏差注意力 + Householder 反射冲量算子**
   - **Query**：用按惯性外推的粗坐标 $\hat{p}_{t+1} = p_t + \hat{v}_{t+1}$ 当 Query（问：“按惯性我打算落在这里，有没有撞墙或跑偏？”）。
   - **Key / Value**：Key 为历史锚点 $h_{1:t}$，Value 融合历史状态与**历史真实误差** $e_{1:t}$（$e_k = p_k - \hat{p}_k$）。
   - **两路输出（平滑微调 + 瞬时反射）**：
     - 连续纠偏项 $\delta_t$（由零初始化门控 $\alpha$ 控制），用于拉回细微轨道偏差；
     - **碰撞/转折开关 $g_t \in [0, 1]$** 与 **单位法线向量 $n_t$**：当遇到 3D 边界碰撞或语言逻辑反转（$g_t \to 1$）时，直接对速度做 **Householder 镜面反射**：
       $$v_{\text{ref}} = \hat{v}_{t+1} - 2(\hat{v}_{t+1} \cdot n_t)n_t$$
       $$v_{t+1} = (1 - g_t)\hat{v}_{t+1} + g_t v_{\text{ref}} + \alpha \delta_t$$

   > **严格因果与并行性**：在第 $t$ 步时，所有历史误差 $e_{1:t}$ 均已发生，全程沿用标准因果 Mask，零未来泄露，训练期 100% 并行。

3. **辛积分更新（Symplectic Integrator）**
   不采用容易发散的显式欧拉，而是严格执行**半隐式辛更新**——先完成速度校正得到 $v_{t+1}$，再用**更新后的新速度**推进坐标：
   $$p_{t+1} = p_t + v_{t+1}$$
   在 3D 物理推演中配合边界硬投影（如地板 $z \ge 0$），在数学上保证能量不单向发散，长程推演不飞出轨道。

4. **可选的跨层权重共享（Looped 迭代）**
   若追求极限小参数，可只保留一套 KLM 3D Block 权重循环执行 $L$ 轮，相当于对同一段运动连续做 $L$ 次“外推 $\to$ 纠偏/反射”，极致压榨参数量。

### 3. 输出层：流形吸附（Manifold Snapping）+ 3D 外部语义星图

- **每步电平整形（防滚雪球漂移）**：就像数字电路每过一级门电路就将 0.96V 拉回 1.0V，文字推演每走完一小段运动，直接将预测坐标**吸附回最近的合法坐标锚点**，单步浮点误差当场清零，彻底阻断误差累积。
- **3D 外部语义星图（Octree 八叉树寻路）**：KLM 本体权重 **0% 存冷门死事实**，100% 存 3D 动力学与寻路能力。外部知识按语义坐标组织为 3D 八叉树星图；KLM 负责飞抵目标网格，落地后用负欧氏距离匹配节点并读取冷门事实或吐字：
  $$\text{logits} = -\frac{\|p_{\text{pred}} - E\|^2}{\tau}$$

## 四、训练策略与防退化机制

为了防止梯度偷懒把“惯性层 + 偏差注意力”揉成普通的 2 层 Transformer，必须锁死分工：

1. **双段残差监督（Boosting 思路）**：
   - **惯性 Loss（$\mathcal{L}_{\text{inertia}}$）**：直接监督粗预测 $\hat{p}_{t+1}$ 贴近真实下一坐标 $p_{t+1}$（MSE / 余弦损失），迫使轻量惯性模块学好平滑运动。
   - **终局纠偏 Loss（$\mathcal{L}_{\text{final}}$）**：监督最终落点命中正确 Token 或精确 3D 坐标；传入偏差注意力的粗预测做 `.detach()`，强制偏差注意力与反射算子**只学惯性搞不定的碰撞、转折与长程约束**。
2. **多步展开与加噪抗漂移**：训练期穿插 Multi-step Rollout Loss，并对输入坐标施加微小高斯噪声，强化纠偏门控的鲁棒性。
3. **正交约束**：对主语义子空间与独立语法轴施加轻度正交正则（$\|W_{\text{sem}}^\top W_{\text{syn}}\|_F^2$），确保语法脉冲永不污染主轨迹。

## 五、最小 PyTorch 架构参考骨架（v2）

以下参考代码展示了 **3D 正交解耦、轻量惯性预测、Householder 反射冲量、辛积分更新与共享落点查表** 的完整张量流：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class KLM3DBlock(nn.Module):
    def __init__(self, d_sem: int, d_syn: int, n_heads: int, kernel_size: int = 3):
        super().__init__()
        self.d_sem = d_sem
        self.d_syn = d_syn
        self.d_total = d_sem + d_syn
        self.pad = kernel_size - 1

        # 1. 轻量惯性预测器：仅作用于主语义/3D 空间轨迹，不碰正交语法轴
        self.inertia_conv = nn.Conv1d(
            d_sem, d_sem, kernel_size=kernel_size, groups=d_sem
        )
        self.inertia_proj = nn.Linear(d_sem, d_sem)

        # 2. 偏差注意力：融合全状态（语义+语法）与历史已知误差
        self.norm_q = nn.LayerNorm(self.d_total)
        self.norm_kv = nn.LayerNorm(self.d_total)
        self.err_proj = nn.Linear(self.d_total + d_sem, self.d_total)
        self.error_attn = nn.MultiheadAttention(
            embed_dim=self.d_total, num_heads=n_heads, batch_first=True
        )

        # 3. 反射冲量算子（根治碰撞/逻辑急转弯模糊）
        self.gate_head = nn.Linear(self.d_total, 1)      # 碰撞/转折开关 g_t
        self.normal_head = nn.Linear(self.d_total, d_sem) # 碰撞法线 n_t
        self.delta_head = nn.Linear(self.d_total, d_sem)  # 连续纠偏量 delta_t
        self.syn_head = nn.Linear(self.d_total, d_syn)    # 正交语法轴脉冲更新
        self.alpha = nn.Parameter(torch.zeros(1))         # 零初始化连续纠偏门控

    def forward(
        self,
        p_sem: torch.Tensor,     # [B, T, d_sem] 主轨迹/3D 坐标
        v_sem: torch.Tensor,     # [B, T, d_sem] 当前速度
        h_syn: torch.Tensor,     # [B, T, d_syn] 独立正交语法轴
        prev_err: torch.Tensor,  # [B, T, d_sem] 历史已知误差
        causal_mask: torch.Tensor,
    ):
        # Step A: 主轨迹轻量惯性外推（粗速度与粗落点）
        v_in = F.pad(v_sem.transpose(1, 2), (self.pad, 0))
        a_inertia = self.inertia_proj(self.inertia_conv(v_in).transpose(1, 2))
        v_hat = v_sem + a_inertia
        p_hat = p_sem + v_hat

        # Step B: 偏差注意力（Q 用粗落点拼语法态，V 融合历史状态与误差）
        q_state = torch.cat([p_hat.detach(), h_syn], dim=-1)
        k_state = torch.cat([p_sem, h_syn], dim=-1)
        v_state = self.err_proj(torch.cat([k_state, prev_err], dim=-1))

        corr_feat, _ = self.error_attn(
            self.norm_q(q_state),
            self.norm_kv(k_state),
            v_state,
            attn_mask=causal_mask,
            is_causal=True,
            need_weights=False,
        )

        # Step C: Householder 反射冲量 + 连续微调（仅修正速度）
        g_t = torch.sigmoid(self.gate_head(corr_feat))  # [B, T, 1]
        n_t = F.normalize(self.normal_head(corr_feat), dim=-1, eps=1e-6)
        dot = (v_hat * n_t).sum(dim=-1, keepdim=True)
        v_reflected = v_hat - 2.0 * dot * n_t
        v_next = (1.0 - g_t) * v_hat + g_t * v_reflected + self.alpha * self.delta_head(corr_feat)

        # Step D: 辛积分更新（先定新速度，再推进坐标）+ 语法轴独立更新
        p_next = p_sem + v_next
        h_syn_next = h_syn + self.syn_head(corr_feat)
        return p_next, v_next, h_syn_next, p_hat


class MinimalKLM3D(nn.Module):
    def __init__(self, vocab_size: int, d_sem: int = 96, d_syn: int = 32, rank: int = 32, n_heads: int = 4, n_loops: int = 4):
        super().__init__()
        self.d_sem = d_sem
        self.d_syn = d_syn
        # 低秩共享坐标表：拆成主语义子空间 + 正交语法轴
        self.emb_low = nn.Embedding(vocab_size, rank)
        self.emb_sem = nn.Linear(rank, d_sem, bias=False)
        self.emb_syn = nn.Linear(rank, d_syn, bias=False)

        self.shared_block = KLM3DBlock(d_sem, d_syn, n_heads)
        self.n_loops = n_loops
        self.tau = nn.Parameter(torch.tensor(1.0))

    def get_coord_table(self):
        sem = self.emb_sem(self.emb_low.weight)
        syn = self.emb_syn(self.emb_low.weight)
        return torch.cat([sem, syn], dim=-1)  # [V, d_sem + d_syn]

    def forward(self, input_ids: torch.Tensor):
        B, T = input_ids.shape
        low = self.emb_low(input_ids)
        p_sem = self.emb_sem(low)  # [B, T, d_sem]
        h_syn = self.emb_syn(low)  # [B, T, d_syn]

        # 并行差分初始速度
        v_sem = torch.zeros_like(p_sem)
        v_sem[:, 1:] = p_sem[:, 1:] - p_sem[:, :-1]

        causal_mask = torch.triu(
            torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1
        )

        prev_err = torch.zeros_like(p_sem)
        p_hat_last = p_sem
        cur_p, cur_v, cur_syn = p_sem, v_sem, h_syn
        for _ in range(self.n_loops):
            cur_p, cur_v, cur_syn, p_hat_last = self.shared_block(
                cur_p, cur_v, cur_syn, prev_err, causal_mask
            )
            # 仅利用当前步之前已观测到的真实坐标算历史残差（无未来泄露）
            prev_err = torch.zeros_like(p_sem)
            prev_err[:, 1:] = p_sem[:, 1:] - p_hat_last[:, :-1].detach()

        # 外部落点查表：负欧氏距离匹配共享 3D 解耦坐标表
        pred_full = torch.cat([cur_p, cur_syn], dim=-1)
        coord_table = self.get_coord_table()
        dists = torch.cdist(pred_full, coord_table.unsqueeze(0).expand(B, -1, -1))
        logits = -(dists ** 2) / F.softplus(self.tau)
        return logits, p_hat_last, p_sem
```

## 六、四大核心问题的结构性根治方案与 3D MVP 验证路线

### 四大核心痛点：从“缓解”升级为“结构性根治”

| 原始痛点 | 传统缓解方式的局限 | KLM 3D 结构性根治方案 |
| :--- | :--- | :--- |
| **高频虚词锯齿震荡** | 加平滑正则只能减弱，仍会与实义词抢空间 | **3D 正交解耦**：实义内容走主轨迹，虚词走独立正交语法轴，几何上永不拉扯主线 |
| **碰撞/转折点模糊** | 纯残差加法拟合突变存在吉布斯模糊与穿模 | **Householder 反射冲量算子**：碰撞/转折开关 $g_t$ 触发瞬时法线反射，单步干净拐弯 |
| **自回归滚雪球漂移** | 加噪与 Rollout 只能延缓发散，无法清零误差 | **辛积分 + 流形吸附**：3D 物理用辛积分保能量不发散；文字每步电平整形吸附锚点，误差当场清零 |
| **长尾死事实上限** | 2 bit/参数是信息论铁律，硬堆权重无解 | **3D 外部语义星图（Octree）**：权重 0% 存冷门事实，100% 存 3D 寻路与动力学，外部星图无限扩容 |

### 三阶段 3D MVP 验证路线

1. **阶段 1（3D 物理动力学验证）**：在 3D 自由落体 + 倾斜墙面/地板反弹仿真中，用几百参数的 `KLM3DBlock` 对比标准 MLP/Transformer，验证**辛积分 + Householder 反射算子**能否在连续 1000 步自回归推演中保持零穿模、零能量发散。
2. **阶段 2（极小文本基准对比）**：在 TinyStories 或小规模中文语料上固定极小参数预算（如 1M–5M），对比 `MinimalKLM3D` 与标准 Tiny Transformer 的验证集 Loss 与收敛速度，并检查正交语法轴是否自动分离出了高频虚词、反射开关 $g_t$ 是否在逻辑转折词上精准激活。
3. **阶段 3（3D 语义星图 + 空间/文字统一流形）**：构建轻量级 3D 八叉树外部知识星图与带 3D 空间坐标描述的图文/轨迹对，验证同一套 KLM 权重能否同时完成 3D 物理推演与外部冷门知识精准寻路。

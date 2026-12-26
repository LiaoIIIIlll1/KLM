# KLM (Kinematic Language Model)

**KLM** 是一个将 **文字生成** 与 **3D 物理空间推演** 统一为连续空间动力学轨迹预测的轻量级 PyTorch 架构。

它试图用结构设计正面解决小参数模型的四大经典难题：

1. **高频虚词锯齿震荡** $\to$ **3D 正交解耦**：实义内容/3D 空间坐标走主轨迹子空间（`d_sem`），虚词与语法修饰走独立正交轴（`d_syn`），几何上互不拉扯。
2. **碰撞与逻辑转折模糊** $\to$ **Householder 反射冲量算子**：偏差注意力输出碰撞/转折开关 $g_t \in [0, 1]$ 与单位法线 $n_t$，在突变瞬间执行 $v_{\text{ref}} = v - 2(v \cdot n)n$，单步干净拐弯。
3. **自回归滚雪球漂移** $\to$ **辛积分 + 流形吸附**：3D 物理采用半隐式辛更新（先更新速度再推进位置）配合边界硬投影；文字生成在每步末尾执行流形吸附（Manifold Snapping），单步误差清零。
4. **长尾死事实容量上限** $\to$ **3D 外部语义星图（Octree）**：权重 0% 硬背冷门事实，100% 学习动力学与 3D 寻路，冷门知识交由可无限扩容的外部 3D 八叉树星图。

## 仓库结构

```text
KLM/
├── klm/
│   ├── config.py           # KLMConfig 超参数配置
│   ├── block.py            # KLM3DBlock（惯性外推 + 偏差注意力 + Householder 反射 + 辛积分）
│   ├── model.py            # MinimalKLM3D（文字/统一模型）与 KLM3DPhysics（纯 3D 物理引擎）
│   ├── losses.py           # 双段 Boosting Loss、正交正则与多步 Rollout 损失
│   └── octree_starmap.py   # 3D 外部语义星图（八叉树空间索引与最近邻检索）
├── experiments/
│   ├── stage1_physics_3d.py      # 阶段 1：3D 自由落体 + 地板/斜墙碰撞反弹长程推演对比
│   ├── stage2_text_tiny.py       # 阶段 2：同参数预算下 MinimalKLM3D vs TinyTransformer 文本对比
│   └── stage3_unified_starmap.py # 阶段 3：KLM 3D 寻路 + 外部八叉树星图冷门事实检索演示
└── tests/
    └── test_klm.py         # 因果零泄露、Householder 保范性、辛积分与八叉树单元测试
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

### 3. 运行三阶段 MVP 实验

```bash
# 阶段 1：3D 自由落体与碰撞反弹（对比 Baseline MLP 与 KLM3DPhysics）
python experiments/stage1_physics_3d.py --epochs 80 --rollout-steps 200

# 阶段 2：极小参数文本建模对比（MinimalKLM3D vs TinyTransformer）
python experiments/stage2_text_tiny.py --steps 300

# 阶段 3：3D 外部语义星图（八叉树）路由与冷门知识检索演示
python experiments/stage3_unified_starmap.py
```

## License

MIT License

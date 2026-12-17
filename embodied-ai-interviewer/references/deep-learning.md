# 深度学习与多模态基础题库（Deep Learning & Multimodal）

> 题库约定：每道题均包含题目编号、难度、知识标签、考察重点、参考答案、常见错误及可选追问。面试官可根据候选人回答动态扩展新题。

---

## DL-001：Pre-LN vs Post-LN Transformer 与梯度流稳定性

- **题目编号**：`DL-001`
- **难度**：基础
- **知识标签**：`Transformer`, `LayerNorm`, `梯度流`, `训练稳定性`
- **考察重点**：
  - 区分 Pre-LN（`x + Sublayer(LN(x))`）与 Post-LN（`LN(x + Sublayer(x))`）在残差主干上的梯度传播差异。
  - 理解为什么 `RLTokenEncoder` 等深度 Transformer（如 `norm_first=True`）默认采用 Pre-LN，以及 Pre-LN 可能带来的表示坍缩/深层贡献减弱问题。
- **参考答案**：
  - Post-LN 在残差相加之后做 LayerNorm，反向传播经过每一层的 LN 都会对残差主干梯度乘以归一化缩放因子，初始化阶段深层靠近输出处的梯度方差较大，往往强依赖 Warmup 才能稳定收敛。
  - Pre-LN 保持了一条从输出直达输入的恒等残差路径，反向传播梯度可以直接沿主干无衰减回传，对学习率和 Warmup 敏感度更低、训练更稳定（但最后一层通常需要额外的 Final LayerNorm 稳定输出幅度）。
  - Pre-LN 的常见代价是随深度增加，残差流方差不断累积，深层子层相对主干的贡献比例下降，可能出现表征冗余或表达上限略逊于充分调优的 Post-LN（现代架构常辅以 RMSNorm、QK-Norm 或 DeepNorm 缓解）。
- **常见错误**：
  - 只答“Pre-LN 收敛更快、Post-LN 效果更好”，说不出残差通路梯度是否经过 LN 的本质原因。
  - 忽略 Pre-LN 末端需要额外 `norm` 层，导致最后直接输出未归一化的大方差特征。
- **可选追问**：
  1. 为什么很多现代大模型/VLM 在注意力里额外加入 QK-Norm 或改用 RMSNorm？
  2. 如果你在 `RLTokenEncoder` 中去掉末端 LayerNorm，直接把 `z_rl` 拼到 6 维归一化机器人状态和 18 维 `contact_state` 上喂给 MLP Actor，会发生什么？

---

## DL-002：多模态融合中的模态主导（Modality Dominance）与维度失衡

- **题目编号**：`DL-002`
- **难度**：进阶
- **知识标签**：`Multimodal Fusion`, `Token Compression`, `Feature Alignment`, `Normalization`
- **考察重点**：
  - 理解高维视觉/VLM 表征（如 960 维 `z_rl`）与低维物理状态（如 6 维位姿、6 维腕力）直接拼接时，梯度和特征尺度失衡的机理。
  - 掌握实际工程缓解手段：分模态独立编码 + LayerNorm、Cross-Attention / Perceiver Query、Modality Dropout、差异化学习率。
- **参考答案**：
  - 当 960 维高维视觉语义特征与 6–18 维低维力/状态直接 concat 送入线性层时，一方面高维模态占据绝大多数权重参数与 L2 范数能量，另一方面视觉在自由空间即可解释大部分动作方差，容易导致策略“偷懒”忽略低维触觉/腕力信号（即懒惰学习 / Modality Collapse）。
  - 工程上通常采用：（1）为低维物理信号设计独立编码器（如 `LayerNorm -> Linear -> SiLU` 映射到 64 维）以对齐特征尺度与表征容量；（2）在训练阶段引入视觉扰动或随机遮蔽（Modality Dropout）强迫利用触觉/力觉；（3）利用接触分层采样提升高力/接触样本占比，放大触觉和力觉分支的有效梯度。
- **常见错误**：
  - 认为只要做了输入标准化（zero-mean unit-variance）就完全解决了多模态融合问题，忽略维度占比与样本分布（大量自由空间帧）带来的梯度淹没。
- **可选追问**：
  1. 为什么在 `MoCo-VLA` 里 `ContactEncoder` 第一层放了 `LayerNorm(18)`？如果腕力存在零漂或量纲差异，LayerNorm 会不会丢失绝对力的大小信息？
  2. Cross-Attention 融合与直接 Prefix Token 拼接（如把 AnyTouch2 的 24×2 个 token 拼进 SmolVLA prefix）相比，各有什么优缺点？

---

## DL-003：Attention 复杂度、KV Cache 与具身实时推理瓶颈

- **题目编号**：`DL-003`
- **难度**：进阶
- **知识标签**：`Self-Attention`, `KV Cache`, `Latency`, `VRAM Bandwidth`
- **考察重点**：
  - 准确写出 Scaled Dot-Product Attention 的计算复杂度与显存占用（含序列长度 $N$、维度 $d$）。
  - 区分 Prefill（Compute-bound）与 Decode（Memory-bandwidth-bound），并结合具身控制频率分析视觉/触觉 token 数量对端到端推理延迟的影响。
- **参考答案**：
  - 标准 Multi-Head Self-Attention 时间复杂度为 $O(N^2 d + N d^2)$，显存中注意力矩阵为 $O(B \cdot H \cdot N^2)$（FlashAttention 通过分块 SRAM 计算将 HBM 读写降为线性 $O(N)$ 显存）。
  - 在 VLM/VLA 推理中，每一帧重新编码图像和历史触觉 token 属于 Prefill 阶段，计算量随视觉+触觉 token 数 $N$ 二次增长；而自回归动作 token 生成或流匹配多步去噪中，若复用前缀的 KV Cache，则 Prefix 只需算一次，每步动作去噪/解码只需做小序列交叉注意力。
  - 在 10–30 Hz 真机闭环中，减少多余视觉/触觉 token（如 Perceiver Resampler / Query Token 压缩至每指 24 tokens）能直接压缩 Prefill 延迟与 KV Cache 显存占用。
- **常见错误**：
  - 只背 $O(N^2)$ 而漏掉 $d$，或分不清 KV Cache 在“自回归/多步去噪 Action Expert”与“单步编码器”中分别省的是哪部分开销。
- **可选追问**：
  1. 为什么 SmolVLA / $\pi_0$ 的 Action Expert 经常采用 Flow Matching 10 步去噪而不是逐 token 自回归生成动作？两者在延迟和多模态分布建模上怎么权衡？
  2. 具身场景下跨时间步的图像几乎连续，为什么不能直接把上一帧的视觉 KV Cache 简单复用给下一帧？

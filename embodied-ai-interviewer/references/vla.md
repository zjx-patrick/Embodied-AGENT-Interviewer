# VLA 模型架构题库（Vision-Language-Action Models）

> 本题库已完整融合候选人历史关注问题（#03 共 24 项），系统覆盖 RT-2、OpenVLA、$\pi_0$/$\pi_{0.5}$、SmolVLA、GR00T、FAST/VQ-VAE 动作分词、CoT/世界模型、Agentic PyRUA 及泛化评估。

---

## VLA-001：VLA 相比传统视觉运动策略的优势，以及 RT-2 与 OpenVLA 的架构对比

- **题目编号**：`VLA-001`
- **覆盖原题**：VLA 相对于传统视觉运动策略的优势是什么？｜OpenVLA 的完整网络架构是什么？｜RT-2 与 OpenVLA 有什么区别？
- **难度**：基础
- **知识标签**：`VLA`, `RT-2`, `OpenVLA`, `Prismatic VLM`, `Discrete Action`
- **考察重点**：
  - 说清 VLA 通过继承互联网级 VLM 预训练先验带来的开放语义、跨物体/场景泛化与多任务统一表征优势（同时客观看待高频精密控制短板）。
  - 准确描述 OpenVLA 的双视觉编码器（SigLIP + DINOv2）+ Projector + Llama-2 7B + 256-bin 离散动作架构，并对比 RT-2。
- **参考答案**：
  1. **VLA 相对传统视觉运动策略（如单任务 ResNet+ACT/DP）的优势**：（1）继承大规模 VLM 的开放世界语义理解、空间常识与多任务指令跟随能力；（2）跨物体外观、背景扰动和未见语言指令的零样本/少样本泛化更强；（3）可用单一权重统一大量技能并通过海量跨本体数据（OXE）持续 Scaling。
  2. **OpenVLA 完整架构**：融合 **SigLIP（强高层语义）+ DINOv2（强细粒度空间几何）** 双路视觉特征拼接 → 经 2 层 MLP Projector 映射到 LLM 词向量空间 → 与语言指令 Token 拼接送入 **Llama-2 7B** → 将 7 维连续动作（6D 末端增量 + 夹爪）按分位数（1%–99% 去离群点）划分为 **256 个离散桶**，直接覆写词表末尾 256 个低频词，以标准自回归交叉熵损失逐维预测 7 个动作 Token。
  3. **RT-2 vs OpenVLA**：
     - **基座与开放性**：RT-2 基于 Google 闭源 PaLI-X (55B) / PaLM-E (12B) 并采用 Web 数据与机器人数据协同微调（Co-fine-tuning）；OpenVLA 基于开源 Prismatic-7B（SigLIP+DINOv2+Llama-2），仅 7B 参数但双视觉编码器空间表征更强，并在 970K OXE 数据上全开源、支持 LoRA 高效微调。
     - **动作解码共性**：早期版本均为单步离散自回归（频率低 ~3–5 Hz，存在量化误差与缺 Action Chunking，后续由 OpenVLA-OFT 等并行解码/连续头改进）。
- **常见错误**：
  - 漏掉 OpenVLA 的双视觉编码器（只说 ViT 或只说 SigLIP），说不出为什么同时需要 SigLIP 和 DINOv2。
- **可选追问**：
  1. OpenVLA 用 1%–99% 分位数归一化而不是 min-max 归一化做 256-bin 离散化，解决了什么实际数据问题？
  2. 既然 VLA 语义泛化强，为什么在 1 mm 精密插孔真机上单靠微调 VLA 成功率往往只有 30% 左右？

---

## VLA-002：$\pi_0$、$\pi_{0.5}$、SmolVLA 与 GR00T 的核心架构对比

- **题目编号**：`VLA-002`
- **覆盖原题**：π0、π0.5 和 SmolVLA 的架构有什么区别？｜GR00T 的动作专家如何读取 VLM 特征？
- **难度**：进阶
- **知识标签**：`Pi0`, `Pi0.5`, `SmolVLA`, `GR00T`, `VLM-Action Expert`
- **考察重点**：
  - 精准横向对比四大主流连续动作 VLA 在 VLM 规模、特征交互方式（联合注意力 vs 交替注意力 vs 交叉注意力）、训练范式（开放世界 Co-training + 高层子任务规划）上的差异。
- **参考答案**：
  1. **$\pi_0$**：基于 PaliGemma-3B（SigLIP + Gemma-2B）作为 VLM 主干，外挂一个约 300M 参数的同层数 **Gemma Action Expert**，采用 **Mixture-of-Experts 风格的逐层 Masked Joint Attention**（共享注意力算子但各自独立 QKV/FFN 权重），通过 Flow Matching 输出 50 步连续动作块。
  2. **$\pi_{0.5}$**：在 $\pi_0$ 基础上主打**开放世界家庭环境泛化**，核心升级在于**异构数据联合训练（Web VQA + 边界框/指向定位 + 人类语言子任务分解 + 跨本体机器人数据）**与**分层推理**：同一模型先自回归输出高层文本子任务（High-level Subtask Prediction），再基于该子任务条件经 Flow Matching 动作专家生成低层连续动作块（结合 FAST 离散预训练辅助加速表征学习）。
  3. **SmolVLA**：面向消费级 GPU 打造的轻量级开源 VLA（约 450M 参数，基于 SmolVLM-2 + 轻量级 Action Expert）。关键工程瘦身：（1）**截断只用 VLM 前半部分层**（如只取前一半 Transformer 层特征，显著降算力与延迟）；（2）视觉 Token 经 Pixel Shuffle / 压缩减少序列长度；（3）Action Expert 采用 **Cross-Attention 与 Self-Attention 交替层（Interleaved Attention）** 并支持异步推理栈。
  4. **GR00T（如 GR00T N1）**：明确划分为 **System 2（冻结/微调的 VLM 视觉语言主干，如 Eagle-2）** 与 **System 1（DiT Diffusion/Flow Action Expert）**。GR00T 的动作专家并非与 VLM 逐层共享 Joint Self-Attention，而是提取 VLM 指定中高层输出的隐藏状态序列作为条件，在 DiT 动作专家的每一层中通过 **Cross-Attention（Action Tokens 作 Q，VLM 隐藏特征作 K/V）** 并配合时间步 $t$ 的 AdaLN 条件调制来读取 VLM 特征，同时兼容异构本体状态/动作投影头（Embodiment-specific Encoders/Decoders）。
- **常见错误**：
  - 混淆 $\pi_0$（逐层 Joint Attention）、SmolVLA（交替 Cross/Self-Attention + 截断 VLM 层）和 GR00T（DiT 通过 Cross-Attention 读取 VLM 指定层隐藏特征）的特征交互机制。
- **可选追问**：
  1. SmolVLA 为什么不取 VLM 最后一层，而是截断只用前半层特征？VLM 浅中层和最深层特征对控制任务有什么区别？
  2. $\pi_{0.5}$ 在预训练阶段同时用 FAST 离散动作 token 和连续 Flow Matching，两者在梯度流上是如何配合的？

---

## VLA-003：$\pi_0$ 联合 Attention、SmolVLA 交替 Attention 与 Action Expert 张量维度流转

- **题目编号**：`VLA-003`
- **覆盖原题**：π0 的联合 Attention 是如何实现的？｜SmolVLA 为什么采用交替 Attention 结构？｜VLM 与 Action Expert 如何进行特征交互？｜Action Expert 的输入输出分别是什么？｜Action Expert 的张量维度如何变化？｜VLM 的各层特征是否参与动作生成？
- **难度**：困难
- **知识标签**：`Joint Attention`, `Alternating Attention`, `Tensor Shapes`, `Action Expert`, `Layer Interaction`
- **考察重点**：
  - 能够画清 VLM 与 Action Expert 的三种主流交互方式（逐层 Joint Attention、交替 Cross/Self-Attention、单层输出 Cross-Attention）。
  - 准确报出 Action Expert 每一步的输入、内部隐藏维度变化与输出张量形状。
- **参考答案**：
  1. **$\pi_0$ 联合 Attention 实现**：VLM 与 Action Expert 拥有**相同层数与相同 Attention Head 维度 $d_k$**（虽然专家隐藏宽 $D_{\text{exp}} < D_{\text{vlm}}$，但映射到相同的 $H \times d_k$ 空间）。每一层中，Prefix 经 VLM 的 $W_{Q,K,V}^{\text{vlm}}$ 投影，Suffix 经 Action Expert 的 $W_{Q,K,V}^{\text{exp}}$ 投影，沿序列维拼接成 $[Q_{\text{pre}}, Q_{\text{suf}}]$、$[K_{\text{pre}}, K_{\text{suf}}]$、$[V_{\text{pre}}, V_{\text{suf}}]$ 做一次带块状 Mask 的统一 Attention，输出切分回两路各自过各自的 $W_O$ 和 FFN。
  2. **SmolVLA 为何用交替 Attention**：SmolVLA 的 Action Expert 层交替排列 **Cross-Attention 层**（Suffix 作 Q，读取对应 VLM 层的 Prefix KV）与 **Causal/Bidirectional Self-Attention 层**（仅在 Action Chunk 内部交互）。相比全层 Joint Attention，它避免了把冗长 Prefix 反复送入所有动作层做全拼接计算，大幅降低 FLOPs 与延迟，同时保留了多尺度跨层特征读取与动作块内部时序建模能力。
  3. **VLM 各层特征是否参与动作生成**：取决于架构——在 $\pi_0$ 和 SmolVLA 中，**VLM 的多/各层 KV 逐层对应参与** Action Expert 的对应层（SmolVLA 通常取前 $N/2$ 层）；而在 GR00T 或普通单层融合架构中，仅抽取 VLM 某指定中高层（或最后一层）输出作为 Cross-Attention 的 K/V。逐层交互能同时利用浅层空间定位细节与深层语义信息。
  4. **Action Expert 的输入输出与张量维度变化**（以 batch $B$、动作块长 $H_a=50$、动作维 $d_a=7$、状态维 $d_s=6$、专家隐藏维 $D_e$ 为例）：
     - **输入**：带噪动作块 $A_t \in \mathbb{R}^{B \times H_a \times d_a}$ + 时间步 $t \in \mathbb{R}^{B \times 1}$ + 本体状态 $s \in \mathbb{R}^{B \times d_s}$（+ 缓存的 Prefix KV）。
     - **输入投影**：动作经线性/MLP 投影并融合 Sinusoidal/MLP 时间嵌入 $e_t$ → $[B, H_a, D_e]$；状态投影为 $[B, 1, D_e]$（或拼进 Prefix）；拼接后 Suffix 序列为 $[B, L_s, D_e]$。
     - **Transformer 层间流转**：经过 $L$ 层 Attention + FFN，张量始终保持 $[B, L_s, D_e]$（多头计算内部临时 reshape 为 $[B, N_h, L_s, d_k]$）。
     - **输出头**：截取动作对应切片 $[B, H_a, D_e]$ → 经线性层 `action_out_proj` 映射回原始动作空间 $[B, H_a, d_a]$，输出预测的速度场 $v_\theta \in \mathbb{R}^{B \times 50 \times 7}$。
- **常见错误**：
  - 以为 VLM 宽度（如 2048）和 Action Expert 宽度（如 1024）不同就不能做联合 Attention（实际上只要 Q/K/V 投影后的 `num_heads * head_dim` 一致即可拼接！）。
- **可选追问**：
  1. 在 SmolVLA 中，如果我们在 Prefix 里额外注入了 48 个 AnyTouch2 视触觉 Token，Action Expert 的输入输出维度会变吗？计算耗时主要增加在哪里？
  2. 为什么 Action Expert 的宽度通常远小于 VLM 主干（例如 300M vs 3B）？

---

## VLA-004：Prefix/Suffix Token 构成、Prefix KV 缓存与 50 步噪声生成动作全过程

- **题目编号**：`VLA-004`
- **覆盖原题**：Prefix 和 Suffix 分别包含哪些 Token？｜为什么 VLM 特征可以在去噪过程中缓存？｜Action Expert 为什么需要多层 Transformer？｜如何从随机噪声生成50步动作块？
- **难度**：基础
- **知识标签**：`Prefix-Suffix`, `KV Cache`, `Euler Integration`, `Action Chunk Generation`
- **考察重点**：
  - 梳理一次完整推理从图像/语言/状态输入到 50 步干净动作输出的端到端执行流。
  - 解释多层 Action Expert 表达力与多步去噪迭代的分工。
- **参考答案**：
  1. **Prefix 与 Suffix 构成**：
     - **Prefix**：多视角相机图像 Patch Tokens + 语言指令 Text Tokens +（如有）视触觉 Tokens +（部分架构如 SmolVLA 也将当前本体状态 Token 放进 Prefix）。
     - **Suffix**：带噪动作块 Tokens（如 50 个 Token，融合了时间步 $t$ 嵌入）+（部分架构如 $\pi_0$ 的本体状态 Token）。
  2. **为何去噪过程可缓存 VLM 特征**：由于块状 Attention Mask 严格禁止 Prefix 关注 Suffix，在整轮 10 步去噪期间图像、语言、触觉等 Prefix 输入保持不变，其所有层的 $K_{\text{pre}}, V_{\text{pre}}$ 完全不随去噪步变化；因此只需 Prefill 1 次并缓存 KV，大幅节省 90% 以上的视觉-语言计算量。
  3. **Action Expert 为何需要多层 Transformer**：单步速度场 $v_\theta(A_t, o, t)$ 是极其复杂的非线性函数，需要多层交互才能同时完成跨模态空间对齐（看懂目标在哪）、50 步未来轨迹的物理连贯性协调（起止衔接与运动学平滑）以及多模态分布分离；单层线性/浅层网络拟合能力严重不足。
  4. **从随机噪声生成 50 步动作块全流程**：
     1. 编码当前多模态观测为 Prefix，跑 1 次 VLM 主干得到并缓存各层 Prefix KV；
     2. 采样初始高斯噪声 $x_0 \sim \mathcal{N}(0, I) \in \mathbb{R}^{1 \times 50 \times 7}$；
     3. 设定步长 $\Delta t = 1 / N_{\text{step}}$（如 $N_{\text{step}}=10, \Delta t = 0.1$），循环 $k = 0 \dots 9$：将 $(x_{t_k}, t_k)$ 送入 Action Expert（读取缓存 Prefix KV）预测速度场 $v_k \in \mathbb{R}^{1 \times 50 \times 7}$，执行 Euler 更新 $x_{t_{k+1}} = x_{t_k} + \Delta t \cdot v_k$；
     4. 结束得到归一化动作块 $x_1 \in \mathbb{R}^{50 \times 7}$，经反归一化（unnormalize）还原为物理位姿/关节与夹爪指令。
- **常见错误**：
  - 忘记最后一步的反归一化，或误以为 50 步动作是像文本一样自回归一个接一个吐出来的（在 Flow Matching 中 50 步是**并行同时去噪**生成的！）。
- **可选追问**：
  1. 如果从同一帧观测出发，换两组不同的随机初始噪声 $x_0^{(1)}, x_0^{(2)}$，生成的 50 步动作块会有多大差异？在精密插孔真机里这种随机性是好事还是坏事？
  2. 在真机控制时如果把初始噪声固定为 0（零噪声初始化）会怎样？

---

## VLA-005：离散动作 vs 连续动作、FAST 分词器与 VQ-VAE 动作编码

- **题目编号**：`VLA-005`
- **覆盖原题**：VLA 的离散动作与连续动作有什么区别？｜FAST 动作分词器的基本原理是什么？｜如何利用 VQ-VAE 对机器人动作进行编码？
- **难度**：进阶
- **知识标签**：`Discrete vs Continuous`, `FAST Tokenizer`, `DCT`, `BPE`, `VQ-VAE`
- **考察重点**：
  - 对比 256-bin 离散、FAST（DCT + BPE）离散、VQ-VAE 离散与 Flow Matching 连续四类动作表征的压缩率、精度、自回归速度与训练效率。
- **参考答案**：
  1. **离散动作 vs 连续动作**：
     - **离散动作**：直接复用 LLM 的 Next-Token Prediction 交叉熵损失，架构极简且易与多模态文本联合训练；但朴素逐维分箱（256-bin）在高频（50 Hz）下相邻帧高度冗余、Token 序列极长（50 步 × 7 维 = 350 tokens），既慢又易陷入“复制上一步”的局部最优。
     - **连续动作（Flow Matching / Diffusion）**：无量化误差、支持并行块生成、毫米级精密控制更自然；缺点是需外挂连续专家与多步 ODE 采样，难以直接复用标准离散自回归强化学习（如 GRPO）。
  2. **FAST（Frequency-space Action Sequence Tokenization）原理**：针对高频动作序列时间强相关性：（1）对动作块做分位数归一化；（2）沿时间轴做 **DCT（离散余弦变换）**，将大部分能量集中到极少数低频系数上，高频微小系数经缩放取整归零；（3）将量化后的稀疏频域系数展平，再用 **BPE（字节对编码）** 合并高频子序列。可将 350 个动作数值压缩到约 30–60 个离散 Token，既保高频连续波形细节又大幅提速自回归训练（但在推理自回归解码速度上仍慢于连续 Flow 专家）。
  3. **VQ-VAE 动作编码**：将动作块（如 $[H, d_a]$）经 1D CNN / Transformer Encoder 压缩为较短潜序列 $[L_z, D]$（如把 16 步压成 4 个 token），每个向量在离散码本（或 Residual VQ 多层残差码本，如 VQ-BeT）中查最近邻得到离散码索引；VLA/策略只需自回归预测这几个离散码，推理时查表送入冻结 VQ Decoder 还原连续动作块。相比朴素分箱保留了跨维/跨步协同结构，但需预训练并防止码本坍缩与跨本体码本不兼容。
- **常见错误**：
  - 只记得 FAST 用了 BPE，忘了最关键的第一步 **DCT 频域稀疏化**（直接对时域高频动作做 BPE 压缩率极差）。
- **可选追问**：
  1. FAST 分词器在遇到训练分布外（OOD）的突发高频剧烈动作或跨全新自由度本体时，可能会出现什么问题？
  2. 为什么 $\pi_{0.5}$ 在预训练阶段用 FAST 监督来加速 VLM 学习，而最终真机部署还是用 Flow Matching 输出连续动作？

---

## VLA-006：动作提前预测、VLA 思维链（CoT）、世界模型、Agentic PyRUA 与泛化评估

- **题目编号**：`VLA-006`
- **覆盖原题**：如何训练模型提前预测下一个动作块？｜如何理解 VLA 中的思维链和显式推理？｜世界模型与 VLA 有什么区别？｜RUA、PyRUA 与传统 VLA 有什么区别？｜Agentic Robot 如何实现闭环操作？｜如何评价不同 VLA 的泛化能力？
- **难度**：困难
- **知识标签**：`Action Anticipation`, `Embodied CoT`, `World Model`, `PyRUA`, `Agentic Robot`, `Generalization`
- **考察重点**：
  - 系统把握前沿具身智能的四大演进方向：异步延迟补偿预预测、显式 CoT 分层推理、World Model vs VLA、零训练 Agentic 闭环，以及科学评估 VLA 泛化的方法论。
- **参考答案**：
  1. **训练提前预测下一个动作块**：为弥补真机异步推理的固定滞后 $d$ 步，可在训练数据构造时把目标动作块前移（从 $t$ 帧观测预测 $[t+d, t+d+H)$），或像 **RTC / 动作条件化预预测** 一样将当前正在执行的未来前缀动作作为条件输入给模型，让模型在条件约束下平滑补全后续轨迹。
  2. **VLA 中的 CoT 与显式推理（如 ECoT / $\pi_{0.5}$）**：在生成低层动作前，先让 VLM 自回归输出中间结构化推理——例如任务分解（Subtask）、目标物体 2D 边界框/关键点、夹爪移动方向或物理约束判断，再以这些显式推理 Token 为条件生成动作。好处是显著增强长程规划、语义泛化与可解释性；代价是额外自回归解码增加推理延迟，工程上常采用“低频异步生成 CoT 子任务 + 高频生成动作块”的分频架构。
  3. **世界模型（World Model）与 VLA 的区别**：
     - **VLA** 是直接映射 $(o_t, \text{lang}) \mapsto a_{t:t+H}$ 的**条件策略模型**，聚焦“下一步怎么动”；
     - **世界模型** 建模环境动力学 $P(o_{t+1} \mid o_t, a_t)$（视频预测或潜空间转移），聚焦“如果我这样动，世界会怎么变”。世界模型可用于反事实推演（MPC 规划）、离线合成交互数据、给 RL 提供想象滚出（Dreamer）或充当统一评测仿真器；当前趋势是将二者融合（Unified Video/World + Action Model）。
  4. **RUA / PyRUA 与传统 VLA 的区别 & Agentic Robot 闭环机制**：
     - 传统 VLA 依赖大规模遥操作数据训练端到端神经网络映射，强在毫秒级连续运动但长程推理弱、换任务常需重新数采微调；
     - **RUA / PyRUA**（如 `NeroL20-agentic`）是**零训练 Agentic 具身范式**：利用强多模态大模型（单会话 `codex exec` + MCP）直接编写并执行沙盒持久 Python Cell，动态组合视觉 3D 定位（RGB-D）、十指触觉读取、运动原语（`move_J/move_L/hand`）与多模态图文操作经验，通过 **「感知观测 → 代码决策 → 底层安全执行 → 读取新 RGB-D/触觉反馈 → 异常纠错与跨步状态记忆」** 形成闭环。其边界在于决策频率为秒级、依赖底层原子技能与标定精度。
  5. **科学评价 VLA 泛化能力（多维度正交拆解）**：绝不能只报单一训练环境成功率，应构建分层泛化评测矩阵：
     - **L1 同分布复现（ID）**：位姿扰动、光照微变；
     - **L2 视觉与物体泛化（OOD-Visual/Object）**：新背景桌布、干扰物、未见颜色/材质/形状同类物体；
     - **L3 空间与几何泛化（OOD-Spatial）**：桌面高度变化、新工位组合、更大初始位姿误差；
     - **L4 语言与长程组合泛化（OOD-Language/Task）**：同义改写、否定指令、已学技能的新顺序长程组合；
     - **L5 跨本体与物理动力学泛化（OOD-Embodiment/Physics）**：换末端/相机机位、摩擦/质量/刚度变化；同时辅以**接触力安全性、完成耗时与人工接管率**等过程指标。
- **常见错误**：
  - 把“在训练集同场景换个摆放位置成功率高”吹成“强泛化”，缺乏 OOD 维度的清晰划分。
  - 把 World Model 等同于纯视频生成模型（忽略必须具有 **Action-conditioned 物理一致性** 才能服务具身决策）。
- **可选追问**：
  1. 你同时做过 `MoCo-VLA`（VLA+RL）和 `NeroL20-agentic`（PyRUA），如果让你设计下一代双臂灵巧手系统，你会怎么把两者融合成统一架构？
  2. 视频世界模型在做精密插孔/接触操作预测时，目前最大的物理失真问题是什么？

---

## VLA-007：多视角与腕部相机、SigLIP vs DINOv2 双视觉编码器及 3D 空间感知增强

- **题目编号**：`VLA-007`
- **来源**：小红书面经同步《VLA算法工程师面完三小时给offer》（`rednote.com/discovery/item/6b0ba2d2000000002b034be9`，原题 #7/#8/#9）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`Multi-view`, `Wrist Camera`, `SigLIP vs DINOv2`, `3D Lifting`, `RGB-D`
- **考察重点**：
  - 区分第三人称全局相机与腕部手眼相机（Wrist Camera）在精细操作中的互补价值。
  - 解释为什么 OpenVLA 等前沿模型采用 SigLIP + DINOv2 双视觉编码器，以及 2D VLM 如何补齐 3D 空间尺度感知。
- **参考答案**：
  1. **多视角与腕部相机**：全局相机提供场景布局、目标语义与防碰全局视野；**腕部相机**随夹爪运动，在毫米级抓放/插孔末端阶段能绕开手臂本体遮挡、提供极高局部空间分辨率与对准反馈（视角近似局部眼在手上），对精细操作不可替代。
  2. **SigLIP vs DINOv2 双编码器**：SigLIP/CLIP 通过图文对比预训练获得极强的**开放世界高层语义**，但局部几何边缘和精确空间位置较弱；DINOv2 通过自监督特征蒸馏学到了极强的**细粒度几何结构、纹理与跨视角空间对应**，因此将二者通道拼接（如 OpenVLA）能兼顾“认出是什么”与“看准在哪儿”。
  3. **2D VLM 增强 3D 空间感知**：常用四类手段——（1）融合对齐深度图 RGB-D 或显式点云编码器；（2）给多视角特征注入 3D 相机射线/Plücker 或 3D 坐标位置编码；（3）利用多视角几何 Lifting 投影回统一 3D 体素/特征空间；（4）辅以 3D 边界框/深度预测辅助预训练。
- **常见错误**：
  - 只背“加腕部相机效果更好”，说不出腕部相机解决的是末端**自遮挡**和**局部像素分辨率放大**两个物理问题。
- **可选追问**：
  1. 你的 `NeroL20-agentic` 目前刻意只保留了一个固定外部 L515 相机（无腕部相机），这对 3 mm 间隙海绵入杯带来了哪些具体瓶颈？
  2. 相比直接喂 RGB-D 四通道图给 2D ViT，用独立深度编码器或反投影点云再融合有什么优势？

---

## VLA-008：本体状态（Proprioception）引发的因果混淆与历史帧 Token 压缩

- **题目编号**：`VLA-008`
- **来源**：小红书面经同步《VLA算法工程师面完三小时给offer》（原题 #10/#11）
- **更新时间**：`2026-12-21`
- **难度**：困难
- **知识标签**：`Causal Confusion`, `Proprioception`, `Observation History`, `Token Explosion`
- **考察重点**：
  - 深刻理解 **Causal Confusion（因果混淆 / 抄近道）**：为什么把低维本体状态直接拼接给 VLA 后，策略有时会死记状态轨迹而彻底忽视视觉变化。
  - 掌握引入历史观测帧而不让视觉 Token 数量 $N$ 平方级爆炸的工程方法。
- **参考答案**：
  1. **因果混淆（Causal Confusion）成因**：在固定工位采集的示范数据里，关节角/末端位姿轨迹在时间上高度自相关（例如“上一步位置往右 1 cm，下一步通常继续往右 1 cm”）；模型发现只靠外推本体状态即可把训练 BC loss 降得很低，从而**偷懒忽略图像输入**，导致测试时物体一换位置策略就瞎走！
  2. **缓解手段**：（1）在状态输入中加入适当噪声/Dropout（State Dropout）；（2）采用 Action Chunking 减少单步外推捷径；（3）随机化初始摆放位置与视角；（4）对视觉和本体状态做解耦编码与合理 Mask（如 SmolVLA/$\pi_0$ 禁止图像/语言 Token attend 到 `state`）。
  3. **高效引入历史帧防 Token 爆炸**：（1）低频降采样关键历史帧（如 `[-0.3, -0.2, -0.1, 0]s` 而非连续 30 Hz 全喂）；（2）**Perceiver / Q-Former 查询压缩**（将多帧数百 Patch 压为固定少量 Token）；（3）**Token Merging / Pixel Shuffle / 仅保留历史帧特征差或记忆向量**（类似 Recurrent Memory / Video Tubelet 下采样）。
- **常见错误**：
  - 以为“加的传感器和本体状态越多，策略效果一定越好”，完全忽略时序自相关抄近道问题。
- **可选追问**：
  1. 怎么设计一个 1 分钟的诊断实验，一眼测出你训好的 SmolVLA 有没有犯“过度依赖本体状态、无视视觉输入”的因果混淆？
  2. 如果把 `[-0.3, -0.2, -0.1, 0]s` 改为连续 4 帧不同视角的 RGB 历史，显存和 Prefill 延迟会怎么变化？

---

## VLA-009：跨本体泛化（OXE）与无动作标注互联网人类视频预训练

- **题目编号**：`VLA-009`
- **来源**：小红书面经同步《VLA算法工程师面完三小时给offer》（原题 #19/#20）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`Cross-Embodiment`, `OXE`, `Latent Action Model`, `Human Video Pretraining`
- **考察重点**：
  - 说明单臂/双臂/灵巧手/人形在观测与动作空间统一上的主流工程方案。
  - 掌握利用海量无动作标签人类第一视角视频（Egocentric Human Videos）预训练 VLA 的三条核心路线。
- **参考答案**：
  1. **跨本体统一策略**：（1）**统一语义动作空间**（如对齐到相对末端位姿 + 夹爪标量，按各自数据集分位数归一化，缺自由度维用 Padding + Action Mask 屏蔽）；（2）**本体专属编码/解码头**（Embodiment-specific Projector，如 GR00T / Octo / RDT，共享中间 Transformer 主干）；（3）引入**本体形态 Token / 相机内外参或视角规范化**消除跨平台几何差异。
  2. **无动作标注人类视频预训练三大路线**：
     - **Latent Action Models（LAM，如 Genie / LAPA / Moto）**：用逆动力学自编码器从相邻两帧 $(o_t, o_{t+1})$ 之间学出离散/连续“潜动作” $z_a$，先在视频上做大规模 $(o_t, z_a)$ 预测预训练，再用少量机器人真机动作把潜动作微调映射到真实电机动作；
     - **显式几何中间轨迹（Optical Flow / Keypoint Track / Hand Pose）**：提取人手 3D 骨架或物体关键点光流轨迹作为跨本体统一动作代理；
     - **未来帧预测 / World Modeling**：联合训练视频预测与动作专家，先学懂物理交互因果与物体形变规律。
- **常见错误**：
  - 误以为不同机器人只要把动作全拼成一样长的向量（补零）就自动具备强跨本体物理对齐能力。
- **可选追问**：
  1. 人类手和 2 指夹爪（或 16-DoF L20 灵巧手）之间存在严重的 Embodiment Gap，Latent Action Model 学出来的潜动作最容易混进哪些“非动作干扰”（例如相机晃动、背景人走过）？

---

## VLA-010：VLM→VLA 微调防遗忘（Co-training）与不同数据规模微调选型

- **题目编号**：`VLA-010`
- **来源**：小红书面经同步《VLA算法工程师面完三小时给offer》（原题 #21/#22）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`Catastrophic Forgetting`, `Co-training`, `LoRA vs Full FT`, `Data Scaling`
- **考察重点**：
  - 解释为什么纯机器人动作数据全参微调会摧毁 VLM 通用语义能力，以及 Co-training 和分层冻结策略。
  - 按真实数据规模（50 条 vs 1 万～10 万条）给出严谨的微调策略选型。
- **参考答案**：
  1. **防灾难性遗忘**：（1）**多源共训练（Co-training，如 RT-2、$\pi_{0.5}$）**：机器人动作数据与海量互联网 VQA、目标检测/边界框定位、人类图文子任务数据按比例混训，死守语义先验；（2）**分层冻结/差异化学习率**：冻结视觉主干（SigLIP）或仅用小学习率/LoRA 微调 VLM，全参训练 Action Expert；（3）**正则与 KL/锚定约束**。
  2. **按数据规模选型**：
     - **小规模真机（~50–300 条单任务演示）**：优先**冻结 VLM 主干（或仅挂轻量 LoRA）+ 训练 Action Head / Projector / 触觉适配器**，防严重过拟合与遗忘；
     - **中等规模（数千条多任务数据）**：VLM 用 LoRA（或低 lr 解冻后几层）+ Action Expert 全参微调；
     - **大规模预训练/跨本体（10 万+ 条 + Web Co-training）**：全量微调（Full Fine-tuning）或解冻全部主干，释放最大容量上限。
- **常见错误**：
  - 盲目认为“只要算力够，50 条数据全量微调一定比冻结/LoRA 效果好”。
- **可选追问**：
  1. 如果在 50 条单任务数据上做 LoRA，应该优先把 LoRA 挂在 VLM 主干还是挂在 Action Expert 上？`MoCo-VLA` 冻结 AnyTouch2 + 冻结上游 VLA 的选型属于这一谱系的哪一档？

---

## VLA-011：Flow Matching 少步/1 步加速与灵巧手动作降维/触觉融合

- **题目编号**：`VLA-011`
- **来源**：小红书面经同步《VLA算法工程师面完三小时给offer》（原题 #18/#24）
- **更新时间**：`2026-12-21`
- **难度**：困难
- **知识标签**：`Few-step Distillation`, `Consistency Models`, `Dexterous Hand`, `Action Synergies`, `PCA`
- **考察重点**：
  - 掌握把 10–20 步扩散/流匹配压缩到 1–2 步高频推理（50–100 Hz）的主流蒸馏算法。
  - 了解 16/20-DoF 多指灵巧手在动作降维（协同基/PCA）与多指触觉融合上的前沿工程路线。
- **参考答案**：
  1. **少步/1 步实时生成加速**：（1）**DDIM / 高阶 ODE 求解器**（Heun / DPM-Solver，减少积分截断误差）；（2）**Rectified Flow Reflow**：重新拉直采样轨迹使 1–2 步误差更小；（3）**Consistency Models / Shortcut / MeanFlow 蒸馏**：直接学习从任意 $(x_t, t)$ 一步跳回终点 $x_1$（或平均速度场），配合 **Prefix KV Cache + FP8/BF16 TensorRT/CUDA Graph**，将推理压至 5–15 ms 支撑 50–100 Hz 高频控制。
  2. **灵巧手高维动作降维与触觉融合**：
     - **动作降维**：人类抓握存在显著关节耦合协同（Synergies），可用 **PCA / 肌腱耦合约束 / 动作 VQ-VAE** 将 16–24 维手指关节压至低维潜在协同空间，或只对关键操作自由度（如拇指/食指/中指）放开独立精细控制；
     - **触觉融合**：通过统一 Token 化（如 AnyTouch2 / 12×6 阵列 CNN+时序编码器）与视觉/本体拼接或 Cross-Attention 交互，并结合底层高频力/触觉阻抗柔顺闭环防过力捏碎物体。
- **常见错误**：
  - 以为把普通训练好的 10 步 Flow Matching 强行改成 `num_steps=1` 直接推理也能出高质量多模态动作（未拉直/蒸馏时 1 步退化成条件均值！）。
- **可选追问**：
  1. 结合你 `NeroL20-agentic` 的双 16-DoF L20 手（如 `sponge_place` 里无名指/小指收拢、仅动拇指/食指/中指），这其实就是一种手工关节协同掩码（Synergy Mask）——如果要扩展成学习型 VLA，你会怎么设计这 32 维手部动作空间？

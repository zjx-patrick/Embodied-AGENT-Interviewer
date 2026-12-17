# VLA 模型题库（Vision-Language-Action Models）

> 题库约定：覆盖 VLA 主流架构路线、动作表征（离散 Token vs 连续 Flow/Diffusion）、SmolVLA / $\pi_0$ / OpenVLA 对比以及后训练与在线适应。

---

## VLA-001：离散动作 Token（如 OpenVLA / FAST）vs 连续动作专家（如 $\pi_0$ / SmolVLA）

- **题目编号**：`VLA-001`
- **难度**：基础
- **知识标签**：`VLA`, `Action Tokenization`, `Flow Matching`, `SmolVLA`, `Pi0`
- **考察重点**：
  - 对比将连续动作离散化进 LLM 词表（256-bin / FAST DCT）与外挂连续 Action Expert（Diffusion / Flow Matching）的本质差异。
  - 分析二者在高频连续控制、精密装配（毫米级误差）、训练效率与推理延迟上的取舍。
- **参考答案**：
  - **离散动作 Token（如 OpenVLA 256-bin）**：直接复用 VLM 自回归交叉熵损失，架构最统一、天然支持多模态分布；但逐维离散化存在量化误差，且预测长 Action Chunk 时自回归 token 数线性暴增导致推理太慢（FAST 通过 DCT + BPE 压缩动作序列可大幅缓解长度问题，但仍受限于离散解码与高频微调精度）。
  - **连续 Action Expert（如 $\pi_0$、SmolVLA）**：VLM 主干负责视觉—语言—状态前缀理解（输出 KV/hidden），轻量级连续 Action Expert 通过 Flow Matching 一次性并行去噪生成整个连续 Action Chunk，保留毫米级连续精度、避免自回归串行瓶颈，更适合 10–50 Hz 真机灵巧/精密操作。
- **常见错误**：
  - 把 SmolVLA 误说成纯自回归离散 token 输出，或混淆 VLM Prefix 与 Action Expert 之间的注意力掩码（Block-wise Causal / Bidirectional Attention）。
- **可选追问**：
  1. 在 SmolVLA / $\pi_0$ 中，VLM Prefix、Proprioception State、Action Chunk 之间的 Attention Mask 通常如何设计？为什么 Action Chunk 内部常用双向注意力而不让 Prefix 看到 Action？
  2. 如果要把双指触觉 token 注入 SmolVLA，你选择注入到 VLM Prefix 还是只喂给 Action Expert？各自有什么利弊？

---

## VLA-002：VLA 动作空间选择（绝对位姿 vs 增量位姿 vs 关节角）与归一化契约

- **题目编号**：`VLA-002`
- **难度**：进阶
- **知识标签**：`Action Space`, `Normalization`, `Coordinate Frame`, `Distribution Shift`
- **考察重点**：
  - 理解绝对 TCP 位姿、相对增量（Delta EEF）与关节空间（Joint Position）在泛化性、误差累积、奇异点与跨本体迁移上的差异。
  - 掌握真机训练与部署中“归一化统计量契约（Mean/Std vs Quantile）”和姿态表示（Euler / Rotvec / 6D Rotation）的工程坑点。
- **参考答案**：
  - **绝对 TCP 位姿**：空间锚定明确、不易漂移，且能直接作为导纳控制平衡位姿 `T_nom`；缺点是对相机/工位重排泛化较弱。
  - **相对增量位姿**：局部泛化强、对工位平移不敏感；缺点是在闭环中易产生漂移累积，且接触受阻时若连续叠加增量容易导致虚拟目标越推越深（Windup）。
  - **关节空间**：无 IK 多解和奇异点风险、适合双臂/灵巧手直接跟踪；缺点是跨机器人本体几乎不可迁移。
  - **姿态表示与归一化**：欧拉角有万向节锁，旋转向量在 $\pm\pi$ 处存在符号跳变（双覆盖），神经网络常需 6D 连续表示或局部小增量校验；此外训练与在线微调必须严格锁定归一化契约（如 quantile/mean-std 版本校验），否则残差尺度与动作边界会完全错位。
- **常见错误**：
  - 忽视旋转向量的 $-\pi / +\pi$ 翻转不连续性，直接对 rotvec 做线性插值或 MSE 回归导致末端突然反转 360°。
- **可选追问**：
  1. 在你的 `MoCo-VLA` 代码里，为什么强调“完整动作不裁剪为 `[-1, 1]`”，并且在线 RL 时必须校验 `actor_parameterization` 和 `residual_scale`？
  2. 如果采用 Mean/Std 归一化，当某一个动作维度在演示数据里几乎不变（std 极小）时，训练和残差叠加会出现什么灾难？

---

## VLA-003：冻结上游 VLA + 表征压缩（RLT）vs 端到端全参微调

- **题目编号**：`VLA-003`
- **难度**：困难
- **知识标签**：`RLT`, `Representation Compression`, `Online RL`, `Catastrophic Forgetting`
- **考察重点**：
  - 分析真机在线 RL（仅 30–50 个 episode）场景下，直接端到端微调十亿级参数 VLA 会面临的灾难性遗忘、显存/推理吞吐瓶颈及样本效率问题。
  - 理解类似 RLT（RL Token）用离线自编码器把变长多模态 Prefix 压缩为固定低维 `z_rl` 的设计动机与潜在信息损失。
- **参考答案**：
  - 真机在线 RL 交互极其昂贵（几十轮，数千步），直接用高频高方差的 TD 梯度更新十亿级 VLM 参数极易摧毁预训练视觉语义表征，且每步反传 VLM 无法满足在线训练吞吐与低延迟推理要求。
  - 将上游触觉增强 SmolVLA 冻结，在离线阶段训练 Transformer Autoencoder（如 `RLTokenEncoder` 将变长 VLM tokens 压缩为单向量 `z_rl ∈ R^960`，`RLTokenDecoder` 以 Teacher-Forcing 重建原序列），在线阶段只训练轻量级 Actor/Critic，可以：（1）保住多模态语义与动作先验；（2）将在线更新压缩到毫秒级、实现极高 UTD Ratio；（3）支持 Replay Buffer 直接存紧凑 `z_rl` 向量而非海量原始图像。
  - **潜在局限**：重建目标（MSE 重建 VLM tokens）是无监督的，无法保证与精密接触强相关的细微几何/触觉线索一定被优先保留在单一 960 维瓶颈向量中——这也是为什么在线阶段仍需额外直连 18 维实时腕力/导纳状态的原因。
- **常见错误**：
  - 只夸压缩“省显存、训练快”，完全没意识到无监督自编码压缩可能丢失高频空间/接触细节（Information Bottleneck 风险）。
- **可选追问**：
  1. 如果不用自编码重建 loss，还可以用什么目标训练 `RLTokenEncoder`（例如动作预测辅助 loss 或接触状态预测辅助 loss）？各有什么利弊？
  2. 既然上游 SmolVLA 已经融合了 AnyTouch2 触觉 token，为什么在线 Actor/Critic 还要额外输入 18 维腕力与导纳状态？

---

## VLA-004：VLA 推理与真机控制的频率解耦（System 2 / System 1）

- **题目编号**：`VLA-004`
- **难度**：进阶
- **知识标签**：`Hierarchical Control`, `Async Inference`, `Real-time`, `System1-System2`
- **考察重点**：
  - 理解大模型低频推理（5–15 Hz）与物理接触高频控制（100–500 Hz）的天然频率鸿沟。
  - 能够设计完整的分层接口（上层规划什么、下层控制什么、安全边界放哪层）。
- **参考答案**：
  - 视觉-语言-动作大模型单次前向通常在 30–150 ms，仅能提供 5–20 Hz 的名义轨迹或动作块；而刚性/半刚性接触中碰撞力在 10–20 ms 内即可飙升至几十牛，绝不能等 VLA 下一帧回来再“躲力”。
  - 因此工程上必须解耦为分层闭环：上层 VLA / 在线 RL 以 10 Hz 输出**名义动作块 + 任务级刚度参数**；中层滚动控制器负责异步排队、过期过滤与平滑插值；底层 100–500 Hz 伺服/导纳环直接接入高频六维力与关节反馈，执行局部柔顺让位、超力硬保护与关节限位拦截。
- **常见错误**：
  - 把“异步推理”当成降低单次模型推理延迟的手段，忽略异步只能隐藏等待空泡（消除停顿），并不能消除观测到执行的真实时间滞后（Sensor-to-Actuator Latency）。
- **可选追问**：
  1. 异步推理下，模型是基于 $t_0$ 时刻观测算出的动作块，在 $t_0 + \Delta t$ 才送达控制器，如果不做时间戳对齐和前缀丢弃，机器人会出现什么运动现象？
  2. 在 `NeroL20-agentic`（PyRUA）中，LLM 决策周期更是秒级（几秒一个 Cell），它是如何与 100 Hz 底层伺服进程协作保证不撞机、不丢状态的？

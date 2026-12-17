# 强化学习与 RLT/VLA 在线强化学习题库（RL & VLA-RL）

> 本题库已完整融合候选人历史关注问题（#04 强化学习基础 20 项 + #05 RLT 与 VLA 强化学习 28 项，共 48 项），分为「第一部分：强化学习基础与前沿算法」与「第二部分：RLT 与 VLA 真机在线强化学习」。

---

## 第一部分：强化学习基础与前沿算法（#04）

### RL-001：MDP 组成、V / Q / Advantage 与 Bellman 方程

- **题目编号**：`RL-001`
- **覆盖原题**：MDP 的基本组成是什么？｜V、Q、Advantage 分别代表什么？｜Bellman 方程如何理解？
- **难度**：基础
- **知识标签**：`MDP`, `Value Function`, `Advantage`, `Bellman Equation`
- **考察重点**：
  - 准确写出 MDP 五元组 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ 及马尔可夫性质。
  - 区分状态价值 $V^\pi(s)$、动作价值 $Q^\pi(s,a)$、优势函数 $A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$，以及 Bellman 期望方程与 Bellman 最优方程的递归自举本质。
- **参考答案**：
  1. **MDP 五元组**：状态空间 $\mathcal{S}$、动作空间 $\mathcal{A}$、状态转移概率 $P(s' \mid s, a)$、奖励函数 $R(s, a, s')$、折扣因子 $\gamma \in [0, 1)$（真机部分可观测时严格属于 POMDP，常通过历史帧/状态窗口近似马尔可夫状态）。
  2. **V / Q / Advantage**：
     - $V^\pi(s) = \mathbb{E}_\pi[\sum_{t=0}^\infty \gamma^t r_t \mid s_0=s]$：从状态 $s$ 出发按策略 $\pi$ 行动的期望折扣回报；
     - $Q^\pi(s, a) = \mathbb{E}_\pi[\sum_{t=0}^\infty \gamma^t r_t \mid s_0=s, a_0=a]$：在状态 $s$ 执行动作 $a$ 后再按 $\pi$ 行动的期望回报；
     - $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$：动作 $a$ 相对当前状态平均水平的**相对好坏**，作为策略梯度的基线减除项可在**不引入偏差**的前提下显著降低梯度方差。
  3. **Bellman 方程**：将长期累计回报拆解为“当前即时奖励 + 折扣后的下一状态未来价值”（递归一致性）：
     $$Q^\pi(s,a) = \mathbb{E}_{s', r}\big[r + \gamma \mathbb{E}_{a'\sim\pi}[Q^\pi(s', a')]\big], \qquad Q^*(s,a) = \mathbb{E}_{s', r}\big[r + \gamma \max_{a'} Q^*(s', a')\big]$$
     它使 TD 学习无需等到整条轨迹结束即可通过一步/多步自举（Bootstrap）在线更新价值估计。
- **常见错误**：
  - 说不清 $A(s,a)$ 为什么减去 $V(s)$ 不会给策略梯度带来偏差（因为 $\mathbb{E}_{a\sim\pi}[\nabla_\theta \log \pi_\theta(a|s) \cdot V(s)] = V(s) \nabla_\theta \sum_a \pi_\theta(a|s) = 0$）。
- **可选追问**：
  1. 真实机器人的动作块（Action Chunk）操作本质上是半马尔可夫决策过程（SMDP）还是 MDP？这会如何影响 Bellman 方程里的折扣因子？
  2. 当 $\gamma$ 设得太大（0.999）或太小（0.8）时，对精密插孔这种 50–100 步稀疏/半稀疏任务分别有什么影响？

---

### RL-002：Actor-Critic、On-policy vs Off-policy 与确定性 vs 随机性 Actor

- **题目编号**：`RL-002`
- **覆盖原题**：Actor 和 Critic 分别起什么作用？｜On-policy 与 Off-policy 有什么区别？｜确定性 Actor 和随机性 Actor 有什么区别？｜DQN 为什么不适合直接处理连续动作空间？
- **难度**：基础
- **知识标签**：`Actor-Critic`, `On-policy vs Off-policy`, `Deterministic vs Stochastic`, `DQN`
- **考察重点**：
  - 准确界定行为策略（Behavior Policy）与目标策略（Target Policy）是否一致。
  - 理解连续动作空间下 DQN 面临的 $\arg\max_a Q(s,a)$ 不可解问题，以及确定性策略梯度（DPG）与随机策略梯度（SPG/重参数化）的适用场景。
- **参考答案**：
  1. **Actor 与 Critic 分工**：Actor 负责在给定状态下输出动作（参数化策略 $\pi_\theta$）；Critic 负责估计当前策略或状态动作的价值（$V_\phi$ 或 $Q_\phi$），为 Actor 提供低方差的更新方向（策略梯度优势项或 $\nabla_a Q$ 确定性梯度）。
  2. **On-policy vs Off-policy**：On-policy（如 PPO、GRPO）要求用于更新的样本必须由**当前最新策略**采集，数据用完即弃、稳定性好但**样本效率低**；Off-policy（如 TD3、SAC、RLT）允许复用 Replay Buffer 中的历史策略数据甚至**离线演示与人工接管数据**，样本效率高得多，是真机在线 RL 的首选，但存在分布偏移与“致命三要素（函数逼近 + 自举 + Off-policy）”引发的不稳定风险。
  3. **确定性 Actor vs 随机性 Actor**：确定性 Actor（DDPG/TD3/RLT）输出确定动作 $a = \mu_\theta(s)$，训练通过链式法则 $\nabla_\theta J = \mathbb{E}[\nabla_a Q(s,a)\nabla_\theta \mu_\theta(s)]$ 直接对动作求导，探索需外加高斯/OU 噪声，更易叠加 BC 正则与有界残差；随机性 Actor（PPO/SAC）输出动作分布 $\pi_\theta(a \mid s)$（如高斯均值和方差），天然内建探索与熵正则，适合多峰/高不确定性环境，但在真机小样本下容易因方差过大抖动。
  4. **DQN 为何不适合连续动作**：DQN 需要在每次动作选择和 Bellman 目标计算中求 $\max_{a \in \mathcal{A}} Q(s, a)$；离散空间只需遍历有限个动作，连续高维空间（如 7 维甚至 70 维动作块）无法枚举最大值，若强行离散化则会遭遇**维度灾难**（每维分 10 份，7 维就是 $10^7$ 个动作）。
- **常见错误**：
  - 把 Off-policy 误说成“离线强化学习（Offline RL）”（Off-policy 仍可在线与环境持续交互，只是更新时可复用旧策略 buffer；Offline RL 则完全禁止环境交互）。
- **可选追问**：
  1. 什么是 RL 中的“致命三要素（Deadly Triad）”？在真机 Off-policy 训练中我们用了哪些工程技巧来压制发散？
  2. 在 RLT/MoCo-VLA 中，如果把确定性 Actor 换成随机性高斯 Actor，BC Loss 和真机安全探索会遇到什么新麻烦？

---

### RL-003：DDPG、TD3、SAC 与 PPO 核心机制对比

- **题目编号**：`RL-003`
- **覆盖原题**：DDPG、TD3、SAC 有什么区别？｜TD3 为什么需要双 Critic？｜为什么 TD3 需要延迟策略更新？｜SAC 的熵正则项有什么作用？｜PPO 的 Clip 机制如何限制策略更新？
- **难度**：进阶
- **知识标签**：`DDPG`, `TD3`, `SAC`, `PPO`, `Entropy`, `Clip`
- **考察重点**：
  - 精准对比 DDPG → TD3 → SAC 的演进脉络与核心公式。
  - 讲清 PPO Clipped Surrogate Objective 如何在正向/负向优势下分别截断策略比率 $r_t(\theta)$。
- **参考答案**：
  1. **DDPG → TD3 → SAC**：
     - **DDPG**：确定性 Actor + 单 Critic + Target Network + 外部探索噪声，最大痛点是连续空间严重的 **Q 值过估计**与超参脆弱。
     - **TD3（Twin Delayed DDPG）** 提出三招根治：（1）**双 Critic（Clipped Double Q）** 目标取 $\min(Q_1', Q_2')$ 抑制 Jensen 不等式导致的正偏置；（2）**延迟策略更新（`policy_delay`）** 让 Critic 多更新几步、价值曲面先准确后再更新 Actor 和 Target 网络，避免 Actor 追逐剧烈震荡的错误 Q 峰；（3）**Target Policy Smoothing** 给目标动作加裁剪噪声，防止 Actor 钻 Q 尖峰空子。
     - **SAC（Soft Actor-Critic）**：基于**最大熵强化学习**框架，采用**随机性策略**（重参数化高斯 + tanh squashing），优化目标为 $\mathbb{E}[\sum \gamma^t (r_t + \alpha \mathcal{H}(\pi(\cdot \mid s_t)))]$。熵正则项 $\alpha \mathcal{H}$ 迫使策略在获得高回报的同时保持尽可能高的随机性，既**自动平衡探索与利用**、防止策略过早坍缩到次优局部解，又提升抗扰动鲁棒性（通常配自适应温度 $\alpha$）。
  2. **PPO Clip 机制**：定义新旧策略概率比 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$，目标为：
     $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\big(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\Big]$$
     - 当 $\hat{A}_t > 0$（好动作）：增大该动作概率有利，但一旦 $r_t > 1+\epsilon$ 即被截断、梯度归零，防止一步迈太大；
     - 当 $\hat{A}_t < 0$（坏动作）：减小该动作概率有利，但一旦 $r_t < 1-\epsilon$ 即被截断、梯度归零，防止把策略推崩；从而用一阶简单裁剪近似 TRPO 的信赖域约束。
- **常见错误**：
  - 写 SAC 时漏掉 `tanh` 压缩动作后的雅可比对数行列式修正项 $\log \pi(a|s) = \log \mu(u|s) - \sum_i \log(1 - \tanh^2(u_i))$。
  - 误以为 PPO 的 Clip 在 $r_t$ 越界时是“施加惩罚拉回来”，实际上是**直接截断目标使越界方向梯度为 0**（不再激励继续外移）。
- **可选追问**：
  1. 在 PPO 里，为什么还要在同一个 On-policy batch 上做多个 epoch 的小批量更新？`clip` 和 `approx_kl` 早停各自扮演什么角色？
  2. TD3 的确定性策略在加了高斯探索噪声后，更新 Critic 时 `action` 存的是加噪后的实际执行动作，那更新 Actor 时用的是什么？

---

### RL-004：Replay Buffer、Target Network 软更新、稀疏/密集奖励与 Reward Shaping

- **题目编号**：`RL-004`
- **覆盖原题**：Replay Buffer 中需要保存哪些信息？｜Target Network 为什么需要软更新？｜稀疏奖励和密集奖励分别有什么问题？｜Reward Shaping 如何避免改变任务目标？
- **难度**：进阶
- **知识标签**：`Replay Buffer`, `Target Network`, `Sparse vs Dense Reward`, `Potential-based Shaping`
- **考察重点**：
  - 完整列举真机块级 RL Replay Buffer 的核心字段（含 `terminated`/`truncated`、`valid_mask`、多模态/接触/来源元信息）。
  - 解释 Target Network 软更新如何打破“移动靶（Moving Target）”振荡，以及基于势能的奖励塑形（Potential-Based Reward Shaping）的理论不变性。
- **参考答案**：
  1. **Replay Buffer 保存内容**：基础元组为 $(s, a, r, s', \text{terminated}, \text{truncated})$；在真机块级 VLA+RL（如 `MoCo-VLA`）中还需保存 `z_rl` / `next_z_rl`、`original_ref_chunk`、`bc_target (ref_chunk)`、`executed_steps`、`valid_mask`、`contact_state`、`stiffness_u`、动作来源（`VLA/RL/HUMAN`）、人工接管边界标志与安全故障标志，并采用 SQLite WAL 等机制支持断电恢复与版本元数据校验。
  2. **Target Network 软更新（Polyak Averaging）**：$\theta' \leftarrow \tau \theta + (1-\tau)\theta'$（典型 $\tau = 0.005$）。因为 TD Target 本身依赖 $Q_{\theta'}(s', a')$，若直接用实时更新的主网络算目标，更新参数的同时目标也在剧烈移动（追逐移动靶），极易引发自举发散；软更新提供缓慢平滑演变的目标锚点。
  3. **稀疏奖励 vs 密集奖励**：
     - **稀疏奖励**（仅成功给 +1）：最忠实于任务目标、无 Reward Hacking；但探索极其困难，真机几十轮交互中如果初始成功率低，几乎采不到正反馈，梯度信噪比极低。
     - **密集奖励**（距离/力/进度塑形）：收敛快、梯度信号密；但极易诱发 **Reward Hacking**（例如为了最小化接触力而彻底不敢接触，或停在孔口刷距离分却不真正插入）。
  4. **Reward Shaping 如何不改变最优策略**：Ng et al. (1999) 证明**基于势能的奖励塑形（PBRS）** $F(s, a, s') = \gamma \Phi(s') - \Phi(s)$ 叠加到原奖励后，沿任意轨迹折叠抵消，**严格保持最优策略不变**；在工程中对非势能辅助惩罚（如超力、平滑惩罚），则需满足：（1）设置合理物理死区（正常操作不扣分）；（2）控制辅助惩罚总幅值严格远小于最终成功回报（如单步惩罚 $10^{-3}\text{–}10^{-2}$ 级 vs 成功 +1.0），避免“不干活最划算”。
- **常见错误**：
  - 构造 PBRS 时漏掉折扣因子 $\gamma$（写成 $\Phi(s') - \Phi(s)$ 在 $\gamma < 1$ 时会导致策略刻意拖延步数刷正势能差！）。
- **可选追问**：
  1. 在 `MoCo-VLA` 中，你的力惩罚并不是严格势能函数，你是怎么设计死区和权重防止策略“为了不扣力分干脆不往孔里插”的？
  2. 为什么真机 Replay Buffer 写入需要校验 `reference_version` 和实验元数据，禁止直接复用旧实验的 Replay？

---

### RL-005：GRPO、Dr.GRPO、RLinf 与真机强化学习样本效率全景

- **题目编号**：`RL-005`
- **覆盖原题**：GRPO 的组内相对优势是什么？｜Dr.GRPO 对 GRPO 做了什么改进？｜RLinf 是算法还是训练框架？｜真机强化学习如何提高样本效率？
- **难度**：进阶
- **知识标签**：`GRPO`, `Dr.GRPO`, `RLinf`, `Sample Efficiency`, `Embodied RL`
- **考察重点**：
  - 准确写出 GRPO 的组内归一化优势公式，理解它省去 Critic 网络的优势与局限。
  - 精准指出 Dr.GRPO 修正 GRPO 中**响应长度偏置（Response-Length Bias）**与**题目难度标准差偏置（Difficulty/Std Bias）**的两大改进。
  - 准确区分 **RLinf**（面向具身智能与 Agent 的大规模分布式 RL 训练基础设施/框架）与具体 RL 算法。
- **参考答案**：
  1. **GRPO（Group Relative Policy Optimization）**：对同一提示/初始状态 $q$ 从旧策略并行采样一组 $G$ 条轨迹 $\{o_1, \dots, o_G\}$ 并分别获得结果奖励 $\{r_1, \dots, r_G\}$，彻底省去与大模型同规模的 Critic 网络，直接用组内标准化奖励作为该条轨迹所有 Token 的相对优势：
     $$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
     再结合 PPO 风格 Clip + KL 惩罚更新策略。
  2. **Dr.GRPO（GRPO Done Right）的两大核心改进**：
     - **消除长度偏置（Length Bias）**：原 GRPO 按每条回答自身长度 $1/|o_i|$ 归一化 loss，导致正确但冗长的回答梯度被压小、而错误且冗长的回答受到的负惩罚也被稀释（变相纵容错误回答越写越长）；Dr.GRPO 改为除以全局固定常数（如最大长度或 batch 总有效 token 归一化），消除长度扭曲。
     - **消除难度/方差偏置（Std Normalization Bias）**：原 GRPO 除以组内 $\text{std}(r)$，导致极简单或极困难的样本（组内奖励几乎一致、$\text{std}$ 极小）被赋予极大梯度权重；Dr.GRPO **去掉了分母的 $\text{std}$ 归一化**，直接用去中心化优势 $\hat{A}_i = r_i - \text{mean}(r)$，使优化更贴近无偏 REINFORCE。
  3. **RLinf 的定位**：**RLinf 是系统级分布式强化学习训练与推理协同框架（Infrastructure / Framework），而非单一数学算法**。它专为大模型与具身智能（VLA / 仿真并行 rollout + GPU 推理 + 训练）设计，通过细粒度宏流程（Macro-flow）调度与弹性资源编排（将仿真环境、Rollout Worker、Actor/Critic 推理与训练节点动态共享/流水化部署到 GPU 集群），大幅消除传统同步 RL 系统的显存空闲与通信气泡，上层可跑 PPO、GRPO 等多种算法。
  4. **真机 RL 提高样本效率的系统方法论**：
     - 预训练先验 + 零初始化有界残差策略（避免从零盲目探索）；
     - 离线演示与人在回路接管（HIL-SERL / RLPD / BC 正则）注入强正向先验；
     - 冻结高维视觉/VLA 主干 + 压缩表征（RLT）配高 UTD Ratio + LayerNorm 防过拟合；
     - 接触感知分层经验回放 + 块级 Action Chunk 缩短有效决策视野；
     - 物理安全边界（变刚度导纳 + 自动重置机制）最大化单位时间有效真机交互。
- **常见错误**：
  - 把 GRPO 盲目套用到真机单臂在线微调（真机无法对完全相同的物理初始状态并行重置 $G=16$ 次做 On-policy 组采样，GRPO 更适合仿真并行 VLA 后训练或 LLM 推理！）。
  - 把 RLinf 误答成一种新的 RL 损失函数。
- **可选追问**：
  1. 在仿真大规模并行环境里用 GRPO 微调 VLA（如 Flow Matching VLA）时，最难处理的数学问题是什么（如何计算连续去噪策略的对数似然 $\log \pi_\theta(a \mid o)$）？
  2. 如果你的真机实验只有 1 台 UR5，为什么 Off-policy 残差 TD3 比 On-policy PPO/GRPO 更现实？

---

## 第二部分：RLT 与 VLA 在线强化学习深挖（#05）

### RL-006：为何 VLA 需要 RL、RLT 核心思想与 `z_rl` 表征压缩动机

- **题目编号**：`RL-006`
- **覆盖原题**：为什么 VLA 已经能够生成动作还需要强化学习？｜RLT 的核心思想是什么？｜为什么需要将 VLM Token 压缩为 z_rl？｜为什么不直接使用全部 VLM Hidden States？｜Transformer Encoder 和 Decoder 如何训练？｜为什么选择 Post-Transformer Hidden States？｜z_rl 的重建损失能够保证任务信息完整吗？
- **难度**：困难
- **知识标签**：`RLT`, `VLA+RL`, `Representation Compression`, `Post-Transformer Hidden States`, `Information Bottleneck`
- **考察重点**：
  - 彻底讲清 VLA 监督微调的天花板（分布偏移、无力控反馈优化、无法超越人类演示）与 RLT 冻结主干 + 压缩表征范式。
  - 精准回答“为什么选 Post-Transformer Hidden States”“自编码器如何用 Teacher-Forcing 训练”以及“重建损失的信息瓶颈局限”。
- **参考答案**：
  1. **VLA 为何还需要 RL**：（1）纯监督模仿学习存在 Covariate Shift，接触密集任务中几毫米误差即可卡滞，且示范数据缺乏卡滞恢复轨迹；（2）人类遥操作无法标注物理柔顺/刚度等隐变量；（3）离线 SFT 难以直接优化真机力安全、成功率、耗时等物理交互目标。
  2. **RLT 核心思想**：不直接用高方差 RL 梯度微调庞大的 VLM/VLA 主干，而是将冻结 VLA 的多模态输出压缩为一个固定维度的低维表征 **`z_rl`**（RL Token，如 960 维），在 `z_rl` + 本体/力觉状态 + VLA 参考动作之上训练轻量级残差 RL 策略，实现真机分钟级高效在线学习。
  3. **为何压缩为 `z_rl` 而不直接用全部 VLM Hidden States**：全部 VLM Hidden States 维度高达 `[L ≈ 500–1000, D ≈ 960–2048]`（单步数百 KB 至数 MB）：（1）Replay Buffer 存几万步将迅速撑爆内存与磁盘；（2）轻量级 MLP Actor/Critic 无法直接吃变长二维序列，若在 RL 内部再加大型 Attention 层会拖慢高 UTD 更新并导致小样本严重过拟合。
  4. **Encoder/Decoder 训练方式**：离线预提取冻结 VLA 的 `vlm_tokens` `[B, L, D_vlm]`；`RLTokenEncoder` 在序列末尾拼 1 个可学习 `[RL]` query token，经多层 Pre-LN Transformer 聚合输出末端向量 `z_rl` `[B, D_rlt]`；`RLTokenDecoder` 以 **Teacher-Forcing + Causal Mask** 输入 `[z_rl, target_0, ..., target_{L-2}]` 自回归重建原始 `[target_0, ..., target_{L-1}]`，用 `masked_mse` 训练；训练完丢弃 Decoder，在线只跑 Encoder。
  5. **为何选择 Post-Transformer Hidden States**：视觉编码器（SigLIP/AnyTouch2）刚输出的浅层特征尚未完成“图像—语言指令—本体状态—双指触觉”之间的跨模态交互融合；经过 VLM Transformer 层之后的 **Post-Transformer Hidden States** 已经完成了跨模态上下文对齐，包含了任务语义聚焦后的决策相关表征。
  6. **重建损失能否保证任务信息完整**：**不能绝对保证！** 无监督 token MSE 重建优化的是“平均方差贡献最大”的特征（往往由大面积背景视觉主导），对只占极少数维度但决定接触成败的高频力/微几何细节存在**信息瓶颈丢失风险**。因此工程上必须：（1）用 Linear Probe / 触觉分类与动作预测检验 `z_rl` 信息留存；（2）在在线 Actor/Critic 中额外直连 18 维实时腕力/导纳状态作为高频旁路补偿。
- **常见错误**：
  - 宣称“只要重建 MSE 降得很低，就 100% 保留了所有精密操作所需信息”。
- **可选追问**：
  1. 如果在训练 `RLTokenEncoder` 时加上一个辅助动作回归 loss 或接触力预测 loss，会改善信息保留吗？同时可能带来什么过拟合风险？
  2. `RLTokenDecoder` 为什么采用带 Causal Mask 的 Teacher-Forcing 自回归重建，而不是直接从 `z_rl` 用 MLP/并行 Query 一次性重建所有 token？

---

### RL-007：RLT 为何选 TD3 风格、输入组成、残差零初始化与 BC/Q 平衡

- **题目编号**：`RL-007`
- **覆盖原题**：为什么 RLT 采用 TD3 风格的算法？｜为什么不直接采用 SAC 或 PPO？｜RLT 的 Actor 和 Critic 分别输入什么？｜为什么 Actor 需要输入 VLA 的参考动作？｜残差动作与直接预测动作有什么区别？｜为什么残差分支需要零初始化？｜BC Loss 和 Q Loss 如何平衡？｜如果 VLA 的参考轨迹本身错误怎么办？
- **难度**：困难
- **知识标签**：`TD3`, `Residual Actor`, `Zero-Init`, `BC+Q Loss`, `Reference Trajectory`
- **考察重点**：
  - 结合真机小样本安全约束解释 TD3 相对 PPO/SAC 的工程优势。
  - 精确说出 `RLTChunkActor` 与 `RLTTwinCritic` 的输入张量差异、残差零初始化的意义、梯度比 `gBC/gQ` 监控以及参考轨迹出错时的容错边界。
- **参考答案**：
  1. **为何选 TD3 而非 PPO / SAC**：
     - 不用 **PPO**：On-policy 丢弃历史数据，无法高效复用离线演示和人工接管，样本效率差一个数量级；
     - 不用 **SAC**：随机策略的高斯采样探索在 70 维连续动作块真机上容易引发高频随机抖动与安全风险，且最大熵正则会持续把动作推离 VLA 安全先验（而残差任务只需要围绕先验做小幅受控探索）；
     - **TD3 风格**（确定性有界残差 + 双 Critic + 延迟更新 + 目标平滑 + BC 正则）最契合“高样本效率 + 稳态贴近 VLA 流形 + 可控小幅探索”。
  2. **Actor 与 Critic 输入**：
     - **Actor**：`z_rl` (960) + `state_norm` (6) + 原始 VLA `ref_chunk` (10×7=70) + `ContactEncoder(contact_state)` (64) → 输出完整动作 `action = ref_chunk + residual_scale * tanh(raw_delta)` 与三轴刚度 `stiffness_u` (3)；
     - **Critic**：`z_rl` + `state_norm` + **实际执行完整动作块** `executed_action_chunk` (70) + `ContactEncoder(contact_state)` + `stiffness_u` (3) → 输出 $(Q_1, Q_2)$。注意 Critic 吃的是**完整执行动作**而非残差，这样离线演示、人工接管和不同版本策略产生的动作都在同一动作语义空间下被统一估值！
  3. **为何输入 VLA 参考动作 & 残差 vs 直接预测**：直接预测需要从零学习整条 70 维轨迹，小样本极难收敛；以 VLA 参考动作作输入与基底，网络只需学习“在当前视触觉接触状态下该往哪微调几毫米”，把复杂度从“学完整技能”降维为“学局部纠偏”。
  4. **零初始化的作用**：将残差输出层和刚度输出层末层权重与偏置初始化为 0，使得第 0 步更新时 `raw_delta = 0, stiffness_u = 0`，策略输出**严格退化为冻结 VLA 先验 + 安全基准刚度 `k_base`**，杜绝随机初始化导致的第一轮真机撞机。
  5. **BC Loss 与 Q Loss 平衡**：联合损失 `bc_weight * masked_MSE(action, bc_target) - Q + k_anchor * mean(u^2)`。不能只看 loss 数值，必须实时监控动作处的梯度范数比 `grad_bc_q_ratio = ||∇_a L_BC|| / ||∇_a (-Q)||`（如控制在 `0.1 ~ 10` 健康区间）与 `|Δa|`、人工越界率 `oob`：比值过高则 BC 锁死残差，过低则脱离安全流形。
  6. **如果 VLA 参考轨迹本身错误怎么办**：
     - **小幅系统性偏差**（例如孔位偏了 3–5 mm、插角偏了几度）：只要偏差落在 `residual_scale` 包络内，残差 RL 联合人工接管 BC + Q 梯度可以完全纠偏；
     - **大幅根本性错误**（例如完全抓错物体、方向反了超出 `residual_scale`）：需通过 `bc_out_of_bounds_fraction` 告警识别，此时单靠有界残差已到天花板，应先回流收集到的纠偏数据微调上游 VLA 再做在线残差 RL。
- **常见错误**：
  - 误以为 Critic 输入的是 `raw_delta`（会导致人工接管样本无法直接输入 Critic 估值，且一旦 VLA 参考漂移，相同 `raw_delta` 物理含义会改变）。
- **可选追问**：
  1. 如果 `bc_target` 来自人工接管，`Actor` 计算 BC Loss 时输入给 Actor 的 `ref_chunk` 是原始 VLA 规划还是人工动作？为什么？
  2. 为什么在 `MoCo-VLA` 里训练早期要设置按轮 Warmup（先只训 Critic / 刚度探索 Warmup，再放开完整在线更新）？

---

### RL-008：VLA 50 步 vs RL 10 步对齐、块级 Bellman Target、末尾截断与 `valid_mask`

- **题目编号**：`RL-008`
- **覆盖原题**：VLA 输出50步，RL只优化10步，如何对齐？｜Action Chunk 对应的 Bellman Target 如何计算？｜10步动作块的折扣因子如何处理？｜不足10步的末尾窗口如何参与训练？｜valid_mask 有什么作用？
- **难度**：进阶
- **知识标签**：`Horizon Alignment`, `Chunk Bellman Target`, `Discount Factor`, `valid_mask`, `Variable Length`
- **考察重点**：
  - 讲清“长视野规划（50 步）+ 短窗口执行与残差优化（前 10 步）”的时间窗口对齐策略。
  - 写出带 `valid_mask` 和 `executed_steps` 的精确变长块级 TD Target 公式。
- **参考答案**：
  1. **50 步 vs 10 步对齐**：VLA 训练时预测 50 步（以 10 Hz 计为 5 秒）有利于模型捕获长程几何意图；但真机闭环每执行 **10 步（1 秒）**即重新观测并刷新推理，因此 RL 仅截取当前窗口起点 VLA 规划的**前 10 步**作为 `original_ref_chunk` 进行残差优化与实际下发执行（第 11–50 步被下一次 10 Hz 块推理刷新覆盖，不进入本次执行）。
  2. **块级 Bellman Target 与折扣处理**：设块最大长度为 $H=10$，实际有效执行步数为 $n \in [1, 10]$，块内每步获得单步奖励 $r_0, \dots, r_{n-1}$，则：
     $$y = \sum_{i=0}^{n-1} \gamma^i r_i + \gamma^n (1 - \mathbb{I}_{\text{terminated}}) \min_{j=1,2} Q_{\text{target}}(s_{t+n}, a'_{t+n}, u'_{t+n})$$
     关键点：Bootstrap 项乘的是**实际执行步数对应的折扣 $\gamma^n$**，而不是固定 $\gamma^1$ 或固定 $\gamma^{10}$。
  3. **不足 10 步的末尾窗口（如提前成功、安全停机或第 4 步被人工接管）**：不丢弃这些最宝贵的边界/终止样本！将其右侧零填充（Zero-padding）到固定张量形状 `[10, 7]`，记录真实 `executed_steps = n`，并用连续 bool 前缀 `valid_mask = [True]*n + [False]*(10-n)` 标记有效部分。
  4. **`valid_mask` 的四重作用**：（1）在 `chunk_td_target` 中屏蔽无效后缀的奖励累加；（2）在 `masked_mse` 计算 BC Loss 时仅对有效步求平均（防止 padding 0 拉偏动作预测）；（3）在将 Actor 输出送入 Critic 求 Q 梯度时做 `action * mask[..., None]` 对齐存储契约；（4）校验日志与越界率统计分母只计有效步。
- **常见错误**：
  - 直接丢弃不足 10 步的末尾窗口（这会直接把任务成功奖励 +1 和安全故障/接管惩罚全丢掉，RL 彻底学不到东西！）。
  - 忘记把 `terminated` 和 `truncated` 区分开（时间截断必须继续 bootstrap）。
- **可选追问**：
  1. 如果一个动作块执行到第 6 步就被人工接管了，你在 Replay Buffer 里采用“按控制时间构建重叠窗口”还是“非重叠块切分”？重叠滑动窗口会带来什么样本相关性与数据增广收益？
  2. 在 `MoCo-VLA` 里，步内 200 Hz 腕力峰值是如何汇总到这 10 步（10 Hz）每一步的 `rewards[i]` 里的？

---

### RL-009：人工接管入库、策略保护、有限真机交互提升、接触分层回放与因果消融验证

- **题目编号**：`RL-009`
- **覆盖原题**：人工接管的数据应该如何写入 Replay Buffer？｜人工接管时策略输出的动作是否参与训练？｜在线强化学习初期策略很差怎么办？｜如何避免强化学习破坏原有 VLA 能力？｜如何通过有限的真机交互提升策略性能？｜如何验证性能提升来自强化学习而非额外数据？｜如何设计接触感知的分层经验回放？｜如何避免稀缺接触样本被大量自由空间数据淹没？
- **难度**：困难
- **知识标签**：`Human-in-the-Loop`, `Intervention`, `Stratified Replay`, `Causal Ablation`, `Safety`
- **考察重点**：
  - 讲透人工接管片段的 Transition 构造（`bc_target`、`original_ref_chunk`、`policy_to_human_boundary` 惩罚、动作来源标注）。
  - 设计严密的消融实验（对照纯 HG-DAgger / 在线 BC）以科学证明增益来自 RL 价值优化而非单纯“多喂了 40 轮数据”。
- **参考答案**：
  1. **人工接管数据入库与策略动作处理**：
     - 人工接管期间，实际下发给机器人的安全人工动作写入 `action_chunk` 和 `bc_target (ref_chunk)`，`source` 标为 `HUMAN`（或混合窗口标 `MIXED`）；但窗口起点的 `original_ref_chunk` **仍须补算为该时刻原始冻结 VLA 的参考规划**！
     - 策略在接管期间未执行的动作**不作为执行动作入库**；但在“策略自主 → 人工被迫接管”的**切换边界窗口**（`policy_to_human_boundary = True`），记录的是策略自己执行到出错前那一刻的动作，并施加负向接管代价（如 `-0.25`），明确告诉 Critic“策略刚干的事逼得人类不得不救场，Q 值应该低”。
  2. **在线初期策略差 & 防破坏原有 VLA 能力**：
     - 零初始化残差 + 冻结 VLA/AnyTouch2/RLT Encoder，保证第 0 轮起点即等于基线 VLA 而不比基线更差；
     - 初期先做 Critic Warmup（先收集并更新 Critic，待 Q 稳定后再放开 Actor 更新）；
     - 用有界 `residual_scale * tanh` + BC 流形约束 + 梯度裁剪 + 阶段性权重留档，并由底层高频导纳/超力停机兜底物理安全。
  3. **有限真机交互提效 & 接触感知分层回放**：
     - 精密操作中大量步数是无接触的自由空间，均匀采样会淹没稀缺接触帧；
     - 设计三桶分层采样（如 `contact_pos` 40% / `contact_neg` 30% / `free_space` 30%）：无接触入 `free_space`；有接触且触发接管边界/安全故障/最终失败入 `contact_neg`；有接触且人工救回或最终成功入 `contact_pos`（回合结束时按真实成败动态回溯更新桶归属）。保证每个训练 batch 都同时具备清晰的正负接触对比信号。
  4. **如何证明提升来自 RL 而非“多看了 40 轮额外数据”**（高频压力面试杀手锏！）：
     - **对照 1（Online BC / HG-DAgger Baseline）**：使用**完全相同的 40 轮真机交互预算与人工接管流程**，仅关闭 Critic 的 `-Q` 项（只跑 BC 更新），对比成功率、接管率与峰值侧向力；
     - **对照 2（离线同数据 SFT VLA）**：将这 40 轮收集到的成功/接管数据直接拿去继续 SFT 上游 VLA，对比性能；
     - **对照 3（刚度与奖励消融）**：由于人工接管数据根本没有刚度标签，纯 BC 无法学出“轴向偏硬、横向柔顺”的各向异性刚度规律，而 RL 组自发涌现该规律并把峰值侧向力压降 64%——这是收益明确来自 RL 交互回报优化的铁证。
- **常见错误**：
  - 面对“你多跑了 40 轮带人工接管的真机，怎么证明不是 HG-DAgger 的功劳”时答不上对照实验设计。
  - 把“有接触但最终失败的策略轨迹”和“有接触且成功的轨迹”混在同一个接触桶里，导致正负例比例失衡。
- **可选追问**：
  1. 如果在 40 轮在线训练里，前 15 轮几乎每轮都靠人工接管救回，后 25 轮几乎完全自主成功，随着训练推进三桶的采样权重（0.4/0.3/0.3）保持固定好，还是动态退火更好？
  2. 如果发现某批在线训练中 `contact_neg` 桶里全都是人工接管边界、却没有任何自然失败/过力样本，对 Critic 估值有什么潜在偏差？

# 强化学习与在线真机 RL 题库（Reinforcement Learning）

> 题库约定：覆盖 Actor-Critic、TD3/SAC、离线/在线混合 RL（RLPD / HIL-SERL / 残差 RL）、Q 过估计与样本效率优化。

---

## RL-001：Twin Critic 缓解 Q 过估计、Target Policy Smoothing 与延迟策略更新

- **题目编号**：`RL-001`
- **难度**：基础
- **知识标签**：`TD3`, `SAC`, `Overestimation Bias`, `Twin Critic`, `Bellman Backup`
- **考察重点**：
  - 从 Jensen 不等式 $\mathbb{E}[\max_a Q(s, a)] \ge \max_a \mathbb{E}[Q(s, a)]$ 解释连续动作 Actor-Critic 的 Q 值过估计成因。
  - 掌握 Clipped Double Q（$\min(Q_1', Q_2')$）、Target Policy Smoothing（对 $a'$ 加裁剪高斯噪声）和 Delayed Policy Update（`policy_delay`）各自的作用。
- **参考答案**：
  - 函数逼近误差叠加 `max` / 梯度上升会系统性放大正向估计误差，并通过 Bellman 自举不断传播，导致 Actor 利用 Q 函数中的虚假高估峰值（Exploitation of Q-function errors），在真机上表现为危险的极端动作。
  - 应对机制：（1）**Twin Critic** 在计算 TD target 时取 $\min(Q_{\theta_1'}, Q_{\theta_2'})$ 抑制正偏置；（2）**Target Policy Smoothing** 在计算下一状态动作（或刚度 `next_u`）时注入裁剪噪声，平滑 $Q$ 曲面、防止 Actor 钻尖峰空子；（3）**Delayed Policy Update** 与 Target Network 软更新（EMA $\tau$）确保 Critic 误差先收敛再更新 Actor。
- **常见错误**：
  - 只记得“取两个 Q 的最小值防过估计”，忘了说明 `policy_delay` 和 Target 噪声各自解决什么问题，或把 Twin Critic 误认为只是为了减小方差。
- **可选追问**：
  1. 在 `MoCo-VLA` 的 `learner.py` 中，Target Policy Smoothing 只加在了 `next_u`（刚度）上而没有加在 `next_action`（70 维动作块）上，背后的考量是什么？
  2. 如果在线真机训练中发现 `q_std` 趋近于 0（Q 值塌缩为常数）或者 `q_mean` 飙升超过合理折扣回报上界，分别是什么原因？怎么排查？

---

## RL-002：Action-Chunked RL 的变长步数 TD Target 与 Terminated vs Truncated

- **题目编号**：`RL-002`
- **难度**：进阶
- **知识标签**：`Action Chunking RL`, `N-step TD`, `Terminated vs Truncated`, `Bootstrap`
- **考察重点**：
  - 写出块级（Chunk-level）RL 在提前中断（如人工接管、安全故障、任务成功）时的变长 $n$-step TD Target 公式。
  - 严格区分环境真终止（`terminated`）与时间上限/接管截断（`truncated`）对 Bootstrap 项的影响。
- **参考答案**：
  - 设当前动作块最大长度为 $H$，实际有效执行步数为 $n \in [1, H]$（由连续前缀 `valid_mask` 标记），则块级 TD Target 为：
    $$y = \sum_{i=0}^{n-1} \gamma^i r_i + \gamma^n (1 - \mathbb{I}_{\text{terminated}}) \min_{j=1,2} Q_{\text{target}}(s', a', u')$$
  - **关键区别**：只有真正到达吸收态（任务成功或安全故障终止，`terminated=True`）时未来价值才为 0、禁止 bootstrap；如果是到达最大步数截断（`truncated=True`），物理状态本身并未失去继续获得回报的潜力，**必须保留 bootstrap**，否则会人为破坏马尔可夫性并低估接近回合末尾的状态价值。
- **常见错误**：
  - 用单一的 `done = terminated or truncated` 全部关掉 bootstrap。
  - 在提前中断（$n < H$）时仍错误使用固定折扣 $\gamma^H$，而不是实际执行步数 $\gamma^n$。
- **可选追问**：
  1. 在线真机中，当策略执行动作块到第 4 步被人工接管打断时，这个 Transition 的 `executed_steps`、边界惩罚 `policy_to_human_boundary` 以及 `next_state` 应该如何构建？
  2. 如果在 Off-policy 经验回放里用 $n$-step TD（如 $n=10$），随着策略更新，旧策略产生的多步回报存在 Off-policy 偏差，为什么在残差 VLA+RL 中通常依然可行？

---

## RL-003：真机在线 RL 的样本效率：残差先验 + BC 正则 + 高 UTD + 分层回放

- **题目编号**：`RL-003`
- **难度**：困难
- **知识标签**：`Residual RL`, `RLPD`, `HIL-SERL`, `BC Regularization`, `UTD Ratio`
- **考察重点**：
  - 解释为什么传统从零开始的在线 RL 需要数万轮交互，而结合预训练先验与人在回路的真机 RL 能在 30–50 轮（~35 分钟）内收敛。
  - 理解 `bc_weight` 与 Q 梯度之间的博弈（Gradient Conflict / Domination），以及接触感知分层采样的作用。
- **参考答案**：
  - 四大加速支柱：（1）**零初始化有界残差策略**：初始输出严格等于 VLA 先验，跳过无效随机探索且保障真机初始安全；（2）**离线演示/人工接管 + BC 约束**：把策略限制在可行流形附近，显著压缩有效探索空间；（3）**高 UTD Ratio + 轻量级网络**：冻结上游视觉编码器后，每采少量真机样本即可做多步梯度更新（常配合 LayerNorm / 梯度裁剪防过拟合）；（4）**接触感知分层回放**：精密操作中 70%–80% 是无信息的自由空间帧，若均匀采样，稀缺的高力接触正负样本会被淹没；按 `contact_pos / contact_neg / free_space` 固定比例采样能确保 Critic 在每个 batch 都同时见到“成功接触”与“过力/接管反例”。
- **常见错误**：
  - 把 BC 权重设成固定经验值却不监控梯度比例，导致 `gBC >> gQ`（策略被 BC 锁死，残差趋零）或 `gQ >> gBC`（策略脱离安全流形剧烈抖动）。
- **可选追问**：
  1. 什么是 Primacy Bias（首因偏差）？高 UTD 训练早期过拟合少量初期失败样本时，常见的应对措施有哪些（如 LayerNorm、Reset、Dropout、Weight Decay）？
  2. 如果 `contact_neg` 桶里长期没有样本（例如策略一直很保守没触发过力），Critic 学到的刚度偏好可能会偏向哪里？

---

## RL-004：无人工标注变量（如可变刚度）的解耦 RL 学习

- **题目编号**：`RL-004`
- **难度**：困难
- **知识标签**：`Variable Impedance RL`, `Decoupled Actor`, `Reward Shaping`, `Credit Assignment`
- **考察重点**：
  - 分析为什么人工遥操作几乎无法直接标注“每一刻三轴最优刚度值”。
  - 解释“运动受 BC + Q 双监督，刚度仅受 Q + 锚定正则监督”的解耦机制，以及奖励函数中如何避免刚度出现平凡退化解（全变最软或全变最硬）。
- **参考答案**：
  - 人类遥操作只能演示期望位置/动作，无法显式标注 $K_x, K_y, K_z$；因此 Actor 损失中 BC 项只作用于动作分支 `action`，而刚度分支 `u` 没有 BC 监督，仅通过联合 Critic $Q(s, a, u)$ 的梯度和弱锚定正则 `k_anchor_weight * mean(u^2)` 学习。
  - **防平凡解的关键在奖励对抗平衡**：如果只有超力惩罚而没有任务完成/跟踪滞后约束，策略会“作弊”把所有轴刚度拉到 `k_min`（极度软塌，虽无大接触力但根本插不进去）；反之若只给稀疏成功奖励，策略会拉高刚度硬顶导致巨大侧向力。通过**轴向/横向差异化超力惩罚 + 成功回报 + 导纳滞后/欠力约束**，系统才会自发涌现“轴向偏硬推进、横向柔顺对准”的各向异性刚度规律。
- **常见错误**：
  - 只讲“加超力惩罚就能学会柔顺”，忽略如果缺乏推进/成功/滞后约束，最柔顺的策略其实是“彻底软掉不动”这一 Reward Hacking 漏洞。
- **可选追问**：
  1. 在线阶段人工突然接管时，为什么必须瞬间将刚度回退到基准刚度 `k_base`？并且这条人工接管样本里的 `stiffness_u` 应该如何记录进 Replay Buffer？
  2. 如果任务从垂直插孔换成需要一定法向压紧力的白板擦拭，你的奖励设计和刚度规律预期会发生什么变化？

# 模仿学习题库（Imitation Learning）

> 题库约定：覆盖 BC、DAgger、Action Chunking（ACT）、Diffusion Policy、Flow Matching 等核心模仿学习范式。

---

## IL-001：Behavior Cloning 的 Covariate Shift 与复合误差推导

- **题目编号**：`IL-001`
- **难度**：基础
- **知识标签**：`Behavior Cloning`, `Covariate Shift`, `Compounding Error`, `DAgger`
- **考察重点**：
  - 清晰说明 BC 在测试时状态分布偏移（$p_{\pi}(s) \neq p_{\pi^*}(s)$）导致误差随时间步长 $T$ 呈 $O(\epsilon T^2)$ 增长的机理。
  - 对比 DAgger / HG-DAgger、Action Chunking、噪声注入与在线残差 RL 在缓解复合误差上的本质差异。
- **参考答案**：
  - BC 假设样本独立同分布（i.i.d.），在专家轨迹分布 $d_{\pi^*}$ 上最小化单步误差 $\epsilon$；但真机闭环执行中，策略的微小偏差会把机器人带入未见状态（OOD），在 OOD 状态下误差进一步放大。若每步以概率 $\epsilon$ 偏离并在剩余步长产生最坏代价，累计期望误差上界为 $O(\epsilon T^2)$。
  - 缓解思路：（1）**Action Chunking** 将有效决策视野从 $T$ 缩短为 $T/k$，直接降低开环决策次数与高频漂移；（2）**HG-DAgger / 人在回路接管** 在策略真实访问到的偏移状态上采集专家纠偏动作，把训练分布拉向 $d_\pi$；（3）**在线 RL** 通过真实环境交互与奖励反馈，学会从接触失误/偏移状态主动恢复。
- **常见错误**：
  - 把“复合误差”仅归因于过拟合或数据量少，说不出“训练分布 vs 执行分布不匹配”的数学本质。
  - 忽略在接触密集装配任务中，纯视觉 BC 即使加数据，也很难从几毫米卡滞状态恢复，因为专家演示里极少包含卡滞—逃逸轨迹。
- **可选追问**：
  1. HG-DAgger 在线采集人工接管数据时，如果只保留人工接管片段而不保留策略自主片段做对比，会出现什么新问题？
  2. 在 `MoCo-VLA` 的在线训练里，人工接管片段的 BC 目标与 Actor 的参考输入分别用的是什么？为什么不能把参考输入也换成人工动作？

---

## IL-002：Action Chunking 的优缺点、Temporal Ensembling 与真机反应滞后

- **题目编号**：`IL-002`
- **难度**：进阶
- **知识标签**：`Action Chunking`, `ACT`, `Temporal Ensembling`, `Reactivity`
- **考察重点**：
  - 理解 Action Chunking 解决多模态停顿（idle/hesitation）与非马尔可夫人类示教的作用。
  - 分析 Chunk 长度 $H$ 和执行步数 $k$ 在“轨迹平滑性”与“接触响应速度”之间的核心权衡。
- **参考答案**：
  - 人类遥操作数据存在大量非马尔可夫停顿、速度变化与多解路径。预测一段长度为 $H$ 的未来动作块（如 $H=10\text{–}50$）可以捕获时序一致性、避免单步预测在两个模态之间来回震荡，同时显著减少误差累积步数。
  - 若完全开环执行长 Chunk，遇到突然接触、工件滑动或定位偏差时无法及时纠偏；若用 Temporal Ensembling（对重叠预测做指数加权平均），虽然平滑但会把多模态动作平均掉（导致接触边缘“和稀泥”）并引入等效相位滞后。
  - 工程上常采用 **Receding Horizon Control（滚动时域，预测 $H$ 步但只执行前 $k$ 步或结合异步刷新）+ 底层高频力控/导纳内环**，让上层低频管语义规划、下层高频管瞬态接触柔顺。
- **常见错误**：
  - 认为 Chunk 越长越好或 Temporal Ensembling 在所有接触任务都有效，忽视其对多模态分布的均值化破坏和响应延迟。
- **可选追问**：
  1. 如果你的底层导纳控制跑在 200–500 Hz，上层 VLA/RL 动作块跑在 10 Hz（每次发 10 步即 1 秒），在执行到第 3 步时发生强烈侧向卡滞，系统是靠哪一层先响应的？
  2. 异步推理下，新旧两个 Action Chunk 衔接处如果存在位置跳变，怎么在工程上做平滑过渡与过期动作过滤？

---

## IL-003：MSE BC vs Diffusion Policy vs Flow Matching

- **题目编号**：`IL-003`
- **难度**：进阶
- **知识标签**：`Diffusion Policy`, `Flow Matching`, `Multimodal Action Distribution`, `ODE`
- **考察重点**：
  - 解释为什么确定性 L1/MSE 回归在多模态动作分布（例如向左绕开或向右绕开障碍物）下会输出无效均值。
  - 对比 DDPM/DDIM 扩散策略与 Conditional Flow Matching（如 Rectified Flow / $\pi_0$ / SmolVLA）的训练目标、采样步数与推理速度差异。
- **参考答案**：
  - 在多峰条件分布 $p(a \mid o)$ 下，最小化 MSE 的最优解是条件期望 $\mathbb{E}[a \mid o]$，该均值可能落在两个可行模式之间的不可行区域（例如直接撞上障碍物）。
  - Diffusion Policy 通过学习噪声预测 $\epsilon_\theta(a_t, o, t)$ 建模任意复杂的多模态动作分布，但标准扩散路径弯曲，常需较多去噪步数（DDIM 一般 10–20 步）。
  - Conditional Flow Matching（如线性插值 $a_t = (1-t)a_0 + t a_1$，目标速度场 $v_t = a_1 - a_0$）直接回归从高斯噪声到真实动作块的直线速度场，路径更直，通常 5–10 步 Euler 积分即可生成高质量动作块，训练目标更简洁且对推理延迟更友好。
- **常见错误**：
  - 混淆噪声预测（$\epsilon$-prediction）、数据预测（$x_0$-prediction）和速度场预测（$v$-prediction）的数学形式。
  - 误以为 Flow Matching 在线微调可以直接无痛对多步 ODE 求梯度做标准 PPO/SAC，忽略了多步去噪反向传播梯度不稳定、显存大以及难以计算精确对数似然 $\log \pi(a \mid s)$ 的痛点。
- **可选追问**：
  1. 正因为对 Flow Matching / Diffusion VLA 直接做端到端在线 RL 很难算精确 $\log \pi$ 且容易破坏预训练先验，你认为“冻结 VLA + 低维压缩表征 + 残差 Actor”相比直接微调扩散去噪网络有哪些优缺点？
  2. Flow Matching 中时间步 $t \in [0, 1]$ 的采样分布（如 Beta 分布 vs 均匀分布）为什么会影响真机动作精度？

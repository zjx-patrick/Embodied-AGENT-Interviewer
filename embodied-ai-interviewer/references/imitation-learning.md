# 模仿学习与生成式策略题库（Imitation Learning & Generative Policies）

> 本题库已完整融合候选人历史关注问题（#02 共 18 项），覆盖 BC、ACT、Diffusion Policy、Flow Matching、DAgger/RECAP/RLT 等核心范式。

---

## IL-001：Behavior Cloning 原理与模仿学习的分布偏移（Covariate Shift）

- **题目编号**：`IL-001`
- **覆盖原题**：Behavior Cloning 的基本原理是什么？｜模仿学习为什么存在分布偏移？
- **难度**：基础
- **知识标签**：`Behavior Cloning`, `Covariate Shift`, `Compounding Error`, `OOD`
- **考察重点**：
  - 讲清 BC 将序列化控制问题转化为监督学习 $\min_\theta \mathbb{E}_{(s,a)\sim D_{\text{demo}}}[\mathcal{L}(\pi_\theta(s), a)]$。
  - 从状态访问分布失配 $d_{\pi_\theta}(s) \neq d_{\pi^*}(s)$ 推导误差随时间步 $T$ 按 $O(\epsilon T^2)$ 滚雪球累积的机理。
- **参考答案**：
  1. **BC 原理**：把专家演示轨迹拆成 $(o_t, a_t)$ 样本对，在 i.i.d. 假设下用最大似然 / MSE / 扩散去噪等监督损失拟合条件策略 $\pi_\theta(a_t \mid o_t)$。
  2. **分布偏移成因**：训练阶段状态完全来自专家分布 $d_{\pi^*}$；真机闭环测试时，策略的每一步输出都会改变下一个环境状态 $s_{t+1} \sim P(\cdot \mid s_t, \pi_\theta(s_t))$。微小单步误差 $\epsilon$ 会把机器人推向专家从未到过的 OOD 区域；策略在 OOD 区域犯更大错误、越偏越远，导致总误差呈二次方 $O(\epsilon T^2)$ 累积（且在接触任务中一旦卡滞，专家演示里几乎没有“卡滞恢复”样本）。
- **常见错误**：
  - 把分布偏移简单等同于“训练集太小过拟合”，未指出闭环反馈导致的状态分布自演化本质。
- **可选追问**：
  1. 同样是缓解分布偏移，为什么“在演示采集时故意加入微扰后人工拉回”和“Action Chunking”分别从不同角度起作用？
  2. 什么情况下即使采集了 1000 条高质量专家演示，纯 BC 仍然很难做好 1 mm 精密插孔？

---

## IL-002：ACT 完整网络架构、CVAE 作用与训练/推理潜变量差异

- **题目编号**：`IL-002`
- **覆盖原题**：ACT 的完整网络结构是什么？｜ACT 为什么使用 CVAE？｜ACT 训练和推理时的潜变量有什么区别？
- **难度**：进阶
- **知识标签**：`ACT`, `CVAE`, `Transformer Encoder-Decoder`, `Multimodal Action`
- **考察重点**：
  - 清晰画出 ACT 的 3 大组件（CVAE Encoder、Transformer Encoder、Transformer Decoder）及输入输出流。
  - 解释人类演示的多模态/随机风格如何通过 CVAE 潜变量 $z$ 建模，避免 L1/L2 回归输出“平均无效轨迹”，并准确区分训练与推理时 $z$ 的取值。
- **参考答案**：
  1. **ACT 完整结构**：
     - **CVAE Encoder（仅训练用）**：Transformer Encoder，输入 `[CLS]` token + 当前关节状态 $q_t$ + 真实未来动作块 $a_{t:t+k}$，输出风格潜变量分布 $(\mu, \log\sigma^2)$，经重参数化采得 $z \in \mathbb{R}^{d_z}$。
     - **Policy Transformer Encoder**：输入多视角图像经 ResNet/ViT 提取的特征（加 2D 位置编码）+ 当前关节状态 $q_t$ + 潜变量 $z$，融合多模态上下文。
     - **Policy Transformer Decoder**：输入 $k$ 个固定位置查询（Action Queries），经 Cross-Attention 读取 Encoder 特征，一次性并行输出未来 $k$ 步动作块 $\hat{a}_{t:t+k}$，用 L1 重建损失 + $\beta \cdot D_{\text{KL}}(q(z|a, q) \| \mathcal{N}(0, I))$ 联合训练。
  2. **为什么用 CVAE**：同一观测下人类可能有时偏左绕、有时偏右绕、或速度节奏不同（多模态分布）。如果不加 $z$ 直接用 L1/MSE 回归，策略会学出两种路径的“平均轨迹”而撞毁；引入 $z$ 把“本次演示的风格/模态”喂给解码器，让解码器在给定 $(o, z)$ 下只需做确定性单峰重建。
  3. **训练 vs 推理潜变量**：训练时 $z$ 由 CVAE Encoder 偷看真实动作块采样而来；**推理时丢弃 CVAE Encoder，直接把 $z$ 固定设为先验均值 $0$（全零向量）**，使输出确定且平滑（若每次随机采 $z$，会导致相邻时间步在多个风格间来回跳变抖动）。
- **常见错误**：
  - 误以为推理时也需要运行 CVAE Encoder，或者误以为推理时每步都从 $\mathcal{N}(0, I)$ 随机采样 $z$。
- **可选追问**：
  1. 如果推理时 $z$ 恒为 0，那 ACT 在面对高度对称的双峰任务（如严格 50% 向左、50% 向右）时，真的彻底解决了多模态崩塌吗？相比 Diffusion Policy 的随机去噪有何局限？
  2. ACT 为什么选用 L1 Loss 而不是 MSE Loss 做动作块重建？

---

## IL-003：Action Chunking、Temporal Ensemble 与动作块长度权衡

- **题目编号**：`IL-003`
- **覆盖原题**：Action Chunking 为什么有效？｜Temporal Ensemble 是如何实现的？｜动作块长度如何影响推理速度和闭环能力？
- **难度**：基础
- **知识标签**：`Action Chunking`, `Temporal Ensemble`, `Receding Horizon`, `Reactivity`
- **考察重点**：
  - 讲清 Action Chunking 从误差累积步数（$T \to T/k$）与非马尔可夫停顿建模两方面的收益。
  - 写出 Temporal Ensemble 的指数衰减加权公式，并分析块长 $k$ 对推理频次、轨迹平滑度与接触响应速度的权衡。
- **参考答案**：
  1. **Action Chunking 有效原因**：（1）有效决策视野缩短 $k$ 倍，大幅削减复合误差；（2）天然捕获人类演示中的非马尔可夫局部时序（如短暂停顿、加减速过渡），消除单步策略在停顿处卡死不动的问题。
  2. **Temporal Ensemble 实现**：若每步 $t$ 都推理出一个长度 $k$ 的动作块，则在当前时刻 $t$ 共有来自 $t, t-1, \dots, t-k+1$ 时刻的最多 $k$ 个对当前步的预测值 $a_t^{(i)}$；对其施加指数衰减权重 $w_i = \exp(-m \cdot i)$（$i$ 为预测的陈旧程度，$m>0$ 越大越信任最新预测），加权平均 $\hat{a}_t = \frac{\sum_i w_i a_t^{(i)}}{\sum_i w_i}$ 作为执行动作。
  3. **块长 $k$ 的权衡**：
     - $k$ 越大、单次开环执行步数越多 → 模型调用频次越低（对慢 VLA 更友好）、轨迹越连贯；但遇到突发接触/物体滑动时**闭环反应越迟钝**，且长程预测末端精度下降。
     - $k$ 越小 → 闭环反应快，但推理频率要求高，若底层无平滑拼接容易抖动。
     - 注意：在**多模态分布强或强接触**任务中，Temporal Ensemble 把不同步预测取平均反而可能把不同模态“平均坏”并引入相位滞后，实机常更倾向 **Receding Horizon（预测长块、只执行前几步）或异步 RTC 平滑衔接**。
- **常见错误**：
  - 把 Temporal Ensemble 的权重衰减方向搞反（陈旧预测权重更高 vs 最新预测权重更高；注：ACT 原文 $w_i = \exp(-m \cdot i)$ 中 $i=0$ 为最早预测，权重随新旧的取向取决于超参 $m$ 符号与平滑/响应偏好，回答时须明确定义 $i$ 的含义）。
- **可选追问**：
  1. 如果上层 VLA 预测 50 步动作块，但实际只执行前 10 步就重新推理（或用在线 RL 只修正前 10 步），为什么还要让 VLA 训练时预测完整的 50 步？
  2. 当开启 Temporal Ensemble 时，如果某一次推理延迟飙升或发生丢帧，加权缓冲队列会出现什么问题？

---

## IL-004：ACT vs Diffusion Policy 与 DDPM / DDIM 核心机制

- **题目编号**：`IL-004`
- **覆盖原题**：ACT 与 Diffusion Policy 有什么区别？｜Diffusion Policy 的训练和推理流程是什么？｜DDPM 与 DDIM 有什么区别？
- **难度**：进阶
- **知识标签**：`Diffusion Policy`, `DDPM`, `DDIM`, `ACT`, `Denoising`
- **考察重点**：
  - 对比 ACT（单步前向 CVAE，快、隐式单峰解码）与 Diffusion Policy（多步迭代去噪，强多模态、推理慢）。
  - 完整描述 Diffusion Policy 训练（加噪+噪声预测 MSE）与推理（高斯噪声逐步去噪）流程，并准确对比 DDPM（马尔可夫随机链、步数多）与 DDIM（非马尔可夫确定性跳步 ODE、步数少）。
- **参考答案**：
  1. **ACT vs Diffusion Policy**：
     - **多模态建模**：Diffusion Policy 通过条件得分函数/去噪迭代显式建模任意复杂的多峰分布，每次采样可干净落入某一可行峰；ACT 依赖高斯先验 CVAE，推理固定 $z=0$，在强多峰对称任务上表达力不如扩散。
     - **推理开销**：ACT 单次前向即可输出整个动作块（延迟极低）；Diffusion Policy 需迭代 $K$ 步去噪（DDIM 通常 10–16 步）。
     - **训练难度**：ACT 训练简单稳定；扩散对噪声调度（Noise Schedule）、观测条件注入（FiLM / Cross-Attention）和采样步数更敏感。
  2. **Diffusion Policy 训练与推理**：
     - **训练**：采样真实动作块 $a^0$、随机时间步 $k \sim \mathcal{U}\{1,\dots,K\}$ 与标准高斯噪声 $\epsilon$，前向加噪 $a^k = \sqrt{\bar{\alpha}_k} a^0 + \sqrt{1-\bar{\alpha}_k}\epsilon$，最小化 $\|\epsilon - \epsilon_\theta(a^k, o, k)\|_2^2$。
     - **推理**：从 $a^K \sim \mathcal{N}(0, I)$ 出发，给定观测 $o$，迭代执行反向去噪更新直至得到干净动作块 $a^0$，再取其中前 $T_a$ 步执行（Receding Horizon）。
  3. **DDPM vs DDIM**：DDPM 反向过程是马尔可夫随机链，每步均注入随机噪声且必须逐一走完所有 $K$ 步（如 100 步）；DDIM 构造了具有相同边缘分布的非马尔可夫过程，当噪声系数 $\eta = 0$ 时退化为确定性 ODE 轨迹，允许**大跨度跳步采样**（如 100 步训练仅用 10 步推理），速度提升 10 倍且同初值下输出完全可复现。
- **常见错误**：
  - 混淆预测视野 $T_p$（Prediction Horizon）、观测视野 $T_o$（Observation Horizon）和实际执行步数 $T_a$（Action Horizon）。
  - 认为 DDIM 需要和 DDPM 用不同的训练损失重新训练（实际上二者共享完全相同的训练目标！）。
- **可选追问**：
  1. Diffusion Policy 常见的 1D CNN（FiLM 调制）与 Transformer（Cross-Attention）两种去噪骨干，在动作平滑度、高频突变任务与超参敏感度上各有什么特点？
  2. 如果在 Diffusion Policy 里，训练用的是 $\epsilon$-prediction，为什么在图像/动作扩散里很多工作改成了 $v$-prediction 或直接 $x_0$-prediction？

---

## IL-005：Flow Matching 原理、时间变量 $t$ 与去噪步数/网络深度关系

- **题目编号**：`IL-005`
- **覆盖原题**：Flow Matching 与 Diffusion 有什么区别？｜Flow Matching 为什么可以通过预测速度场生成动作？｜Flow Matching 的时间变量 t 有什么作用？｜一次动作生成需要多少次网络前向传播？｜去噪步数和 Transformer 层数有什么关系？
- **难度**：进阶
- **知识标签**：`Flow Matching`, `Rectified Flow`, `ODE`, `Velocity Field`, `Inference Cost`
- **考察重点**：
  - 写出 Conditional Flow Matching（线性插值路径）的训练目标与 Euler 采样公式。
  - 厘清“一次动作生成的前向次数 = VLM Prefill (1 次) + Action Expert 去噪步数 $N_{\text{step}}$ 次”，彻底区分“迭代步数 $N_{\text{step}}$”与“Action Expert 内部 Transformer 层数 $L$”。
- **参考答案**：
  1. **Flow Matching vs Diffusion**：Diffusion 基于弯曲的随机微分方程（SDE）加噪/去噪路径，需要复杂的 $\alpha_t, \beta_t$ 调度；Conditional Flow Matching（如 Rectified Flow，$\pi_0$ / SmolVLA 采用）直接在噪声 $x_0 \sim \mathcal{N}(0, I)$ 与真实动作块 $x_1$ 之间构造**直线概率路径** $x_t = (1-t)x_0 + t x_1$（或反向记号 $t=1$ 为噪声、$t=0$ 为数据），其恒定条件速度场为 $u_t = x_1 - x_0$。训练仅需回归速度场：
     $$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x_0, x_1, o}\big[\|v_\theta(x_t, o, t) - (x_1 - x_0)\|_2^2\big]$$
     由于传输路径更直，数值积分误差小，通常 5–10 步 Euler 积分即可达到高质量。
  2. **为何预测速度场能生成动作**：速度场定义了常微分方程 $\frac{dx_t}{dt} = v_\theta(x_t, o, t)$ 的切线方向；推理时从随机噪声 $x_0$ 出发，按 $x_{t+\Delta t} = x_t + \Delta t \cdot v_\theta(x_t, o, t)$ 逐步沿速度场推进积分到 $t=1$，就能将标准高斯分布确定性地搬运到目标条件动作分布 $p(a \mid o)$。
  3. **时间变量 $t$ 的作用**：$t \in [0, 1]$ 告诉网络当前状态 $x_t$ 处在“纯噪声 → 清晰动作”的哪一阶段（信噪比不同）：近噪声端主要决定粗略大方向/模态选择，近数据端则专注毫米级精细纠偏；同时在训练中常采用偏向高噪声或中间段的非均匀 $t$ 采样（如 Beta 分布）提升高频精度。
  4. **一次动作生成需要多少次前向**：
     - 若无 KV Cache：每步去噪都重跑全网，共 $N_{\text{step}}$ 次全网前向；
     - 在 $\pi_0$ / SmolVLA 带 Prefix KV Cache 架构下：**VLM Prefix 仅前向 1 次**，随后轻量级 **Action Expert 前向 $N_{\text{step}}$ 次**（通常 10 次）完成 ODE 积分，输出整个 50 步动作块。
  5. **去噪步数 $N_{\text{step}}$ vs Transformer 层数 $L$**：二者完全正交——**层数 $L$** 是单次速度场估计网络 $v_\theta$ 的空间/语义表达深度（决定单步预测 $v_t$ 准不准）；**去噪步数 $N_{\text{step}}$** 是对 ODE 数值积分的离散时间步数（决定沿着 $v_\theta$ 走多少步把弯路积分准，每一步都会复用同一套 $L$ 层权重）。总计算量正比于 $N_{\text{step}} \times L_{\text{expert}}$。
- **常见错误**：
  - 把“去噪 10 步”误理解成“Action Expert 有 10 层 Transformer，每层去噪一步”。
  - 混淆 $\pi_0$ 论文中 $t=1$ 是噪声 / $t=0$ 是数据，还是 $t=0$ 是噪声 / $t=1$ 是数据（只要训练与积分方向一致即等价，但写速度场符号时必须自洽）。
- **可选追问**：
  1. 如果把 Flow Matching 的 Euler 步数从 10 步压到 1 步（One-step Generation），为什么直接减步数会变糊？有哪些蒸馏方法（如 MeanFlow / Shortcut / Consistency Distillation）能做到 1–2 步高质量生成？
  2. $\pi_0$ 训练时对时间步 $t$ 采用了偏移的 Beta 分布而非均匀分布，目的是侧重训练哪一段去噪？

---

## IL-006：DAgger、RECAP 与 RLT 解决分布偏移的范式对比

- **题目编号**：`IL-006`
- **覆盖原题**：DAgger 是如何解决分布偏移问题的？｜DAgger、RECAP 和 RLT 有什么区别？
- **难度**：困难
- **知识标签**：`DAgger`, `HG-DAgger`, `RECAP`, `RLT`, `Online Improvement`
- **考察重点**：
  - 准确描述 DAgger（在策略真实访问状态上请求专家标注并聚合重训）打破 $O(\epsilon T^2) \to O(\epsilon T)$ 的机制。
  - 清晰区分三代真机持续改进路线：**DAgger**（纯在线监督纠偏）、**RECAP**（基于优势条件化/价值引导的离线+在线 VLA 迭代改进，如 $\pi_{0.6}^*$ 路线）与 **RLT**（冻结 VLA + 压缩表征 + 在线残差/变刚度 Actor-Critic RL）。
- **参考答案**：
  1. **DAgger 原理**：让当前策略 $\pi_i$ 在真实环境执行并收集实际访问轨迹 $d_{\pi_i}$，由专家对这些偏移状态标注正确动作 $a^* = \pi^*(s)$，并入总数据集重新监督训练 $\pi_{i+1}$；真机常用 **HG-DAgger**（人工仅在策略出错/危险时接管纠偏，降低标注负担）。它让训练分布逐步收敛到策略真实访问分布，消除 Covariate Shift。
  2. **DAgger vs RECAP vs RLT**：
     - **DAgger / HG-DAgger**：核心是**监督模仿纠偏**，不显式学习价值函数 $Q/V$，无法超越人类演示上限，也无法学习人类无法标注的物理量（如三轴可变刚度）。
     - **RECAP（RL with Experience and Corrections via Advantage-conditioned Policies）**：融合演示、自主 rollout 与人工纠偏，先训练统一价值函数估计 Advantage，再将“高优势/正向改进标识”作为条件注入 VLA 策略进行离线/迭代条件化微调（避免直接用高方差 RL 梯度冲坏大模型），本质是**优势条件化的迭代策略提取**。
     - **RLT（RL Token / MoCo-VLA）**：冻结上游多模态 VLA 主干，将 VLM Prefix 压缩为低维紧凑表征 `z_rl`，在其之上外挂轻量级零初始化残差 Actor + Twin Critic 进行**真机在线 Off-policy Actor-Critic 更新**（BC 约束运动流形 + Q 梯度驱动运动残差与无标注刚度），优势是更新极快、样本效率极高（几十轮真机交互）、天然支持连续物理量（刚度/力控）闭环优化。
- **常见错误**：
  - 把三者混为一谈都说成“在线微调”，说不清监督纠偏（DAgger）、优势条件化微调全量 VLA（RECAP）与冻结主干外挂残差 Actor-Critic（RLT）在优化目标和更新对象上的本质区别。
- **可选追问**：
  1. 如果你的任务需要大幅改变高层语义规划（例如学会全新的物体抓法，而原 VLA 根本没见过），RLT 这种冻结主干 + 有界残差的方案会遇到什么天花板？此时 RECAP 或全参微调有什么优势？
  2. 在 HG-DAgger 与 RLT 结合时，人工接管数据如果只做 BC 而没有 Critic 惩罚“接管前那一刻的策略失败”，策略会不会学会依赖人工兜底？

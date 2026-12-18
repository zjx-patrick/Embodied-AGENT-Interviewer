# 错题本与薄弱知识点复盘（朱劲翔）

> 独立存放于用户可写目录 `learning-records/`，与通用 Skill 本体目录完全分离。

## 统计概览

- 当前待攻克错题数：3
- 已攻克错题数：0
- 最后更新时间：2026-12-18

---

### [VLA-004] Flow Matching 动作块推理的前向次数与 Prefix KV Cache 原理（分类：vla）
- **首次出错日期**：2026-12-17
- **最近得分**：5/10（掌握程度：理解不足）
- **复习次数**：1 ｜ **下次建议复习**：2026-12-19
- **我的回答摘要**：答对去噪步数与 Action Expert 层数正交（步数×层数），但误把 VLM/Expert 前向次数说成由 VLA 层数决定，漏掉单向 Attention Mask 条件。
- **错误原因与盲区**：
  - 混淆“网络层数（单次前向深度）”与“前向传播次数”；
  - 漏掉 Prefix KV 可跨步复用的架构前提——**块状 Attention Mask 严格禁止 Prefix 关注 Suffix（带噪动作）**。
- **核心纠偏与关键公式/维度**：
  - 生成 1 个 `[1, 50, 7]` 动作块（10 步去噪）= **1 次 VLM Prefill（缓存各层 Prefix KV）+ 10 次 Action Expert 前向（Euler 更新 $x_{t+\Delta t} = x_t + \Delta t \cdot v_k$）**；
  - Action Expert 总层执行量 = `去噪步数 × Expert 层数`。
- **30～60 秒标准口述**：
  > 在 SmolVLA 的 Flow Matching 推理中，生成一个 50 步动作块，VLM Prefix 只需做 1 次前向传播，Action Expert 做 10 次前向传播，前向次数只取决于去噪步数，与层数无关。Prefix KV 能在 10 步去噪期间复用的两个前提是观测输入不变，且注意力掩码严格单向隔离、禁止 Prefix 看到带噪动作 Suffix。去噪步数和层数正交，总动作专家计算量等于步数乘以层数。
- **迁移防坑提醒**：被问 $\pi_0$ 或 GR00T 同样适用此原理（只需补充 $\pi_0$ 是逐层 Masked Joint Attention，GR00T 是 DiT Cross-Attention 读 VLM 指定层）。

---

### [RL-008] 变长动作块 Bellman TD Target 与 `terminated` vs `truncated`（分类：reinforcement-learning）
- **首次出错日期**：2026-12-17
- **最近得分**：2/10（掌握程度：未掌握）
- **复习次数**：1 ｜ **下次建议复习**：2026-12-19
- **我的回答摘要**：认为真终止可能是成功、截断一般是惩罚；未写出变长动作块 Bellman TD Target 公式。
- **错误原因与盲区**：
  - 未记住 TD Target 的“① 眼前真实奖励 + ② 折扣后 Bootstrap 未来估计”两段结构；
  - 将 `truncated`（时间上限截断）误判为惩罚/终止，忘记 `truncated` 时物理状态仍具未来价值、**必须保留 Bootstrap**。
- **核心纠偏与关键公式/维度**：
  - 变长 $n$ 步块（`valid_mask` 屏蔽末尾填充）：
    $$y = \sum_{i=0}^{n-1}\gamma^i r_i + \gamma^n (1 - \mathbb{I}_{\text{terminated}}) \min_{j=1,2} Q_{\text{target}}(s_{t+n}, a'_{t+n}, u'_{t+n})$$
  - `terminated=True`（成功或超力安全停机）→ 关 Bootstrap；`truncated=True`（仅到最大步数停表）→ 保留 Bootstrap（否则破坏马尔可夫性、系统性低估回合末正常状态）。
- **30～60 秒标准口述**：
  > 变长动作块的 Bellman TD Target 分两部分：前半部分是块内实际执行 $n$ 步的折扣奖励累加 $\sum_{i=0}^{n-1}\gamma^i r_i$（用 `valid_mask` 过滤填充步），后半部分是按实际步数折扣的 Bootstrap 未来价值项 $\gamma^n (1 - \mathbb{I}_{\text{terminated}})\min(Q_1', Q_2')$。这里必须严格区分 `terminated` 和 `truncated`：`terminated` 是任务成功或安全停机等物理真终止，未来价值为 0 必须关掉 Bootstrap；`truncated` 只是人为时间上限到了，物理过程没结束，必须保留 Bootstrap，否则同一个好状态在回合末尾会被错误监督成 0 价值。
- **迁移防坑提醒**：手撕 TD3 更新（`CODE-017`）与 `chunk_td_target` 时，务必确认 `(~terminated)` 而非 `(~done)`，且形状统一为 `[B, 1]` 防广播成 `[B, B]`。

---

### [STRESS-P2-05] PyRUA 四层安全防线与各自失效边界（分类：stress-interview）
- **首次出错日期**：2026-12-18
- **最近得分**：0/10（掌握程度：未掌握）
- **复习次数**：1 ｜ **下次建议复习**：2026-12-19
- **我的回答摘要**：未能独立复述，通过源码拆解、大白话类比和 10 个核心术语已完成一轮梳理。
- **错误原因与盲区**：
  - 对自己 `NeroL20-agentic` 仓库中的安全工程体系缺乏结构化口述记忆（四道防线 + 失效边界）。
- **核心纠偏与关键公式/维度**：
  1. **小黑屋隔离**：独立 `spawn` 子进程 `CellWorker` + AST 静态拦截私有属性 + Pipe RPC 仅暴露 13 个 `robo` 白名单接口；
  2. **运动学与限位硬拒单**：Pinocchio 固定 5 次迭代热启动 DLS IK（误差 > 2 mm 或 > 2° 拒收）+ 下发前 7 轴关节范围硬校验（2 mdeg 容差，越界拒绝绝不静默裁剪）；
  3. **100 Hz 限速与原位刹车**：`RateLimiter` 限制速度加速度 + 中断一律读新鲜实测关节角进入 `measured_hold`（不追旧目标）；
  4. **进程外通信保险丝**：预授权独立 `CanSession` 守护监听管道 EOF，主控被 `SIGKILL` 强杀也能 `ip link set down` 清空 SocketCAN 发送队列。
  - **失效边界**：无全身/双臂自碰撞检测；清 CAN 队列 ≠ 电机主动锁死；物理急停红按钮永远是底线。
- **30～60 秒标准口述**：
  > 我们不指望靠提示词让大模型别撞机，而是做了四道硬防线：第一，把大模型写的代码关进独立 `spawn` 子进程，AST 拦截非法调用，只能经 Pipe RPC 调 13 个白名单接口，写崩也不拖死外面的伺服程序；第二，Pinocchio 热启动逆解误差超 2 毫米或 2 度直接拒收，下发前 7 轴限位硬检查、越界拒绝不静默裁剪；第三，底层 100 Hz 做限速限加速，人工中断一律按新鲜实测关节角进入 `measured_hold`，不追旧目标；第四，进程外留了 `CanSession` 守护监听管道 EOF，主控哪怕被 `SIGKILL` 强杀也会立刻关掉 CAN 口清队列。边界上我们没做全身防碰，且清队列不等于硬件刹车，物理急停永远是最后底线。
- **迁移防坑提醒**：回答工程安全题时，主动说出**失效边界**（“哪些情况拦不住”）是极其加分的资深工程师标志。

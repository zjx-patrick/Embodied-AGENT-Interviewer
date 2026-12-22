# 候选人画像与项目锚点（Candidate Profile）

> 本文件供面试官建立候选人上下文；若用户在对话中提供了更新版简历、代码或论文，以用户最新材料为准。

## 基本信息

- **姓名**：朱劲翔
- **硕士**：东南大学（985），自动化学院 — 控制科学与工程（2025.09–2028.07，2028 届）
- **本科**：安徽大学（211），人工智能学院 — 机器人工程（2021.09–2025.07）
- **求职方向**：具身智能算法、机器人学习、VLA、强化学习算法岗（实习 / 校招）
- **对外投递重要约定**：**候选人 GitHub 项目尚未正式对外开源**——撰写求职简历、投递表单或自荐邮件时，**一律不放 GitHub 链接，也不将本人项目表述为“开源仓库 / 开源项目”**。
- **论文与专利成果**：
  - 共同一作：*Jamming-free Reliable Peg-in-Hole Assembly with Unknown In-hand Pose Using Visuotactile Sensing*（Industrial Robot, JCR Q3, 2026）
  - 公开发明专利：《一种基于视触觉感知的未知手内姿态抗卡滞轴孔装配方法》（CN122353256A, 2026）
  - 二作（导师一作）：*Visualized Neural Network-Based Vibration Control for Pigeon-Like Flexible Flapping Wings*（ISA Transactions, JCR Q1, IF=7.3, 2025）
  - 在投/计划（**注意区分已完成与计划中**）：一作论文 *Learning When to Yield: Decoupled Motion and Compliance RL for Vision-Language-Action Models*，计划投稿 IEEE/RSJ IROS 2027。

---

## 核心项目与真实代码事实边界

面试官在深挖时，必须严格区分**已实机验证事实**、**离线/代码已实现但未全任务验收部分**以及**未来计划**。

### 项目 1：MoCo-VLA / CoRe-VLA（科研主持，2026.06–至今）
- **对应仓库**：`https://github.com/zjx-patrick/MoCo-VLA`（核心路径：`integrations/rlt/`、`lerobot/src/lerobot/policies/smolvla/`）
- **核心架构**：
  - 上游冻结触觉增强 SmolVLA：引入冻结 AnyTouch 2 双指视触觉编码器（10 Hz 连续 4 帧 `[-0.3, -0.2, -0.1, 0]s`，每指 24 个 query token 投影进 VLA prefix）。
  - Transformer 自编码器（`RLTokenEncoder` / `RLTokenDecoder`）：通过 Teacher-Forcing 重建 VLM tokens，压缩为 960 维紧凑表征 `z_rl`。
  - 零初始化双分支 `RLTChunkActor`：输入 `z_rl` + 6 维状态 + 10 步 `ref_chunk`（7 维动作）+ 18 维腕力/导纳状态（经 `ContactEncoder` 映射 64 维）；输出有界残差动作 `action = ref_chunk + residual_scale * tanh(raw_delta)`（在原生归一化空间合成，不裁剪完整动作到 `[-1, 1]`）与三轴刚度归一化输出 `stiffness_u ∈ [-1, 1]^3`（经分段对数变换 `norm_to_stiffness` 映射到 `[k_min, k_max]` 且 `u=0 → k_base`）。
  - 在线 RL（`Learner` + `RLTTwinCritic`）：双 Critic 联合评估 `(z_rl, state, executed_action_chunk, contact_state, stiffness_u)`；`chunk_td_target` 按实际 `executed_steps` 折扣累加，截断（`truncated`）仍 bootstrap、真终止（`terminated`）不 bootstrap；Actor 损失为 `bc_weight * masked_MSE(action, bc_target) - Q + k_anchor_weight * mean(u^2)`，刚度无人工标注全靠 Q 梯度驱动；支持目标刚度平滑噪声、梯度比 `grad_bc_q_ratio` 监控。
  - 奖励与分层回放（`ReplayBuffer`）：按 10 Hz 每步聚合 200 Hz 峰值力，设计轴向/横向差异化超力惩罚、欠力门控惩罚、导纳滞后跟踪惩罚、刚度平滑/锚定惩罚、人工接管边界惩罚（0.25）与安全故障惩罚（0.5）；SQLite WAL 持久化分桶（`contact_pos` / `contact_neg` / `free_space` = 0.4 / 0.3 / 0.3）。
  - 实机验证边界：UR5 + FT300 + 双指视触觉精密插孔真机完成约 40 轮（~35 分钟）在线微调，成功率 30% → 95%，峰值侧向力降 64%，人工接管率降 85%，涌现“轴向偏硬推进、横向柔顺对准”各向异性刚度规律。白板擦拭与铰链开门属于目标拓展任务，追问时需核实实际验证进度。

### 项目 2：双臂灵巧手真机平台与 PyRUA 具身操控框架（项目负责人，2026.09–至今）
- **对应仓库**：`https://github.com/zjx-patrick/NeroL20-agentic`（核心路径：`robot_control/`、`methods/pyrua/`、`datasets/nerol20_data/`）
- **核心架构与工程边界**：
  - 硬件平台：双 7-DoF Nero 臂（固件 v111）+ 双 16-DoF L20/G20 五指触觉手（每手五指 12×6 矩阵，G20 触觉查询 0x90–0x93，原始值 0–255 无缩放）+ 固定单外部 RealSense L515 RGB-D 相机。
  - 安全与底层控制：Pinocchio 运动学 + 100 Hz 独立伺服进程；关节限位硬拦截（越界拒绝不裁剪，2 mdeg 协议量化容差，源于 `return-ready-001` 左 J6 异常跳变排查）；`measured_hold` 新鲜实测角保持；独立 `CanSession` sudo 守护进程在异常/父进程被 `SIGKILL` 时将 SocketCAN 接口置 `DOWN` 清队列（明确区分“清队列 ≠ 电机位置保持”）。
  - PyRUA Agentic 框架：单会话 `codex exec` + 本地 MCP 服务 + `spawn` 子进程持久沙盒 Cell（AST 拦截私有属性与黑名单名称，RPC 代理 `robo` 对象，Cell 崩溃不杀硬件伺服进程）。
  - 标定与验证边界：ArUco 双臂独立外参拟合（右臂 A 独立验证 RMS 1.579 mm，左臂 B 0.998 mm，导出双基座关系）。毛巾对折已闭环验证；3 mm 径向余量海绵入杯属于**受监督试跑与分段验证**，未宣称全自主通用验收——面试官可专门借此检验候选人的工程严谨度。

### 项目 3：RoboWeave 真机多模态数据采集与 VLA 异步安全部署框架（项目负责人，2026.02–2026.06）
- **对应路径**：`MoCo-VLA/src/roboweave/`
- **核心技术点**：
  - 声明式 `extends` 继承与 overlay 配置体系（`hardware/` + `safety/` + `workflows/`）及运行前接口契约校验。
  - 共享内存环形缓冲与队列（`shared_memory/`），固定时间网格 + 最近过去帧对齐异步多传感器并记录源时间戳与对齐偏差。
  - 事务式数据录制（分离数值与视频存储、异常恢复、无重编码合并拆分），导出适配 LeRobot / SmolVLA / $\pi_0$。
  - 异步滚动推理（`RollingInferenceController`）：硬件运行时与模型环境协议解耦，后台线程滚动推理、未来时间戳动作队列、过期动作过滤，底层 500 Hz 独立控制进程插值与 `position_admittance` 导纳控制（含软死区、接触冻结迟滞闩锁、紧配合降速/高阻尼模式，并定量分析 `servoL lookahead_time` 引发的自由空间 1 Hz 果冻振铃 vs 接触极限环折中）。

### 项目 4 & 5：埃斯顿校企合作项目 & 本科国创项目
- **埃斯顿（2025.09–2026.03）**：双指异构视触觉传感器（单侧有/无锚点）解耦手内几何与力学感知，视觉回归位姿 + 免标定光流接触力反馈 + RGB-D 几何一致性孔位估计 + 力位混合寻孔 + 防卡滞逃逸（AJR），部署于 UR5 与埃斯顿酷卓双臂，1 mm 间隙 / ±8 cm 定位误差 / ±30° 扰动下成功率 90.0%、卡滞恢复率 89.7%。
- **本科国创（2023.10–2024.10）**：MapleSim 改进刚性有限元构建刚柔耦合柔性扑翼模型，模糊神经网络 + 非奇异终端滑模在线补偿不确定动力学与执行器故障，完成 Lyapunov 闭环稳定性证明。

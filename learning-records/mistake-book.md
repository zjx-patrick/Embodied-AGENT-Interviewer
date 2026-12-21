# 错题本与薄弱知识点复盘（朱劲翔）

> 独立存放于用户可写目录 `learning-records/`，与通用 Skill 本体目录完全分离。

## 统计概览

- 当前待攻克错题数：3（`RL-008`、`STRESS-P2-05`、`DEP-001`）
- 已攻克错题数：1（`VLA-004`）
- 最后更新时间：2026-12-21

---

## 待攻克错题

### [RL-008] 变长动作块 Bellman TD Target 与 `terminated` vs `truncated`（分类：reinforcement-learning）
- **首次出错日期**：2026-12-17 ｜ **最近复测**：2026-12-19（**1/10**，误答“都开”）
- **掌握程度**：未掌握 ｜ **复习次数**：2 ｜ **下次建议复习**：2026-12-22
- **错误原因与盲区**：
  - 误认为超力停机（`safety_fault`）也要开 Bootstrap；未写出 6 步变长动作块 TD Target 公式。
- **核心纠偏与一句话判别**：
  - **看物理上还能不能接着干**：干不了了（成功 / 超 40 N 停机，`terminated=True`）→ **关 Bootstrap（乘 `0`）**；只是倒计时停表（`truncated=True`）→ **开 Bootstrap（乘 `1`）**。
  - 变长 $n$ 步块公式：$y = \sum_{i=0}^{n-1}\gamma^i r_i + \gamma^n (1 - \mathbb{I}_{\text{terminated}})\min(Q_1', Q_2')$。
  - 真实入库：超力停机置 `terminated=True, safety_fault=True`，末有效步扣 `-0.5`，进 `contact_neg` 反例桶。

---

### [STRESS-P2-05] PyRUA 四层安全防线与各自失效边界（分类：stress-interview）
- **首次出错日期**：2026-12-18
- **最近得分**：0/10（掌握程度：未掌握）
- **复习次数**：1 ｜ **下次建议复习**：2026-12-22
- **错误原因与盲区**：尚未能用大白话+专业术语独立复述四层防线与边界。
- **核心纠偏（4 道门）**：
  1. `spawn` 子进程 `CellWorker` + AST 拦截 + Pipe RPC 仅 13 个白名单 `robo` 接口；
  2. Pinocchio 5 次迭代热启动 DLS IK（>2 mm/2° 拒收）+ 7 轴关节限位硬拒绝不裁剪；
  3. 100 Hz `RateLimiter` 限速限加速 + 中断取新鲜实测角进入 `measured_hold`；
  4. 进程外 `CanSession` 守护监听管道 EOF，`SIGKILL` 后 `ip link set down` 清队列。
  - **边界**：无全身/双臂自碰规划；清队列 ≠ 电机锁死；实体急停是底线。

---

### [DEP-001] 为何自研 `RoboWeave`、`LeRobot v2.1 vs v3` 与 `meta/`（分类：deployment）
- **首次出错日期**：2026-12-21
- **最近得分**：5/10（掌握程度：理解不足）
- **复习次数**：1 ｜ **下次建议复习**：2026-12-22
- **我的回答摘要**：说准 v3 合并文件靠 `meta` 标边界减 I/O；但“为何自研底座”只答“比较方便”，且漏答 `meta/` 具体内容。
- **核心纠偏**：
  - 自研 `RoboWeave` 四大真实痛点：① 集成 200/500 Hz 导纳力控与接触冻结；② 服务协议解耦冲突算法依赖（LeRobot/DP/OpenPI/RLT）；③ 共享内存 + 最近过去帧因果对齐 + 事务式崩溃可恢复录制（分离存储/无重编码合并拆分）；④ `extends` 声明式配置 + Vive 一键接管 + 绝对时间戳异步滚动推理。
  - `v2.1` 是每条 episode 独立 `.parquet`/`.mp4` 文件（非目录）；`v3` 打包为分片大文件。
  - `meta/` 必记四项：`info.json`、`episodes`、`tasks`、**`stats.json`（归一化契约）**。
- **30～60 秒标准口述**：
  > 原生 `LeRobot` 覆盖不了我们 200/500 Hz 导纳力控、共享内存严格因果对齐、事务式防崩溃录制，以及把硬件进程与 `LeRobot/OpenPI/RLT` 冲突环境解耦的需求，所以我们用 `RoboWeave` 统一采集并导出 `LeRobot`。格式上 `v2.1` 每条轨迹单独存 parquet/mp4，`v3` 合并成分片大文件通过 `meta/` 索引边界降 I/O；`meta/` 主要存 `info.json`、`episodes`、`tasks` 和保证训练推理契约一致的 `stats.json`。

---

## 已攻克错题（保持间隔巩固）

### [VLA-004] Flow Matching 前向次数与 Prefix KV Cache / 单向 Mask（分类：vla）
- **首次得分**：5/10（2026-12-17） → **复测得分**：**8/10（2026-12-21，熟练掌握）**
- **下次巩固复习**：2026-12-24
- **突破点**：已准确说出“Prefix 为视觉/语言先验 Token，Suffix 为动作专家 Token；因单向 Mask 隔离，Prefix 看不到 Suffix 不会被噪声污染，可缓存复用”。

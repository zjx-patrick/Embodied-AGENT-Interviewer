# 算法与机器人手撕代码题库（Coding & PyTorch Drills）

> 题库约定：覆盖具身算法岗高频手撕题——PyTorch 核心模块实现、RL 损失与 TD 目标计算、机器人几何变换与导纳控制离散积分。

---

## CODE-001：手写分段对数刚度映射与带 Mask 的块级 $n$-step TD Target（PyTorch）

- **题目编号**：`CODE-001`
- **难度**：基础
- **知识标签**：`PyTorch`, `Residual RL`, `Action Chunking`, `TD Target`, `Masking`
- **考察重点**：
  - 正确处理变长有效前缀 `valid_mask`、`executed_steps`、`terminated`（截断仍 bootstrap）与批量张量广播。
  - 写出数值稳定、支持梯度反传或无梯度推断的向量化实现，不写低效 Python for 循环。
- **题目要求**：
  实现函数 `chunk_td_target(rewards, valid_mask, executed_steps, terminated, next_q, gamma)`：
  - `rewards`: `[B, H]` float32，`valid_mask`: `[B, H]` bool，`executed_steps`: `[B]` int64（范围 `[1, H]`），`terminated`: `[B]` bool，`next_q`: `[B, 1]` float32，`gamma`: float。
  - 返回 `[B, 1]` 的 TD Target。
- **参考答案**：
  ```python
  import torch

  def chunk_td_target(
      rewards: torch.Tensor,        # [B, H]
      valid_mask: torch.Tensor,     # [B, H] bool
      executed_steps: torch.Tensor, # [B] long
      terminated: torch.Tensor,     # [B] bool
      next_q: torch.Tensor,         # [B, 1]
      gamma: float,
  ) -> torch.Tensor:
      device, dtype = rewards.device, rewards.dtype
      H = rewards.shape[1]
      gamma_t = torch.tensor(gamma, device=device, dtype=dtype)
      powers = torch.pow(gamma_t, torch.arange(H, device=device, dtype=dtype))  # [H]
      acc = (rewards * valid_mask.to(dtype) * powers.unsqueeze(0)).sum(dim=1, keepdim=True)  # [B, 1]
      discount = torch.pow(gamma_t, executed_steps.to(dtype)).unsqueeze(1)  # [B, 1]
      not_term = (~terminated).to(dtype).unsqueeze(1)  # [B, 1]
      return acc + discount * not_term * next_q
  ```
- **常见错误**：
  - `next_q` 形状 `[B, 1]` 与 `[B]` 广播成 `[B, B]` 矩阵（最高频 PyTorch Bug！）。
  - 用 `gamma ** H` 代替 `gamma ** executed_steps`。
  - 忘记把 `valid_mask` 乘上去，导致无效后缀里的脏数据混入累加回报。
- **可选追问**：
  1. 如果 `rewards` 很长或 `gamma` 接近 1，如何避免数值精度误差，同时怎么用断言校验 `valid_mask` 与 `executed_steps` 的一致性？
  2. 请顺手写出 `masked_mse(pred, target, mask)`，要求当 `mask` 全为 False 时显式报错而不是除零返回 NaN。

---

## CODE-002：手写 Multi-Head Cross-Attention（含 Key Padding Mask 与维度校验）

- **题目编号**：`CODE-002`
- **难度**：进阶
- **知识标签**：`PyTorch`, `Transformer`, `Cross-Attention`, `Padding Mask`, `Softmax Stability`
- **考察重点**：
  - 熟练写出 Q/K/V 线性投影、多头拆维与转置、`1/sqrt(d_k)` 缩放、Key Padding Mask 置 `-inf`（或 `-1e9` / `masked_fill`）以及输出投影。
  - 注意 `float16/bf16` 下 `-1e9` 溢出以及全被 mask 行的 NaN 边界问题。
- **参考答案**：
  ```python
  import math
  import torch
  import torch.nn as nn
  import torch.nn.functional as F

  class MultiHeadCrossAttention(nn.Module):
      def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
          super().__init__()
          assert d_model % num_heads == 0
          self.num_heads = num_heads
          self.d_head = d_model // num_heads
          self.q_proj = nn.Linear(d_model, d_model)
          self.k_proj = nn.Linear(d_model, d_model)
          self.v_proj = nn.Linear(d_model, d_model)
          self.out_proj = nn.Linear(d_model, d_model)
          self.dropout = nn.Dropout(dropout)

      def forward(self, query: torch.Tensor, kv: torch.Tensor, kv_valid_mask: torch.Tensor | None = None):
          # query: [B, Lq, D], kv: [B, Lkv, D], kv_valid_mask: [B, Lkv] (True=valid)
          B, Lq, D = query.shape
          Lkv = kv.shape[1]
          q = self.q_proj(query).view(B, Lq, self.num_heads, self.d_head).transpose(1, 2)   # [B, H, Lq, dh]
          k = self.k_proj(kv).view(B, Lkv, self.num_heads, self.d_head).transpose(1, 2)     # [B, H, Lkv, dh]
          v = self.v_proj(kv).view(B, Lkv, self.num_heads, self.d_head).transpose(1, 2)     # [B, H, Lkv, dh]

          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)            # [B, H, Lq, Lkv]
          if kv_valid_mask is not None:
              # True=valid -> mask out False positions
              scores = scores.masked_fill(~kv_valid_mask[:, None, None, :], torch.finfo(scores.dtype).min)
          attn = self.dropout(F.softmax(scores, dim=-1))
          out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, D)
          return self.out_proj(out)
  ```
- **常见错误**：
  - 在 `fp16` 下写 `-1e9` 导致溢出为 `-inf` 或类型报错；用 `torch.finfo(scores.dtype).min` 或 `float('-inf')` 更规范。
  - `view` 之前忘了 `.contiguous()` 导致运行时报 stride 错误。
  - 把 `True` 当成“要 mask 掉”还是“有效 token”搞反。
- **可选追问**：
  1. 如果某个样本的 `kv_valid_mask` 全为 `False`，`softmax(all -inf)` 会产生什么？怎么防御？
  2. 如何在 Action Expert 中利用 `F.scaled_dot_product_attention` 同时支持 FlashAttention 与 Block-wise Causal Mask？

---

## CODE-003：手写四元数 SLERP 姿态插值与六维力传感器到 TCP 的 Wrench 变换（NumPy）

- **题目编号**：`CODE-003`
- **难度**：进阶
- **知识标签**：`Robotics Math`, `Quaternion`, `SLERP`, `Wrench Transform`, `NumPy`
- **考察重点**：
  - 处理四元数单位化、最短路径符号翻转（`dot < 0` 取反 `q2`）、接近平行时的线性插值回退（防止 `sin(theta) -> 0` 除零）。
  - 准确实现 `F_tcp = R @ F_s` 与 `tau_tcp = R @ tau_s - np.cross(offset_m, F_tcp)`。
- **参考答案**：
  ```python
  import numpy as np

  def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
      q1 = np.asarray(q1, dtype=np.float64)
      q2 = np.asarray(q2, dtype=np.float64)
      q1 = q1 / np.linalg.norm(q1)
      q2 = q2 / np.linalg.norm(q2)
      dot = float(np.dot(q1, q2))
      if dot < 0.0:
          q2 = -q2
          dot = -dot
      dot = min(dot, 1.0)
      if dot > 0.9995:
          res = (1.0 - t) * q1 + t * q2
          return res / np.linalg.norm(res)
      theta = np.arccos(dot)
      sin_theta = np.sin(theta)
      w1 = np.sin((1.0 - t) * theta) / sin_theta
      w2 = np.sin(t * theta) / sin_theta
      res = w1 * q1 + w2 * q2
      return res / np.linalg.norm(res)

  def wrench_sensor_to_tcp(wrench_sensor: np.ndarray, R_s2tcp: np.ndarray, offset_m_in_tcp: np.ndarray) -> np.ndarray:
      f_tcp = R_s2tcp @ wrench_sensor[:3]
      tau_tcp = R_s2tcp @ wrench_sensor[3:6] - np.cross(offset_m_in_tcp, f_tcp)
      return np.concatenate([f_tcp, tau_tcp])
  ```
- **常见错误**：
  - 忘记 `if dot < 0: q2 = -q2`，导致机器人末端绕大圈旋转将近 360° 发生严重撞机！
  - 忘记 `dot > 0.9995` 的 NLERP 回退以及 `dot` 浮点超过 `1.0` 导致 `np.arccos` 返回 NaN。
- **可选追问**：
  1. 如果上层位姿用的是轴角/旋转向量（rotvec，如 UR RTDE 的 `[rx, ry, rz]`），怎么安全转成四元数做插值再转回旋转向量，同时避免零角度奇异？
  2. 在 500 Hz 控制环中，如果给你 10 Hz 的轨迹点队列，如何做带时间戳查询的任意时刻 `t` 的位姿插值？

---

## CODE-004：手写离散位置型导纳控制单步更新（含软死区、速度限幅与偏移限幅）

- **题目编号**：`CODE-004`
- **难度**：进阶
- **知识标签**：`Admittance Control`, `Discrete Integration`, `Deadzone`, `Safety Clamp`
- **考察重点**：
  - 准确写出二阶导纳系统 $M \ddot{\Delta} + D \dot{\Delta} + K \Delta = F_{\text{eff}}$ 的离散半隐式欧拉（Semi-Implicit Euler）更新。
  - 正确集成软死区（Leaky Deadzone）、接触冻结开关（`frozen` 时置零 $K\Delta$）、速度限幅与位移饱和防积分暴走（Anti-Windup）。
- **参考答案**：
  ```python
  import numpy as np

  def admittance_step(
      delta: np.ndarray,          # [3] 当前位置偏移 (m)
      vel: np.ndarray,            # [3] 当前偏移速度 (m/s)
      force: np.ndarray,          # [3] 外部接触力 (N)
      M: np.ndarray,              # [3] 虚拟质量
      D: np.ndarray,              # [3] 虚拟阻尼
      K: np.ndarray,              # [3] 虚拟刚度
      dt: float,                  # 控制周期 (s)
      deadzone: float = 3.0,
      max_vel: float = 0.03,
      max_delta: float = 0.05,
      frozen: np.ndarray | None = None,  # [3] bool，接触冻结标志
  ) -> tuple[np.ndarray, np.ndarray]:
      # 1. 软死区（连续无跳变）
      f_eff = np.sign(force) * np.maximum(np.abs(force) - deadzone, 0.0)
      # 2. 接触冻结时关闭弹簧回推项
      k_eff = np.where(frozen, 0.0, K) if frozen is not None else K
      # 3. 半隐式欧拉积分（比显式欧拉数值稳定性更好）
      acc = (f_eff - D * vel - k_eff * delta) / M
      vel_next = np.clip(vel + acc * dt, -max_vel, max_vel)
      delta_next = delta + vel_next * dt
      # 4. 位移饱和 + Anti-Windup（撞墙时清零向外继续推的速度分量）
      clamped = np.clip(delta_next, -max_delta, max_delta)
      at_bound = (delta_next != clamped) & (np.sign(vel_next) == np.sign(delta_next))
      vel_next = np.where(at_bound, 0.0, vel_next)
      return clamped, vel_next
  ```
- **常见错误**：
  - 写成硬死区 `np.where(abs(f) < dz, 0, f)`，在 `|f| == dz` 处产生 3 N 阶跃跳变诱发抖动。
  - 只裁剪 `delta` 不处理边界上的 `vel`（Anti-Windup 缺失），导致撤力时速度残留迟滞。
- **可选追问**：
  1. 为什么这里用半隐式欧拉（先算 `vel_next` 再用 `vel_next` 更 `delta_next`）而不是显式欧拉？在高阻尼大 `dt` 下两者数值稳定性有何差别？
  2. 如果要在动态调整 $K$ 时自动保持临界阻尼（$\zeta = 1.0$），代码里 `D` 应该怎么由 `M` 和 `K` 实时计算？

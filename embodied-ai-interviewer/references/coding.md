# 手撕代码题库（Coding & PyTorch & Robotics Drills）

> 本题库已完整融合候选人历史关注问题（#10 共 25 题：传统算法 8 题 + 深度学习/RL 10 题 + 机器人 7 题）。
> **出题与评审硬性约定**：
> 1. 默认使用 Python；涉及神经网络时优先使用 PyTorch。
> 2. 传统算法题均提供 **`class` 版本**与**普通函数版本**。
> 3. 每题必须明确分析**时间复杂度**、**空间复杂度**与**边界条件**。

---

## 第一部分：传统算法题（8 题，均含 Class 版与函数版）

### CODE-001：K 个一组翻转链表

- **题目编号**：`CODE-001`
- **难度**：进阶
- **知识标签**：`Linked List`, `Pointer Manipulation`, `LeetCode 25`
- **考察重点**：虚拟头节点 `dummy`、分组边界定位、局部区间原地反转与前后指针重连、不足 $k$ 个保持原顺序。
- **参考答案**：
  ```python
  class ListNode:
      def __init__(self, val: int = 0, next: "ListNode | None" = None):
          self.val = val
          self.next = next

  # 1) 普通函数版本
  def reverse_k_group(head: ListNode | None, k: int) -> ListNode | None:
      if k <= 1 or not head:
          return head
      dummy = ListNode(0, head)
      group_prev = dummy
      while True:
          kth = group_prev
          for _ in range(k):
              kth = kth.next
              if not kth:
                  return dummy.next
          group_next = kth.next
          prev, curr = group_next, group_prev.next
          while curr is not group_next:
              nxt = curr.next
              curr.next = prev
              prev, curr = curr, nxt
          old_head = group_prev.next
          group_prev.next = kth
          group_prev = old_head

  # 2) Class 版本
  class Solution:
      def reverseKGroup(self, head: ListNode | None, k: int) -> ListNode | None:
          return reverse_k_group(head, k)
  ```
- **复杂度与边界条件**：时间 $O(n)$（每节点访问常数次），空间 $O(1)$。边界：`head is None`、单节点、$k = 1$、$k > n$、链表长度恰好是 $k$ 的整数倍。
- **常见错误**：翻转后忘记把本组原头节点（现尾节点）赋给下一轮的 `group_prev`，导致断链或死循环。
- **可选追问**：如果要求“不足 $k$ 个的末尾剩余节点也要翻转”，或者“从链表尾部开始 $k$ 个一组翻转”，如何改写？

---

### CODE-002：反转链表（迭代与递归）

- **题目编号**：`CODE-002`
- **难度**：基础
- **知识标签**：`Linked List`, `Iteration`, `Recursion`, `LeetCode 206`
- **考察重点**：三指针原地迭代、递归回溯改指针与断开原头节点避免成环。
- **参考答案**：
  ```python
  class ListNode:
      def __init__(self, val: int = 0, next: "ListNode | None" = None):
          self.val = val
          self.next = next

  # 1) 普通函数版本（迭代）
  def reverse_list(head: ListNode | None) -> ListNode | None:
      prev, curr = None, head
      while curr:
          nxt = curr.next
          curr.next = prev
          prev, curr = curr, nxt
      return prev

  # 2) Class 版本
  class Solution:
      def reverseList(self, head: ListNode | None) -> ListNode | None:
          return reverse_list(head)
  ```
- **复杂度与边界条件**：迭代版时间 $O(n)$、空间 $O(1)$（递归版空间 $O(n)$ 栈深）。边界：空链表、单节点、两节点。
- **常见错误**：写递归版时忘了 `head.next = None`，导致头两个节点形成环。
- **可选追问**：如何只反转链表第 `left` 到第 `right` 个节点（LeetCode 92，一趟扫描）？

---

### CODE-003：LRU 缓存（哈希表 + 双向链表）

- **题目编号**：`CODE-003`
- **难度**：进阶
- **知识标签**：`LRU Cache`, `HashMap`, `Doubly Linked List`, `LeetCode 146`
- **考察重点**：$O(1)$ 查询、$O(1)$ 移动至最近使用端、$O(1)$ 淘汰最久未使用节点；哨兵头尾节点消除空指针判断。
- **参考答案**：
  ```python
  class _Node:
      __slots__ = ("key", "val", "prev", "next")
      def __init__(self, key: int = 0, val: int = 0):
          self.key, self.val = key, val
          self.prev = self.next = None

  # 1) Class 版本（标准手动双向链表实现）
  class LRUCache:
      def __init__(self, capacity: int):
          if capacity < 0:
              raise ValueError("capacity must be non-negative")
          self.cap = capacity
          self.map: dict[int, _Node] = {}
          self.head, self.tail = _Node(), _Node()
          self.head.next, self.tail.prev = self.tail, self.head

      def _remove(self, node: _Node) -> None:
          node.prev.next = node.next
          node.next.prev = node.prev

      def _insert_front(self, node: _Node) -> None:
          node.next = self.head.next
          node.prev = self.head
          self.head.next.prev = node
          self.head.next = node

      def get(self, key: int) -> int:
          node = self.map.get(key)
          if not node:
              return -1
          self._remove(node)
          self._insert_front(node)
          return node.val

      def put(self, key: int, value: int) -> None:
          if self.cap == 0:
              return
          if key in self.map:
              node = self.map[key]
              node.val = value
              self._remove(node)
              self._insert_front(node)
              return
          if len(self.map) == self.cap:
              lru = self.tail.prev
              self._remove(lru)
              del self.map[lru.key]
          node = _Node(key, value)
          self.map[key] = node
          self._insert_front(node)

  # 2) 普通函数版本（基于闭包封装工厂，返回 get/put 函数对）
  def create_lru_cache(capacity: int):
      cache = LRUCache(capacity)
      return cache.get, cache.put
  ```
- **复杂度与边界条件**：`get` 与 `put` 均摊时间 $O(1)$，空间 $O(\text{capacity})$。边界：`capacity == 0`、`capacity == 1`、对已存在 `key` 重复 `put` 更新值但不触发淘汰。
- **常见错误**：节点不存 `key` 导致淘汰尾部 `lru` 时无法从哈希表 `del self.map[lru.key]`；或者面试不让用 `OrderedDict` 却只会调库。
- **可选追问**：如果多线程并发读写（类似多模态图像缓存或推理特征缓存），怎么给 LRU 加锁且尽量降低锁粒度？LFU 缓存又该如何做到 $O(1)$？

---

### CODE-004：二分查找（标准查找与左右边界模板）

- **题目编号**：`CODE-004`
- **难度**：基础
- **知识标签**：`Binary Search`, `Lower Bound`, `Upper Bound`
- **考察重点**：循环不变量（闭区间 `[l, r]` vs 左闭右开 `[l, r)`）、防死循环、有序重复数组找左/右边界（直接对应时间戳最近过去帧匹配 `bisect_right - 1`！）。
- **参考答案**：
  ```python
  # 1) 普通函数版本（精确查找 + 左边界 lower_bound）
  def binary_search(nums: list[int], target: int) -> int:
      left, right = 0, len(nums) - 1
      while left <= right:
          mid = left + (right - left) // 2
          if nums[mid] == target:
              return mid
          if nums[mid] < target:
              left = mid + 1
          else:
              right = mid - 1
      return -1

  def lower_bound(nums: list[int], target: int) -> int:
      left, right = 0, len(nums)  # [left, right)
      while left < right:
          mid = left + (right - left) // 2
          if nums[mid] < target:
              left = mid + 1
          else:
              right = mid
      return left

  # 2) Class 版本
  class Solution:
      def search(self, nums: list[int], target: int) -> int:
          return binary_search(nums, target)

      def searchRange(self, nums: list[int], target: int) -> list[int]:
          lo = lower_bound(nums, target)
          if lo == len(nums) or nums[lo] != target:
              return [-1, -1]
          hi = lower_bound(nums, target + 1) - 1
          return [lo, hi]
  ```
- **复杂度与边界条件**：时间 $O(\log n)$，空间 $O(1)$。边界：空数组、单元素、目标小于最小值或大于最大值、全相等数组。
- **常见错误**：混用开闭区间导致 `left = mid` 死循环，或越界访问 `nums[lo]` 前未检查 `lo == len(nums)`。
- **可选追问**：旋转排序数组（含/不含重复元素）如何做二分查找？在时间戳查找“最近过去帧（`<= t` 的最大下标）”如何用 `lower_bound` 变形实现？

---

### CODE-005：滑动窗口（无重复字符的最长子串 & 最小覆盖子串模板）

- **题目编号**：`CODE-005`
- **难度**：进阶
- **知识标签**：`Sliding Window`, `Two Pointers`, `HashMap`, `LeetCode 3/76`
- **考察重点**：右指针扩张维护窗口状态、满足/违背条件时左指针单调收缩，确保每个元素至多进出窗口各一次。
- **参考答案**：
  ```python
  # 1) 普通函数版本（无重复字符的最长子串）
  def length_of_longest_substring(s: str) -> int:
      last_pos: dict[str, int] = {}
      left = best = 0
      for right, ch in enumerate(s):
          if ch in last_pos and last_pos[ch] >= left:
              left = last_pos[ch] + 1
          last_pos[ch] = right
          best = max(best, right - left + 1)
      return best

  # 2) Class 版本
  class Solution:
      def lengthOfLongestSubstring(self, s: str) -> int:
          return length_of_longest_substring(s)
  ```
- **复杂度与边界条件**：时间 $O(n)$，空间 $O(\min(n, |\Sigma|))$（字符集大小）。边界：空串返回 0、全相同字符返回 1、含空格/Unicode 字符。
- **常见错误**：更新 `left` 时漏掉 `last_pos[ch] >= left` 导致左指针回退！
- **可选追问**：如果是 LeetCode 76「最小覆盖子串」（允许重复字符计数），收缩窗口的条件和状态维护变量 `valid` 怎么写？

---

### CODE-006：Top K（最小堆 $O(n\log k)$ 与快速选择均摊 $O(n)$）

- **题目编号**：`CODE-006`
- **难度**：进阶
- **知识标签**：`Top K`, `Heap`, `Quickselect`, `Partition`, `LeetCode 215`
- **考察重点**：区分在线流式数据（维护大小为 $k$ 的最小堆）与离线数组（随机基准 Quickselect + 三路划分防大量重复元素退化）。
- **参考答案**：
  ```python
  import heapq, random

  # 1) 普通函数版本（最小堆求前 K 大，适合海量流式数据）
  def top_k_heap(nums: list[int], k: int) -> list[int]:
      if k <= 0:
          return []
      if k >= len(nums):
          return sorted(nums, reverse=True)
      heap: list[int] = []
      for x in nums:
          if len(heap) < k:
              heapq.heappush(heap, x)
          elif x > heap[0]:
              heapq.heapreplace(heap, x)
      return sorted(heap, reverse=True)

  # 三路划分 Quickselect 求第 K 大（抗大量重复元素退化）
  def find_kth_largest(nums: list[int], k: int) -> int:
      if not 1 <= k <= len(nums):
          raise ValueError("k out of range")
      arr = list(nums)
      target = k - 1
      left, right = 0, len(arr) - 1
      while left <= right:
          pivot = arr[random.randint(left, right)]
          gt, i, lt = left, left, right  # 降序：[left..gt-1] > pivot, [gt..lt] == pivot, [lt+1..right] < pivot
          while i <= lt:
              if arr[i] > pivot:
                  arr[gt], arr[i] = arr[i], arr[gt]
                  gt += 1
                  i += 1
              elif arr[i] < pivot:
                  arr[i], arr[lt] = arr[lt], arr[i]
                  lt -= 1
              else:
                  i += 1
          if gt <= target <= lt:
              return pivot
          if target < gt:
              right = gt - 1
          else:
              left = lt + 1
      raise RuntimeError("unreachable")

  # 2) Class 版本
  class Solution:
      def findKthLargest(self, nums: list[int], k: int) -> int:
          return find_kth_largest(nums, k)
  ```
- **复杂度与边界条件**：最小堆时间 $O(n\log k)$、空间 $O(k)$；三路随机 Quickselect 期望时间 $O(n)$（最坏 $O(n^2)$）、空间 $O(1)$（原地）。边界：$k=1$、$k=n$、全相等数组、负数。
- **常见错误**：普通二路 Quickselect 遇到 10 万个全相同数字退化成 $O(n^2)$ 超时；求前 K 大错用最大堆占 $O(n)$ 空间。
- **可选追问**：在 10 亿条离线轨迹里选 Top-1000 高价值样本（单机内存装不下），怎么结合分片最小堆做外部 Top K？

---

### CODE-007：BFS 与 DFS（网格最短路径与连通块遍历）

- **题目编号**：`CODE-007`
- **难度**：基础
- **知识标签**：`BFS`, `DFS`, `Shortest Path`, `Graph`, `Grid`
- **考察重点**：BFS 必须在**入队时**立刻标记 visited（防重复入队爆内存），适合无权图最短路；DFS 适合连通性/路径搜索/拓扑排序（注意 Python 递归深度限制与显式栈写法）。
- **参考答案**：
  ```python
  from collections import deque

  # 1) 普通函数版本：BFS 求 0/1 网格从 (0,0) 到 (m-1,n-1) 最短步数（0 可走，1 障碍）
  def shortest_path_bfs(grid: list[list[int]]) -> int:
      if not grid or not grid[0] or grid[0][0] == 1 or grid[-1][-1] == 1:
          return -1
      m, n = len(grid), len(grid[0])
      if m == 1 and n == 1:
          return 0
      visited = {(0, 0)}
      q = deque([(0, 0, 0)])
      for_dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
      while q:
          r, c, dist = q.popleft()
          for dr, dc in for_dirs:
              nr, nc = r + dr, c + dc
              if 0 <= nr < m and 0 <= nc < n and grid[nr][nc] == 0 and (nr, nc) not in visited:
                  if nr == m - 1 and nc == n - 1:
                      return dist + 1
                  visited.add((nr, nc))
                  q.append((nr, nc, dist + 1))
      return -1

  # DFS（迭代栈，统计 1 连通岛屿数量）
  def count_islands_dfs(grid: list[list[str]]) -> int:
      if not grid or not grid[0]:
          return 0
      m, n = len(grid), len(grid[0])
      seen = [[False] * n for _ in range(m)]
      count = 0
      for r in range(m):
          for c in range(n):
              if grid[r][c] == "1" and not seen[r][c]:
                  count += 1
                  stack = [(r, c)]
                  seen[r][c] = True
                  while stack:
                      cr, cc = stack.pop()
                      for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                          nr, nc = cr + dr, cc + dc
                          if 0 <= nr < m and 0 <= nc < n and grid[nr][nc] == "1" and not seen[nr][nc]:
                              seen[nr][nc] = True
                              stack.append((nr, nc))
      return count

  # 2) Class 版本
  class Solution:
      def shortestPath(self, grid: list[list[int]]) -> int:
          return shortest_path_bfs(grid)

      def numIslands(self, grid: list[list[str]]) -> int:
          return count_islands_dfs(grid)
  ```
- **复杂度与边界条件**：时间 $O(mn)$，空间 $O(mn)$。边界：空网格、起点或终点本身是障碍、`1×1` 网格、无可达路径返回 `-1`。
- **常见错误**：BFS 在**出队时**才标记 visited，导致网格中同一节点被指数级重复入队 TLE/MLE。
- **可选追问**：如果每条边有不同正代价（比如不同区域运动碰撞风险不同），怎么把 BFS 升级成 Dijkstra 或 A*（启发函数需满足什么性质保证最优）？

---

### CODE-008：动态规划（完全背包零钱兑换 & 最长递增子序列）

- **题目编号**：`CODE-008`
- **难度**：进阶
- **知识标签**：`Dynamic Programming`, `Knapsack`, `LIS`, `State Transition`
- **考察重点**：明确状态定义、转移方程、初值设置、遍历顺序（0-1 背包倒序 vs 完全背包正序）与空间压缩。
- **参考答案**：
  ```python
  # 1) 普通函数版本（零钱兑换：最少硬币数）
  def coin_change(coins: list[int], amount: int) -> int:
      if amount < 0:
          return -1
      inf = amount + 1
      dp = [inf] * (amount + 1)
      dp[0] = 0
      for coin in coins:
          if coin <= 0:
              continue
          for a in range(coin, amount + 1):  # 完全背包正序遍历
              if dp[a - coin] + 1 < dp[a]:
                  dp[a] = dp[a - coin] + 1
      return -1 if dp[amount] == inf else dp[amount]

  # 2) Class 版本
  class Solution:
      def coinChange(self, coins: list[int], amount: int) -> int:
          return coin_change(coins, amount)
  ```
- **复杂度与边界条件**：时间 $O(n \cdot \text{amount})$，空间 $O(\text{amount})$。边界：`amount == 0` 返回 0、`coins` 为空或所有面额大于 `amount` 返回 `-1`。
- **常见错误**：混淆“组合数（外层物品内层容量）”与“排列数（外层容量内层物品）”；或把 0-1 背包与完全背包的内层遍历顺序写反。
- **可选追问**：动态规划的 Bellman 最优性原理与强化学习里的 Value Iteration（Bellman 方程）在数学结构上有什么本质联系？

---

## 第二部分：深度学习与 RL 代码题（10 题，PyTorch）

### CODE-009：手写 Scaled Dot-Product Self-Attention

- **题目编号**：`CODE-009`
- **难度**：基础
- **知识标签**：`PyTorch`, `Self-Attention`, `Causal Mask`, `Softmax`
- **考察重点**：`Q, K, V` 线性投影、`1/sqrt(d)` 缩放、因果/padding mask 数值安全填充。
- **参考答案**：
  ```python
  import math, torch, torch.nn as nn, torch.nn.functional as F

  class SelfAttention(nn.Module):
      def __init__(self, d_model: int, dropout: float = 0.0):
          super().__init__()
          self.d_model = d_model
          self.qkv = nn.Linear(d_model, 3 * d_model)
          self.out_proj = nn.Linear(d_model, d_model)
          self.dropout = nn.Dropout(dropout)

      def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
          # x: [B, L, D]; attn_mask: [B, L, L] or [L, L] bool (True = keep, False = mask out)
          q, k, v = self.qkv(x).chunk(3, dim=-1)
          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
          if attn_mask is not None:
              scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
          weights = self.dropout(F.softmax(scores, dim=-1))
          return self.out_proj(torch.matmul(weights, v))
  ```
- **复杂度与边界条件**：时间 $O(B L^2 D + B L D^2)$，空间 $O(B L^2 + B L D)$。边界：fp16 下不能用 `-1e9`（用 `torch.finfo(dtype).min`）；若整行 mask 全为 False 需防止 `softmax` 产生 NaN。
- **可选追问**：合并 `qkv` 一个大线性层相比三个独立 `Linear`，在 GPU 算子利用率上有什么优势？

---

### CODE-010：手写 Multi-Head Attention（MHA）

- **题目编号**：`CODE-010`
- **难度**：基础
- **知识标签**：`PyTorch`, `Multi-Head Attention`, `Tensor Reshape`
- **考察重点**：`[B, L, D] -> [B, H, L, d_k]` 拆头与合并（必须 `.contiguous()` 后再 `.view()`）、key padding mask 与 causal mask 广播叠加。
- **参考答案**：
  ```python
  import math, torch, torch.nn as nn, torch.nn.functional as F

  class MultiHeadAttention(nn.Module):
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

      def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor | None = None, is_causal: bool = False):
          B, L, D = x.shape
          q = self.q_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]
          k = self.k_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
          v = self.v_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)       # [B, H, L, L]
          if is_causal:
              causal = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
              scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
          if key_valid_mask is not None:
              scores = scores.masked_fill(~key_valid_mask[:, None, None, :], torch.finfo(scores.dtype).min)
          attn = self.dropout(F.softmax(scores, dim=-1))
          out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
          return self.out_proj(out)
  ```
- **复杂度与边界条件**：时间 $O(B L^2 D + B L D^2)$，空间 $O(B H L^2 + B L D)$。边界：`d_model % num_heads == 0`、`L == 1`、`key_valid_mask` 全 False 保护。
- **可选追问**：如何扩展支持 KV Cache 增量推理（返回 `(out, (k_cat, v_cat))`）？

---

### CODE-011：手写 Cross-Attention

- **题目编号**：`CODE-011`
- **难度**：基础
- **知识标签**：`PyTorch`, `Cross-Attention`, `Multimodal`, `VLA`
- **考察重点**：`query [B, Lq, Dq]` 与 `kv [B, Lkv, Dkv]` 异构维度/长度投影对齐，`kv_valid_mask [B, Lkv]` 正确广播。
- **参考答案**：
  ```python
  import math, torch, torch.nn as nn, torch.nn.functional as F

  class MultiHeadCrossAttention(nn.Module):
      def __init__(self, d_q: int, d_kv: int, d_model: int, num_heads: int, dropout: float = 0.0):
          super().__init__()
          assert d_model % num_heads == 0
          self.num_heads = num_heads
          self.d_head = d_model // num_heads
          self.q_proj = nn.Linear(d_q, d_model)
          self.k_proj = nn.Linear(d_kv, d_model)
          self.v_proj = nn.Linear(d_kv, d_model)
          self.out_proj = nn.Linear(d_model, d_q)
          self.dropout = nn.Dropout(dropout)

      def forward(self, query: torch.Tensor, kv: torch.Tensor, kv_valid_mask: torch.Tensor | None = None):
          B, Lq, _ = query.shape
          Lkv = kv.shape[1]
          q = self.q_proj(query).view(B, Lq, self.num_heads, self.d_head).transpose(1, 2)
          k = self.k_proj(kv).view(B, Lkv, self.num_heads, self.d_head).transpose(1, 2)
          v = self.v_proj(kv).view(B, Lkv, self.num_heads, self.d_head).transpose(1, 2)
          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, Lq, Lkv]
          if kv_valid_mask is not None:
              scores = scores.masked_fill(~kv_valid_mask[:, None, None, :], torch.finfo(scores.dtype).min)
          attn = self.dropout(F.softmax(scores, dim=-1))
          out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, -1)
          return self.out_proj(out)
  ```
- **复杂度与边界条件**：时间 $O(B L_q L_{kv} D + B (L_q D_q + L_{kv} D_{kv}) D)$，空间 $O(B H L_q L_{kv})$。边界：异构输入维度 `d_q != d_kv`（如 Action Expert 512 维查询 VLM 2048 维）。
- **可选追问**：如果 `kv` 在 Flow Matching 10 步去噪中保持不变，怎么改造 `forward` 避免每步重复执行 `k_proj` 和 `v_proj`？

---

### CODE-012：手写 LayerNorm

- **题目编号**：`CODE-012`
- **难度**：基础
- **知识标签**：`PyTorch`, `LayerNorm`, `Numerical Stability`
- **考察重点**：区分 `unbiased=False`（有偏总体方差，与 `nn.LayerNorm` 严格一致）、`eps` 放根号内防除零、fp16/bf16 下先转 fp32 求均值方差防精度溢出。
- **参考答案**：
  ```python
  import torch, torch.nn as nn

  class CustomLayerNorm(nn.Module):
      def __init__(self, normalized_shape: int, eps: float = 1e-5):
          super().__init__()
          self.eps = eps
          self.weight = nn.Parameter(torch.ones(normalized_shape))
          self.bias = nn.Parameter(torch.zeros(normalized_shape))

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          orig_dtype = x.dtype
          x_f = x.float()
          mean = x_f.mean(dim=-1, keepdim=True)
          var = ((x_f - mean) ** 2).mean(dim=-1, keepdim=True)  # unbiased=False
          y = (x_f - mean) * torch.rsqrt(var + self.eps)
          return y.to(orig_dtype) * self.weight + self.bias
  ```
- **复杂度与边界条件**：时间 $O(N)$，空间 $O(N)$（按总元素数 $N$）。边界：`var == 0`（常数向量）依赖 `eps`；`dim=-1` 仅跨特征维，不跨 batch 维（区别于 BatchNorm）。
- **可选追问**：RMSNorm 去掉了什么？为什么大模型更偏爱 RMSNorm？

---

### CODE-013：手写 Transformer Block（Pre-LN）

- **题目编号**：`CODE-013`
- **难度**：基础
- **知识标签**：`PyTorch`, `Transformer Block`, `Pre-LN`, `FFN`
- **考察重点**：Pre-LN 残差结构、FFN 4 倍扩维 + GELU + Dropout、模块复用。
- **参考答案**：
  ```python
  import torch, torch.nn as nn

  class TransformerBlock(nn.Module):
      def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
          super().__init__()
          self.norm1 = nn.LayerNorm(d_model)
          self.attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
          self.drop1 = nn.Dropout(dropout)
          self.norm2 = nn.LayerNorm(d_model)
          hidden = int(d_model * mlp_ratio)
          self.ffn = nn.Sequential(
              nn.Linear(d_model, hidden),
              nn.GELU(),
              nn.Dropout(dropout),
              nn.Linear(hidden, d_model),
              nn.Dropout(dropout),
          )

      def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor | None = None, is_causal: bool = False):
          x = x + self.drop1(self.attn(self.norm1(x), key_valid_mask=key_valid_mask, is_causal=is_causal))
          x = x + self.ffn(self.norm2(x))
          return x
  ```
- **复杂度与边界条件**：时间 $O(B L^2 D + B L D^2)$，空间 $O(B H L^2 + B L D)$。边界：残差连接要求输入输出维度严格一致。
- **可选追问**：如何把标准 Transformer Block 改造成 DiT 的 AdaLN-Zero Block（接收时间步条件 `t_emb`）？

---

### CODE-014：手写 LoRA Linear（含冻结基座、零初始化与推理合并）

- **题目编号**：`CODE-014`
- **难度**：基础
- **知识标签**：`PyTorch`, `LoRA`, `PEFT`, `Weight Merging`
- **考察重点**：冻结原权重、$A$ Kaiming 初始化 + $B$ 全零初始化、缩放 $\alpha / r$、支持推理期 `merge()` 零延迟合并与防重复合并标志。
- **参考答案**：
  ```python
  import math, torch, torch.nn as nn, torch.nn.functional as F

  class LoRALinear(nn.Module):
      def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
          super().__init__()
          assert r > 0
          self.base = base_linear
          self.base.weight.requires_grad_(False)
          if self.base.bias is not None:
              self.base.bias.requires_grad_(False)
          self.r = r
          self.scaling = alpha / r
          self.dropout = nn.Dropout(dropout)
          self.lora_A = nn.Parameter(torch.empty(r, base_linear.in_features))
          self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r))
          nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
          self.merged = False

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          out = self.base(x)
          if self.merged:
              return out
          delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
          return out + delta * self.scaling

      @torch.no_grad()
      def merge(self) -> None:
          if not self.merged:
              self.base.weight.add_((self.lora_B @ self.lora_A) * self.scaling)
              self.merged = True
  ```
- **复杂度与边界条件**：额外参数 $r(d_{\text{in}} + d_{\text{out}})$，额外前向 FLOPs $O(B L r (d_{\text{in}} + d_{\text{out}}))$，合并后额外延迟为 0。边界：`r <= 0` 校验、防重复 `merge()`、`A` 与 `B` 不能同时全零初始化。
- **可选追问**：为什么要先算 `x @ A^T` 再乘 `B^T`，而不是先算 `B @ A` 再乘 `x`？两者复杂度差多少？

---

### CODE-015：手写 Flow Matching 训练损失与 Euler ODE 采样

- **题目编号**：`CODE-015`
- **难度**：进阶
- **知识标签**：`PyTorch`, `Flow Matching`, `Rectified Flow`, `Euler ODE`
- **考察重点**：直线插值 $x_t = (1-t)x_0 + t x_1$、目标速度 $u_t = x_1 - x_0$、时间步广播 `[B, 1, 1]`、推理 `torch.no_grad()` 与步长 `dt = 1 / num_steps`。
- **参考答案**：
  ```python
  import torch, torch.nn.functional as F

  def flow_matching_loss(v_net, x1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
      # x1: [B, H, Da] 真实动作块
      B = x1.shape[0]
      x0 = torch.randn_like(x1)
      t = torch.rand(B, device=x1.device, dtype=x1.dtype)       # [B] in [0, 1)
      t_broad = t.view(B, *([1] * (x1.ndim - 1)))              # [B, 1, 1]
      xt = (1.0 - t_broad) * x0 + t_broad * x1
      target_v = x1 - x0
      pred_v = v_net(xt, t, cond)
      return F.mse_loss(pred_v, target_v)

  @torch.no_grad()
  def flow_matching_sample(v_net, shape: tuple[int, ...], cond: torch.Tensor, num_steps: int = 10) -> torch.Tensor:
      assert num_steps >= 1
      x = torch.randn(shape, device=cond.device, dtype=cond.dtype)
      dt = 1.0 / num_steps
      B = shape[0]
      for i in range(num_steps):
          t = torch.full((B,), i * dt, device=cond.device, dtype=cond.dtype)
          v = v_net(x, t, cond)
          x = x + dt * v
      return x
  ```
- **复杂度与边界条件**：单次采样前向 $N_{\text{steps}}$ 次，空间 $O(B H D_a)$。边界：`num_steps >= 1`、`t` 形状广播、`x0` 与 `x1` 设备/dtype 一致；训练时若配合 `valid_mask`（如 padding 步）须做 masked MSE。
- **可选追问**：如果想把 Euler 升级成二阶中点法（Midpoint / Heun ODE Solver），采样循环怎么改？精度和耗时怎么权衡？

---

### CODE-016：手写 Replay Buffer（预分配环形数组 + 均匀/分层采样）

- **题目编号**：`CODE-016`
- **难度**：基础
- **知识标签**：`RL`, `Replay Buffer`, `Ring Buffer`, `NumPy/PyTorch`
- **考察重点**：固定容量预分配 NumPy 内存（避免 Python list 频繁扩缩与碎片）、环形指针 `ptr = (ptr + 1) % cap`、区分 `terminated` 与 `truncated`。
- **参考答案**：
  ```python
  import numpy as np, torch

  class ReplayBuffer:
      def __init__(self, capacity: int, state_dim: int, action_dim: int, seed: int = 0):
          assert capacity > 0
          self.cap = capacity
          self.ptr = self.size = 0
          self.rng = np.random.default_rng(seed)
          self.s = np.zeros((capacity, state_dim), dtype=np.float32)
          self.a = np.zeros((capacity, action_dim), dtype=np.float32)
          self.r = np.zeros((capacity, 1), dtype=np.float32)
          self.s_next = np.zeros((capacity, state_dim), dtype=np.float32)
          self.terminated = np.zeros((capacity, 1), dtype=np.bool_)

      def add(self, s, a, r: float, s_next, terminated: bool) -> None:
          self.s[self.ptr] = s
          self.a[self.ptr] = a
          self.r[self.ptr, 0] = r
          self.s_next[self.ptr] = s_next
          self.terminated[self.ptr, 0] = terminated
          self.ptr = (self.ptr + 1) % self.cap
          self.size = min(self.size + 1, self.cap)

      def sample(self, batch_size: int, device: str = "cpu") -> dict[str, torch.Tensor]:
          if self.size == 0 or batch_size <= 0:
              raise ValueError("Cannot sample from empty buffer or non-positive batch_size")
          replace = self.size < batch_size
          idx = self.rng.choice(self.size, size=batch_size, replace=replace)
          return {
              "s": torch.as_tensor(self.s[idx], device=device),
              "a": torch.as_tensor(self.a[idx], device=device),
              "r": torch.as_tensor(self.r[idx], device=device),
              "s_next": torch.as_tensor(self.s_next[idx], device=device),
              "terminated": torch.as_tensor(self.terminated[idx], device=device),
          }
  ```
- **复杂度与边界条件**：`add` 时间 $O(d_s + d_a)$，`sample` 时间 $O(B(d_s + d_a))$，空间 $O(\text{cap}\cdot(2d_s + d_a))$。边界：未满 `batch_size` 时是否允许放回采样或拒绝采样、满容量环形覆盖。
- **可选追问**：如何在此基础上改造成支持 `contact_pos / contact_neg / free_space` 三桶分层采样的线程安全 Buffer？

---

### CODE-017：手写 TD3 Actor 与 Critic 更新（含双 Critic、噪声平滑、延迟更新）

- **题目编号**：`CODE-017`
- **难度**：进阶
- **知识标签**：`PyTorch`, `TD3`, `Actor-Critic`, `Target Smoothing`, `Delayed Update`
- **考察重点**：`torch.no_grad()` 算 TD Target、裁剪目标动作噪声、`min(Q1', Q2')`、更新 Actor 时冻结 Critic 梯度避免无谓计算开销、仅在 `step % policy_delay == 0` 时更新 Actor 与 Target。
- **参考答案**：
  ```python
  import torch, torch.nn.functional as F

  def td3_update_step(
      actor, actor_target, critic, critic_target,
      actor_opt, critic_opt, batch: dict[str, torch.Tensor], *,
      step: int, gamma: float = 0.99, tau: float = 0.005,
      policy_noise: float = 0.2, noise_clip: float = 0.5,
      action_limit: float = 1.0, policy_delay: int = 2,
  ) -> dict[str, float]:
      s, a, r, s_next, term = batch["s"], batch["a"], batch["r"], batch["s_next"], batch["terminated"]
      # 1. Critic 更新
      with torch.no_grad():
          noise = (torch.randn_like(a) * policy_noise).clamp(-noise_clip, noise_clip)
          next_a = (actor_target(s_next) + noise).clamp(-action_limit, action_limit)
          tq1, tq2 = critic_target(s_next, next_a)
          target_q = r + gamma * (~term).float() * torch.minimum(tq1, tq2)

      q1, q2 = critic(s, a)
      critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
      critic_opt.zero_grad(set_to_none=True)
      critic_loss.backward()
      critic_opt.step()

      metrics = {"critic_loss": float(critic_loss.detach())}
      # 2. 延迟 Actor 与 Target 更新
      if step % policy_delay == 0:
          for p in critic.parameters():
              p.requires_grad_(False)
          try:
              pred_a = actor(s)
              actor_loss = -critic(s, pred_a)[0].mean()
              actor_opt.zero_grad(set_to_none=True)
              actor_loss.backward()
              actor_opt.step()
              metrics["actor_loss"] = float(actor_loss.detach())
          finally:
              for p in critic.parameters():
                  p.requires_grad_(True)
          soft_update(critic_target, critic, tau)
          soft_update(actor_target, actor, tau)
      return metrics
  ```
- **复杂度与边界条件**：单步计算复杂度为 2 次 Critic 前向 + 1 次反向（延迟步加 1 次 Actor 反向）。边界：`try...finally` 恢复 Critic `requires_grad` 防异常泄露；`r` / `term` / `tq1` 形状统一为 `[B, 1]` 防隐式广播成 `[B, B]`！
- **可选追问**：在 `MoCo-VLA` 的块级残差 RL 里，`target_q` 如何扩展成带 `valid_mask` 和 `executed_steps` 的变长 `chunk_td_target`？`actor_loss` 如何叠加上 BC Loss 与刚度锚定正则？

---

### CODE-018：手写 Soft Update（Polyak EMA）

- **题目编号**：`CODE-018`
- **难度**：基础
- **知识标签**：`PyTorch`, `Soft Update`, `EMA`, `Target Network`
- **考察重点**：`torch.no_grad()` 下原地更新（`lerp_` 或 `mul_`/`add_`）不创建计算图、零额外显存拷贝、参数校验 `0 < tau <= 1`。
- **参考答案**：
  ```python
  import torch, torch.nn as nn

  @torch.no_grad()
  def soft_update(target_net: nn.Module, source_net: nn.Module, tau: float = 0.005) -> None:
      if not (0.0 < tau <= 1.0):
          raise ValueError(f"tau must be in (0, 1], got {tau}")
      for tp, sp in zip(target_net.parameters(), source_net.parameters(), strict=True):
          tp.lerp_(sp, tau)  # 等价于 tp = (1 - tau) * tp + tau * sp
  ```
- **复杂度与边界条件**：时间 $O(|\theta|)$，额外空间 $O(1)$。边界：`strict=True` 防止两网络结构不一致静默截断；忘记 `@torch.no_grad()` 会触发原地修改叶张量报错或显存泄漏。
- **可选追问**：如果网络里包含 `BatchNorm` 的 `running_mean` / `running_var`（属于 `buffers` 而非 `parameters`），只遍历 `parameters()` 会遗漏什么？

---

## 第三部分：机器人代码题（7 题，Python / NumPy）

### CODE-019：四元数乘法（Hamilton Product）

- **题目编号**：`CODE-019`
- **难度**：基础
- **知识标签**：`Quaternion`, `SO(3)`, `Hamilton Product`, `NumPy`
- **考察重点**：明确约定存储顺序（如 `[w, x, y, z]` vs `[x, y, z, w]`），非交换性 $q_1 \otimes q_2 \neq q_2 \otimes q_1$，支持单样本与批量计算。
- **参考答案**：
  ```python
  import numpy as np

  def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
      """Hamilton 乘积，约定四元数格式为 [w, x, y, z]，支持 [4] 或 [..., 4]。"""
      q1, q2 = np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64)
      w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
      w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
      w = w1*w2 - x1*x2 - y1*y2 - z1*z2
      x = w1*x2 + x1*w2 + y1*z2 - z1*y2
      y = w1*y2 - x1*z2 + y1*w2 + z1*x2
      z = w1*z2 + x1*y2 - y1*x2 + z1*w2
      return np.stack([w, x, y, z], axis=-1)
  ```
- **复杂度与边界条件**：时间 $O(N)$，空间 $O(N)$（单四元数 $O(1)$）。边界：多次连乘后浮点误差会破坏单位范数，工程上应定期重新归一化；面试时务必先口头声明 `[w, x, y, z]` 还是 SciPy 的 `[x, y, z, w]` 顺序！
- **可选追问**：给定单位四元数 $q$，如何用四元数乘法把三维向量 $v \in \mathbb{R}^3$ 旋转到新坐标系（$q \otimes [0, v] \otimes q^*$）？

---

### CODE-020：四元数 SLERP 球面线性插值

- **题目编号**：`CODE-020`
- **难度**：进阶
- **知识标签**：`SLERP`, `Quaternion`, `Trajectory Interpolation`, `NumPy`
- **考察重点**：归一化、双覆盖最短路径翻转（`dot < 0` 取反）、`dot -> 1` 退化 NLERP 防除零、`arccos` 输入裁剪 `[-1, 1]` 防 NaN。
- **参考答案**：
  ```python
  import numpy as np

  def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
      q1 = np.asarray(q1, dtype=np.float64)
      q2 = np.asarray(q2, dtype=np.float64)
      n1, n2 = np.linalg.norm(q1), np.linalg.norm(q2)
      if n1 == 0.0 or n2 == 0.0:
          raise ValueError("Zero-norm quaternion")
      q1, q2 = q1 / n1, q2 / n2
      dot = float(np.dot(q1, q2))
      if dot < 0.0:  # 最短路径，防止绕大圈旋转近 360 度
          q2 = -q2
          dot = -dot
      dot = min(dot, 1.0)
      if dot > 0.9995:  # 夹角极小，退化 NLERP 防 sin(theta)->0 除零
          res = (1.0 - t) * q1 + t * q2
          return res / np.linalg.norm(res)
      theta = np.arccos(dot)
      sin_theta = np.sin(theta)
      w1 = np.sin((1.0 - t) * theta) / sin_theta
      w2 = np.sin(t * theta) / sin_theta
      res = w1 * q1 + w2 * q2
      return res / np.linalg.norm(res)
  ```
- **复杂度与边界条件**：时间 $O(1)$，空间 $O(1)$。边界：零范数输入、`q1 == q2`、`q1 == -q2`、浮点误差导致 `dot = 1.0000000002`、`t=0` 或 `t=1`。
- **可选追问**：如果要对 $N$ 个时间采样点向量化批量算 SLERP，怎么避免 Python 循环？

---

### CODE-021：齐次变换矩阵 $T \in SE(3)$ 快速求逆

- **题目编号**：`CODE-021`
- **难度**：基础
- **知识标签**：`SE(3)`, `Homogeneous Transform`, `Robotics Geometry`, `NumPy`
- **考察重点**：利用旋转子块正交性 $R^{-1} = R^T$ 写出解析逆，避免通用高斯消元 `np.linalg.inv` 的 $O(n^3)$ 数值误差与慢开销。
- **参考答案**：
  ```python
  import numpy as np

  def invert_se3(T: np.ndarray) -> np.ndarray:
      """解析求 4x4 刚体齐次变换矩阵的逆：T^{-1} = [[R^T, -R^T t], [0, 1]]。"""
      T = np.asarray(T, dtype=np.float64)
      if T.shape != (4, 4):
          raise ValueError(f"Expected (4, 4), got {T.shape}")
      R = T[:3, :3]
      t = T[:3, 3]
      T_inv = np.eye(4, dtype=np.float64)
      T_inv[:3, :3] = R.T
      T_inv[:3, 3] = -R.T @ t
      return T_inv
  ```
- **复杂度与边界条件**：时间 $O(1)$（仅 1 次 $3\times 3$ 转置与矩阵向量乘），空间 $O(1)$。边界：仅适用于纯刚体变换（无缩放/剪切，需满足 $R^T R = I, \det R = 1$ 且末行 `[0, 0, 0, 1]`）。
- **可选追问**：为什么连乘 1000 次齐次变换矩阵后 $R$ 可能轻微偏离正交群 $SO(3)$？怎么用 SVD 把它投影回最近的合法旋转矩阵？

---

### CODE-022：坐标系转换（点、位姿与六维 Wrench 伴随变换）

- **题目编号**：`CODE-022`
- **难度**：进阶
- **知识标签**：`Coordinate Transform`, `SE(3)`, `Wrench Transform`, `NumPy`
- **考察重点**：熟练实现 3D 点云批量变换、相机到基座的位姿变换，以及传感器系到 TCP 系的六维力/力矩搬移。
- **参考答案**：
  ```python
  import numpy as np

  def transform_points(points: np.ndarray, T_dst_src: np.ndarray) -> np.ndarray:
      """批量将 src 系下 [N, 3] 点变换到 dst 系。"""
      pts = np.asarray(points, dtype=np.float64)
      R, t = T_dst_src[:3, :3], T_dst_src[:3, 3]
      return pts @ R.T + t

  def wrench_sensor_to_tcp(
      wrench_sensor: np.ndarray,      # [6]: [fx, fy, fz, tx, ty, tz]
      R_sensor_to_tcp: np.ndarray,    # [3, 3]
      offset_m_in_tcp: np.ndarray,    # [3]: 传感器原点指向 TCP 作用点（在 TCP 系表达）
  ) -> np.ndarray:
      f_tcp = R_sensor_to_tcp @ wrench_sensor[:3]
      tau_tcp = R_sensor_to_tcp @ wrench_sensor[3:6] - np.cross(offset_m_in_tcp, f_tcp)
      return np.concatenate([f_tcp, tau_tcp])
  ```
- **复杂度与边界条件**：点变换时间 $O(N)$、空间 $O(N)$；Wrench 变换时间 $O(1)$、空间 $O(1)$。边界：`points` 为空 `[0, 3]`、单点 `[3]` 兼容、`offset_m_in_tcp` 方向符号极易写反。
- **可选追问**：写出完整的 $6\times 6$ 伴随矩阵（Adjoint Matrix）表示空间速度 Twist 与广义力 Wrench 之间的对偶变换关系。

---

### CODE-023：离散位置型导纳控制（半隐式欧拉 + 软死区 + 接触冻结 + Anti-Windup）

- **题目编号**：`CODE-023`
- **难度**：进阶
- **知识标签**：`Admittance Control`, `Semi-Implicit Euler`, `Deadzone`, `Anti-Windup`
- **考察重点**：软死区连续性、临界阻尼联动、接触冻结迟滞置零刚度、速度/位移限幅与边界速度防饱和。
- **参考答案**：
  ```python
  import numpy as np

  def admittance_step(
      delta: np.ndarray, vel: np.ndarray, force: np.ndarray,
      M: np.ndarray, K: np.ndarray, dt: float, *,
      damping_ratio: float = 1.0, deadzone: float = 3.0,
      max_vel: float = 0.03, max_delta: float = 0.05,
      frozen: np.ndarray | None = None,
  ) -> tuple[np.ndarray, np.ndarray]:
      if dt <= 0 or np.any(M <= 0) or np.any(K < 0):
          raise ValueError("Invalid dt, M, or K")
      D = 2.0 * damping_ratio * np.sqrt(M * np.maximum(K, 1e-6))
      f_eff = np.sign(force) * np.maximum(np.abs(force) - deadzone, 0.0)
      k_eff = np.where(frozen, 0.0, K) if frozen is not None else K
      acc = (f_eff - D * vel - k_eff * delta) / M
      vel_next = np.clip(vel + acc * dt, -max_vel, max_vel)
      delta_raw = delta + vel_next * dt
      delta_next = np.clip(delta_raw, -max_delta, max_delta)
      at_bound = (delta_raw != delta_next) & (np.sign(vel_next) == np.sign(delta_raw))
      vel_next = np.where(at_bound, 0.0, vel_next)
      return delta_next, vel_next
  ```
- **复杂度与边界条件**：时间 $O(d)$（$d=3$ 或 $6$），空间 $O(d)$。边界：`M <= 0`、`dt <= 0`、`K == 0` 时防止阻尼塌缩为 0、非有限力值检测。
- **可选追问**：如果在 `dt = 0.01 s`（100 Hz）下把阻尼 $D$ 调得极大导致 $D \Delta t / M > 2$，半隐式欧拉会发生什么数值现象？怎么用精确指数解析解或限制最大步长解决？

---

### CODE-024：Action Chunk 时间对齐（过期过滤、未来原子替换与任意时刻插值查询）

- **题目编号**：`CODE-024`
- **难度**：进阶
- **知识标签**：`Async Inference`, `Action Chunk`, `Timeline Alignment`, `Binary Search`
- **考察重点**：依据 `origin_timestamp_s` 和步长 `step_dt` 为新 Chunk 赋绝对执行时间、丢弃早于 `now + margin` 的过期前缀、从切换点原子替换旧队列并支持 $O(\log N)$ 插值查询。
- **参考答案**：
  ```python
  import bisect
  import numpy as np

  class ActionTimeline:
      def __init__(self, step_dt: float, execution_margin_s: float = 0.02):
          self.step_dt = step_dt
          self.margin = execution_margin_s
          self.times: list[float] = []
          self.actions: list[np.ndarray] = []

      def merge_chunk(self, chunk: np.ndarray, origin_ts: float, now_s: float) -> int:
          """过滤过期步，并用新 Chunk 原子替换 replace_from 之后的未来轨迹，返回保留步数。"""
          valid_t, valid_a = [], []
          cutoff = now_s + self.margin
          for i, act in enumerate(chunk):
              t_exec = origin_ts + i * self.step_dt
              if t_exec >= cutoff:
                  valid_t.append(t_exec)
                  valid_a.append(np.asarray(act, dtype=np.float64))
          if not valid_t:
              return 0
          replace_from = valid_t[0]
          keep_idx = bisect.bisect_left(self.times, replace_from)
          self.times = self.times[:keep_idx] + valid_t
          self.actions = self.actions[:keep_idx] + valid_a
          return len(valid_t)

      def query(self, t_now: float) -> np.ndarray | None:
          """查询 t_now 处线性插值动作（姿态分量实战中需换 SLERP）。"""
          if not self.times:
              return None
          if t_now <= self.times[0]:
              return self.actions[0].copy()
          if t_now >= self.times[-1]:
              return self.actions[-1].copy()
          idx = bisect.bisect_right(self.times, t_now)
          t0, t1 = self.times[idx - 1], self.times[idx]
          alpha = (t_now - t0) / max(t1 - t0, 1e-9)
          return (1.0 - alpha) * self.actions[idx - 1] + alpha * self.actions[idx]
  ```
- **复杂度与边界条件**：`merge_chunk` 时间 $O(N + H)$，`query` 时间 $O(\log N)$，空间 $O(N)$。边界：整块 Chunk 全部过期返回 0（保持旧队列不误清空）、空队列查询返回 `None`、时间戳重复防除零。
- **可选追问**：如果在 `query` 时想自动清理掉太旧的历史点防止 `self.times` 无限增长，以及把 6D 位姿中的旋转部分换成 SLERP，怎么改？

---

### CODE-025：多传感器时间戳匹配（固定网格 + 最近过去帧 + 过期告警）

- **题目编号**：`CODE-025`
- **难度**：进阶
- **知识标签**：`Multi-Sensor Sync`, `Nearest Past`, `Binary Search`, `Clock Skew`
- **考察重点**：保证严格因果性（只取 `ts <= t_grid` 的最新帧），检测过期/缺失（`t_grid - ts > max_age`），并返回每路对齐偏差 `skew` 供质量审计。
- **参考答案**：
  ```python
  import bisect

  def align_nearest_past(
      streams: dict[str, tuple[list[float], list]],  # name -> (升序时间戳列表, 样本列表)
      grid_times: list[float],
      max_age_s: dict[str, float],
  ) -> list[dict]:
      """按固定时间网格对多路异步传感器执行最近过去帧因果对齐。"""
      aligned = []
      for t_grid in grid_times:
          frame = {"grid_time": t_grid, "data": {}, "skew": {}, "stale": []}
          for name, (ts_list, samples) in streams.items():
              idx = bisect.bisect_right(ts_list, t_grid) - 1  # 最大满足 ts <= t_grid 的下标
              if idx < 0:
                  frame["data"][name] = None
                  frame["skew"][name] = None
                  frame["stale"].append(name)
                  continue
              skew = t_grid - ts_list[idx]
              frame["data"][name] = samples[idx]
              frame["skew"][name] = skew
              if skew > max_age_s.get(name, float("inf")):
                  frame["stale"].append(name)
          aligned.append(frame)
      return aligned
  ```
- **复杂度与边界条件**：时间 $O(M \cdot K \cdot \log N)$（$M$ 网格点数、$K$ 传感器数、$N$ 单路长度；若网格单调递增可用双指针优化至 $O(M \cdot K + \sum N_k)$！），空间 $O(M \cdot K)$。边界：某路传感器在 `t_grid` 前尚未产出任何帧（`idx == -1`）、空流、传感器卡死导致 `skew > max_age_s` 标记 `stale`。
- **可选追问**：离线批处理海量轨迹时，如何把上面 $O(M \log N)$ 的二分查找改写成 $O(M + N)$ 的单调双指针版本？如果允许某路外设存在已知固定传输延迟 `offset_s`，应该加在 `t_grid` 还是减在 `ts_list` 上？

---

## 第四部分：CSDN 面经高频补充算法与数学题（6 题，含 Class 版与函数版）

### CODE-026：矩阵顺时针旋转 90 度（LeetCode 48）

- **题目编号**：`CODE-026`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #4）
- **更新时间**：`2026-12-21`
- **难度**：基础
- **知识标签**：`Matrix`, `In-place`, `LeetCode 48`
- **考察重点**：原地旋转 $n 	imes n$ 矩阵：**先沿主对角线转置，再逐行左右翻转**。
- **参考答案**：
  ```python
  # 1) 普通函数版本
  def rotate_matrix(matrix: list[list[int]]) -> None:
      n = len(matrix)
      for i in range(n):
          for j in range(i + 1, n):
              matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
      for row in matrix:
          row.reverse()

  # 2) Class 版本
  class Solution:
      def rotate(self, matrix: list[list[int]]) -> None:
          rotate_matrix(matrix)
  ```
- **复杂度与边界条件**：时间 $O(n^2)$，空间 $O(1)$（原地）。边界：空矩阵、`1×1` 矩阵；逆时针旋转 90° 则改为“先逐行左右翻转再转置”。
- **可选追问**：如果是 $m 	imes n$ 非方阵旋转 90°（需开新矩阵），下标映射关系是什么？

---

### CODE-027：环形链表 II——找入环节点（LeetCode 142）

- **题目编号**：`CODE-027`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #7）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`Linked List`, `Floyd Cycle Detection`, `Two Pointers`, `LeetCode 142`
- **考察重点**：快慢指针判环 + 相遇后重置一指针回 `head` 同速前进再相遇即为入环点（$a = c + (k-1)(b+c)$）。
- **参考答案**：
  ```python
  class ListNode:
      def __init__(self, val: int = 0, next: "ListNode | None" = None):
          self.val = val
          self.next = next

  # 1) 普通函数版本
  def detect_cycle(head: ListNode | None) -> ListNode | None:
      slow = fast = head
      while fast and fast.next:
          slow = slow.next
          fast = fast.next.next
          if slow is fast:
              ptr = head
              while ptr is not slow:
                  ptr = ptr.next
                  slow = slow.next
              return ptr
      return None

  # 2) Class 版本
  class Solution:
      def detectCycle(self, head: ListNode | None) -> ListNode | None:
          return detect_cycle(head)
  ```
- **复杂度与边界条件**：时间 $O(n)$，空间 $O(1)$。边界：空链表、单节点无环、单节点自环。
- **可选追问**：请用 3 行代数推导证明为什么 `ptr` 从 `head` 和 `slow` 从相遇点同速出发必定刚好在入环点相遇？

---

### CODE-028：搜索二维有序矩阵（LeetCode 74）

- **题目编号**：`CODE-028`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #8）
- **更新时间**：`2026-12-21`
- **难度**：基础
- **知识标签**：`Binary Search`, `Matrix`, `LeetCode 74`
- **考察重点**：将每行递增且行首大于上行尾的 $m 	imes n$ 矩阵逻辑拉平成一维有序数组做一次二分查找。
- **参考答案**：
  ```python
  # 1) 普通函数版本
  def search_matrix(matrix: list[list[int]], target: int) -> bool:
      if not matrix or not matrix[0]:
          return False
      m, n = len(matrix), len(matrix[0])
      left, right = 0, m * n - 1
      while left <= right:
          mid = left + (right - left) // 2
          val = matrix[mid // n][mid % n]
          if val == target:
              return True
          if val < target:
              left = mid + 1
          else:
              right = mid - 1
      return False

  # 2) Class 版本
  class Solution:
      def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
          return search_matrix(matrix, target)
  ```
- **复杂度与边界条件**：时间 $O(\log(mn))$，空间 $O(1)$。边界：空矩阵、单元素矩阵、目标不在值域内。
- **可选追问**：如果改为“每行递增且每列递增，但行首不保证大于上行尾”（LeetCode 240），还能拉平二分吗？应改用什么策略（从右上角 Z 字查找 $O(m+n)$）？

---

### CODE-029：二分法求平方根（整数版与浮点精度版，LeetCode 69）

- **题目编号**：`CODE-029`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #10）
- **更新时间**：`2026-12-21`
- **难度**：基础
- **知识标签**：`Binary Search`, `Numerical`, `LeetCode 69`
- **考察重点**：整数向下取整二分，以及给定误差 `eps` 的浮点平方根（注意 `0 < x < 1` 时右边界需设为 `max(1.0, x)`！）。
- **参考答案**：
  ```python
  # 1) 普通函数版本（整数向下取整 + 浮点高精度版）
  def my_sqrt_int(x: int) -> int:
      if x < 0:
          raise ValueError("x must be non-negative")
      left, right, ans = 0, x, 0
      while left <= right:
          mid = left + (right - left) // 2
          if mid * mid <= x:
              ans = mid
              left = mid + 1
          else:
              right = mid - 1
      return ans

  def my_sqrt_float(x: float, eps: float = 1e-7) -> float:
      if x < 0:
          raise ValueError("x must be non-negative")
      lo, hi = 0.0, max(1.0, float(x))
      while hi - lo > eps:
          mid = (lo + hi) * 0.5
          if mid * mid <= x:
              lo = mid
          else:
              hi = mid
      return (lo + hi) * 0.5

  # 2) Class 版本
  class Solution:
      def mySqrt(self, x: int) -> int:
          return my_sqrt_int(x)
  ```
- **复杂度与边界条件**：时间 $O(\log x)$（浮点版 $O(\log(\max(1,x)/	ext{eps}))$），空间 $O(1)$。边界：`x = 0`、`x = 1`、`x < 0`、`x = 0.25`（此时 $\sqrt{0.25} = 0.5 > 0.25$，若 `hi = x` 就错了！）。
- **可选追问**：如何用牛顿迭代法实现更快的二次收敛开平方根？

---

### CODE-030：接雨水（双指针 $O(1)$ 空间，LeetCode 42）

- **题目编号**：`CODE-030`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #11）
- **更新时间**：`2026-12-21`
- **难度**：困难
- **知识标签**：`Two Pointers`, `Monotonic Stack`, `LeetCode 42`
- **考察重点**：双指针维护 `left_max` / `right_max`——哪一侧更矮就先结算哪一侧，因为该侧积水高度只受自身侧最大值限制。
- **参考答案**：
  ```python
  # 1) 普通函数版本（双指针最优空间）
  def trap_rain_water(height: list[int]) -> int:
      left, right = 0, len(height) - 1
      left_max = right_max = water = 0
      while left < right:
          if height[left] < height[right]:
              if height[left] >= left_max:
                  left_max = height[left]
              else:
                  water += left_max - height[left]
              left += 1
          else:
              if height[right] >= right_max:
                  right_max = height[right]
              else:
                  water += right_max - height[right]
              right -= 1
      return water

  # 2) Class 版本
  class Solution:
      def trap(self, height: list[int]) -> int:
          return trap_rain_water(height)
  ```
- **复杂度与边界条件**：时间 $O(n)$，空间 $O(1)$。边界：长度 `< 3` 返回 `0`、全递增/递减数组返回 `0`、全相等返回 `0`。
- **可选追问**：如果改为二维接雨水（LeetCode 407），为什么双指针不再适用而要换成小根堆 BFS？

---

### CODE-031：概率题——单位圆内均匀随机点到圆心的期望路径长度

- **题目编号**：`CODE-031`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（5 #12）
- **更新时间**：`2026-12-21`
- **难度**：基础
- **知识标签**：`Probability`, `Monte Carlo`, `Uniform Sampling`, `ByteDance/Xiaomi`
- **考察重点**：经典易错概率陷阱！**圆内面积均匀随机采样不能令 `r ~ U(0, R)`（那样点会扎堆在圆心！），正确是 `r = R * sqrt(U)`**，从而期望距离 $\mathbb{E}[r] = \int_0^R r \cdot rac{2r}{R^2}\,dr = \mathbf{rac{2}{3} R}$（不是 $rac{1}{2} R$！）。
- **参考答案**：
  ```python
  import math, random

  # 1) 普通函数版本（蒙特卡洛验证：正确采样 r = R * sqrt(u) -> 趋近 2R/3）
  def expected_radius_mc(radius: float = 1.0, samples: int = 200_000, seed: int = 42) -> float:
      if radius < 0 or samples <= 0:
          raise ValueError("radius must be >= 0 and samples must be > 0")
      rng = random.Random(seed)
      total = sum(radius * math.sqrt(rng.random()) for _ in range(samples))
      return total / samples

  # 2) Class 版本
  class CircleExpectation:
      def analytic(self, radius: float = 1.0) -> float:
          return (2.0 / 3.0) * radius

      def simulate(self, radius: float = 1.0, samples: int = 200_000, seed: int = 42) -> float:
          return expected_radius_mc(radius, samples, seed)
  ```
- **复杂度与边界条件**：解析解时间 $O(1)$；蒙特卡洛时间 $O(N)$、空间 $O(1)$。边界：`radius == 0` 返回 `0`。核心陷阱：错误地直接 `r = R * random()` 会算出 `R/2`。
- **可选追问**：如果从圆内均匀随机点改为**三维球体内**均匀随机点，期望距离是多少？（$rac{3}{4}R$，因为 $r = R \cdot U^{1/3}$！）

# 深度学习与 Transformer 题库（Deep Learning & Transformer）

> 本题库已完整融合候选人历史关注问题（#01 共 24 项），并按面试深挖逻辑去重与扩展。每题包含题目编号、覆盖原题、难度、知识标签、考察重点、参考答案、常见错误及可选追问。

---

## DL-001：Transformer 完整计算流程、Q/K/V 物理含义与特征投影

- **题目编号**：`DL-001`
- **覆盖原题**：Transformer 的完整计算流程是什么？｜Attention(Q,K,V) 分别代表什么？｜Q、K、V 是如何通过输入特征计算得到的？｜多层 Transformer 每一层究竟更新了什么？
- **难度**：基础
- **知识标签**：`Transformer`, `QKV Projection`, `Residual Stream`, `FFN`
- **考察重点**：
  - 完整写出输入张量 $X \in \mathbb{R}^{B \times L \times D}$ 经过位置编码、LN、MHA、残差连接、FFN 的张量维度流转。
  - 准确解释 $Q = XW_Q, K = XW_K, V = XW_V$ 的线性投影机制，以及多层 Transformer 是在“同一残差流（Residual Stream）”上逐层增量细化每个 Token 的上下文表征。
- **参考答案**：
  1. **完整计算流程**（以 Pre-LN Block 为例）：输入序列经 Embedding + 位置编码（Sinusoidal / RoPE）得到 $X^{(0)} \in \mathbb{R}^{B \times L \times D}$；第 $\ell$ 层依次执行：
     $$H^{(\ell)} = X^{(\ell-1)} + \text{MHA}(\text{LN}(X^{(\ell-1)})), \qquad X^{(\ell)} = H^{(\ell)} + \text{FFN}(\text{LN}(H^{(\ell)}))$$
     其中 $\text{FFN}(x) = W_2 \sigma(W_1 x)$（或 SwiGLU）逐 Token 独立做非线性通道混合。
  2. **Q/K/V 含义与计算**：给定输入特征 $X \in \mathbb{R}^{B \times L \times D}$，通过三组可学习线性投影矩阵 $W_Q, W_K, W_V \in \mathbb{R}^{D \times D}$ 映射到查询空间 $Q$（“当前 Token 想找什么信息”）、键空间 $K$（“每个 Token 对外暴露的检索索引/标签”）和值空间 $V$（“被检索命中后实际要聚合的内容”）。
  3. **多层究竟更新了什么**：序列长度 $L$ 和通道维 $D$ 保持不变，但**每个 Token 对应的隐藏向量 $h_i^{(\ell)}$ 都在残差流上被迭代精炼**——浅层主要聚合局部/低级特征（边缘、局部邻域），中深层逐步完成跨模态对齐、全局语义整合与面向任务的决策表征构建。
- **常见错误**：
  - 误以为 $Q, K, V$ 分别是“三个不同的输入张量”（在 Self-Attention 中三者均由同一输入 $X$ 经不同权重矩阵投影而来）。
  - 忽略 FFN 是逐位置（Position-wise）独立的，说不清 MHA（跨 Token 信息路由）与 FFN（单 Token 非线性特征变换/记忆提取）的分工。
- **可选追问**：
  1. 既然每层输入输出维度都是 `[B, L, D]`，为什么不能只用 1 层宽 Transformer，而一定要堆叠多层？
  2. RoPE（旋转位置编码）作用在 Q/K 上而不作用在 V 上，背后的数学原因是什么？

---

## DL-002：Self-Attention vs Cross-Attention、多头机制与缩放因子 $\sqrt{d_k}$

- **题目编号**：`DL-002`
- **覆盖原题**：Self-Attention 与 Cross-Attention 有什么区别？｜Cross-Attention 中 Q、K、V 分别来自哪里？｜Multi-Head Attention 为什么需要多个头？｜Attention 为什么除以根号 dk？
- **难度**：基础
- **知识标签**：`Self-Attention`, `Cross-Attention`, `Multi-Head`, `Gradient Vanishing`
- **考察重点**：
  - 准确指出 Cross-Attention 中 $Q$ 来自目标序列（如 Action Tokens / Action Query），$K, V$ 来自条件/上下文序列（如 VLM / 图像 / 触觉特征）。
  - 从方差推导（$\text{Var}(q \cdot k) = d_k$）解释除以 $\sqrt{d_k}$ 如何防止 Softmax 饱和与梯度消失。
- **参考答案**：
  1. **Self vs Cross-Attention**：Self-Attention 的 $Q, K, V$ 均源于同一序列 $X$，用于建模序列内部全局依赖，注意力矩阵形状 `[B, H, L, L]`；Cross-Attention 的 **$Q$ 来自需要被更新的目标序列**（如长度 $L_q$ 的动作查询），**$K, V$ 来自提供外部条件的源序列**（如长度 $L_{kv}$ 的视觉/语言/触觉特征），注意力矩阵形状 `[B, H, L_q, L_{kv}]`，实现单向信息读取。
  2. **Multi-Head 的作用**：将 $D$ 维拆成 $H$ 个维度为 $d_k = D/H$ 的独立子空间，使不同 Head 可以并行关注不同语义/空间/时间关系（如一个头关注目标物体位置、一个头关注末端夹爪、一个头关注触觉接触变化），大幅扩展表达能力而不增加总投影计算量级。
  3. **为何除以 $\sqrt{d_k}$**：假设 $q_i, k_i$ 独立同分布、均值 0 方差 1，则点积 $q^T k = \sum_{i=1}^{d_k} q_i k_i$ 均值为 0、方差为 $d_k$（标准差 $\sqrt{d_k}$）。$d_k$ 越大，点积幅值越大，送入 Softmax 后概率分布迅速趋近 one-hot（进入饱和区），Softmax 雅可比矩阵趋近 0 引发梯度消失；除以 $\sqrt{d_k}$ 可将点积方差拉回 1。
- **常见错误**：
  - 搞反 Cross-Attention 的 Q 和 K/V 来源（例如让 VLM 做 Q、Action 做 K/V 却以为是在更新 Action）。
  - 仅说“防止数值太大溢出”，未从方差 $= d_k$ 推导出 Softmax 饱和梯度消失。
- **可选追问**：
  1. 在计算量上，单头维度 $D$ 与 $H$ 头每头 $D/H$ 相比，QKV 投影和注意力点积的 FLOPs 相同吗？真正增加开销的是什么？
  2. GQA（Grouped-Query Attention）在多个 Q Head 之间共享 K/V Head，为什么能显著加速推理且对 VLA 有何价值？

---

## DL-003：Token、Embedding 维度与每层独立的 KV Cache

- **题目编号**：`DL-003`
- **覆盖原题**：Token 和 Embedding 有什么区别？｜一个 Token 到底是多少维？｜Token 和 KV Cache 有什么区别？｜为什么 Transformer 每一层都有独立的 KV？
- **难度**：基础
- **知识标签**：`Token`, `Embedding`, `KV Cache`, `Inference Optimization`
- **考察重点**：
  - 清晰区分 Token（离散符号/切片单元）、Embedding（其对应的 $D$ 维连续向量）以及 KV Cache（每层投影后的 $K^{(\ell)}, V^{(\ell)}$ 缓存）。
  - 说明为什么每一层都需要独立缓存 KV，以及单 Token 维度的工程决定因素。
- **参考答案**：
  1. **Token vs Embedding**：Token 是序列的基本逻辑单元（文本子词 ID、图像 Patch、单步动作或触觉查询）；Embedding 是把该 Token 映射到模型隐藏空间后的连续向量表示 $x \in \mathbb{R}^{D}$。口语中常把隐藏层里的 $D$ 维向量也简称“一个 Token”。
  2. **一个 Token 多少维**：由模型隐藏维 `hidden_size`（$D$）决定，不同模型/模态各异——例如 ViT-Base 为 768，PaliGemma-2B 为 2048，SmolVLM/RLT Encoder 中常见 576 / 960；跨模态拼接前必须通过线性/MLP Projector 将视觉、触觉、状态统一投影到主干的 $D$ 维。
  3. **Token vs KV Cache**：Token 隐藏状态 $X^{(\ell-1)}$ 是层间传递的残差流表示；KV Cache 保存的是**过去已计算过的前缀 Token 在每一层经 $W_K^{(\ell)}, W_V^{(\ell)}$ 投影并施加位置编码后的张量** $K^{(\ell)}, V^{(\ell)} \in \mathbb{R}^{B \times H_{kv} \times L_{\text{past}} \times d_k}$。
  4. **为何每层有独立 KV**：因为每一层的输入隐藏状态 $X^{(\ell-1)}$ 已被上一层更新，且每层拥有各自独立的投影矩阵 $W_K^{(\ell)}, W_V^{(\ell)}$，不同层提取的是不同抽象层级的键值信息，因此不能跨层共享。
- **常见错误**：
  - 认为 KV Cache 缓存的是输入层原始 Embedding 或只缓存最后一层输出。
  - 忽略跨层 KV Cache 显存总量与层数 $N_{\text{layer}}$ 成正比（$2 \cdot N_{\text{layer}} \cdot B \cdot H_{kv} \cdot L \cdot d_k \cdot \text{bytes}$）。
- **可选追问**：
  1. 请口算一个 24 层、$H_{kv}=8$、$d_k=128$、bf16 精度、序列长度 $L=1024$ 的 VLM，单样本（$B=1$）的 Prefix KV Cache 占多少 MB 显存？
  2. 为什么在 Flow Matching 10 步去噪生成 Action Chunk 时，VLM Prefix 的 KV Cache 可以跨 10 步复用而无需重算？

---

## DL-004：Prefix/Suffix KV、Masked Joint Attention 与跨模态信息流控制

- **题目编号**：`DL-004`
- **覆盖原题**：Prefix KV 和 Suffix KV 分别是什么？｜Masked Joint Attention 如何实现？｜Attention Mask 如何控制不同模态的信息交互？
- **难度**：进阶
- **知识标签**：`Prefix-Suffix KV`, `Masked Joint Attention`, `Block-wise Mask`, `VLA`
- **考察重点**：
  - 准确界定 Prefix（图像 + 语言 + 触觉等慢变条件）与 Suffix（本体状态 + 带噪动作块 + 时间步等快变决策变量）的 KV 分离。
  - 讲清如何通过块状 Attention Mask 构造单向/双向混合交互，避免 Suffix 污染 Prefix 从而支持 Prefix KV 复用。
- **参考答案**：
  1. **Prefix KV vs Suffix KV**：在 $\pi_0$ / SmolVLA 等双专家架构中，**Prefix** 存放当前帧的多视角图像、语言指令（及视触觉）Token，其经 VLM 主干每层投影得到的就是 **Prefix KV**；**Suffix** 存放本体状态与带噪动作块 Token，经 Action Expert 独立投影矩阵得到的就是 **Suffix KV**。
  2. **Masked Joint Attention 实现**：在每一层中，将 Prefix 与 Suffix 各自用本分支的 $W_Q, W_K, W_V$ 投影后在序列维拼接为 $K_{\text{all}} = [K_{\text{pre}}, K_{\text{suf}}]$、$V_{\text{all}} = [V_{\text{pre}}, V_{\text{suf}}]$，在统一 Attention 中施加块状掩码 $M \in \{0, -\infty\}^{(L_p + L_s)\times(L_p + L_s)}$：
     - **Prefix 内部**：双向（图像/触觉之间全可见）或文本因果，**严格屏蔽 Suffix**（Prefix 不能 attend 到 Suffix）；
     - **Suffix 对 Prefix**：完全可见（动作专家读取全部多模态语义与空间信息）；
     - **Suffix 内部**：动作块内部通常**双向可见**（协调 50 步动作时空一致性），状态与动作之间可按因果块隔离。
  3. **工程意义**：正因为 Mask 保证了 Prefix 不受 Suffix 影响，Prefix 在整轮多步去噪（如 10 步 ODE）中只需前向算一次并冻结缓存 **Prefix KV**，每步去噪仅需重算极短的 **Suffix Q/K/V**。
- **常见错误**：
  - 允许 Prefix attend 到 Suffix（噪声动作），导致每步去噪都必须重新计算整个 VLM 主干，彻底破坏 KV Cache 复用并把动作噪声污染进 VLM 表征。
- **可选追问**：
  1. 如果把本体状态（Proprioception）放在 Prefix 和放在 Suffix，各有什么利弊？
  2. 训练阶段需要前向一次同时算 Prefix 和 Suffix，而推理阶段分 Prefill（只算 Prefix）+ 多步 Denoise（只算 Suffix 读缓存 Prefix KV），怎么在代码上保证两者数学完全等价？

---

## DL-005：Pre-LN vs Post-LN 与多模态融合中的模态主导（Modality Dominance）

- **题目编号**：`DL-005`
- **覆盖原题**：Pre-LN vs Post-LN 梯度流稳定性｜多模态高维视觉与低维物理状态融合的模态主导问题
- **难度**：进阶
- **知识标签**：`Pre-LN`, `Modality Dominance`, `LayerNorm`, `Feature Alignment`
- **考察重点**：
  - 区分 Pre-LN 恒等残差路径与 Post-LN 梯度缩放差异。
  - 解决高维 VLM 表征（如 960 维 `z_rl`）淹没低维物理状态（6 维位姿 / 18 维腕力）的工程手段。
- **参考答案**：
  - **Pre-LN vs Post-LN**：Pre-LN 保留无衰减残差主干梯度，训练稳、对 Warmup 不敏感（末端需加 Final LN）；Post-LN 每层残差都过 LN，初始化深层梯度大易震荡但充分调优后深层贡献更均衡。
  - **模态主导缓解**：高维视觉占压倒性参数与 L2 能量，且自由空间视觉即可拟合大部分动作，导致网络忽略低维力/触觉。应对手段：（1）低维物理量经独立编码器（如 `LayerNorm -> Linear -> SiLU` 升至 64 维）对齐尺度与容量；（2）视觉 Modality Dropout / 数据增强；（3）接触感知分层采样放大高力样本梯度占比。
- **常见错误**：
  - 认为做了输入均值方差归一化就能消除模态主导，忽略维度悬殊和样本不均衡。
- **可选追问**：
  1. 为什么在 `MoCo-VLA` 的 `ContactEncoder` 第一层放了 `LayerNorm(18)`？LayerNorm 会不会抹平绝对力的量级信息？
  2. 为什么许多现代多模态 Transformer 还引入了 QK-Norm？

---

## DL-006：ViT vs DiT 与 MAE 自监督预训练原理

- **题目编号**：`DL-006`
- **覆盖原题**：ViT 和 DiT 有什么区别？｜MAE 的训练原理是什么？
- **难度**：基础
- **知识标签**：`ViT`, `DiT`, `AdaLN-Zero`, `MAE`, `Self-Supervised Learning`
- **考察重点**：
  - 对比 ViT（判别式/视觉特征提取）与 DiT（扩散/流匹配生成式去噪骨干，核心在 **AdaLN-Zero** 条件注入）。
  - 理解 MAE（Masked Autoencoder）高掩码率（75%）、非对称编解码架构与像素重建目标为何高效。
- **参考答案**：
  1. **ViT vs DiT**：
     - **ViT** 将图像切 Patch 线性投影为 Token，经标准 Transformer Encoder 提取视觉表征（用于分类或作为 VLM 视觉编码器）。
     - **DiT（Diffusion Transformer）** 用 Transformer 替代 UNet 做扩散/流匹配去噪骨干：输入带噪潜变量/动作块，关键改动在于通过 **AdaLN-Zero（自适应层归一化零初始化）**，将时间步 $t$ 和条件向量 $c$ 映射为每层 LN 的缩放 $\gamma$、偏移 $\beta$ 以及残差门控 $\alpha$，并将 $\alpha$ 零初始化使初始块近似恒等映射，极大提升深层扩散训练稳定性。
  2. **MAE 训练原理**：对图像随机高比例遮蔽（通常 75%，消除图像空间冗余）；**Encoder 仅处理可见的 25% Patch**（大幅降低显存与算力）；随后拼入可学习的 Mask Tokens + 位置编码，送入轻量级 Decoder 重建被遮蔽区域的原始像素，**MSE 损失仅在被遮蔽 Patch 上计算**；预训练结束后丢弃 Decoder，仅保留 Encoder 下游迁移。
- **常见错误**：
  - 把 DiT 简单说成“把扩散模型换成了 ViT”，漏掉最核心的条件调制机制 AdaLN-Zero。
  - 误以为 MAE 的 Encoder 会同时输入 Mask Token（那是 BERT/BEiT，不是 MAE 的非对称高效设计）。
- **可选追问**：
  1. 为什么 MAE 图像掩码率高达 75%，而自然语言 BERT 掩码率只有 15%？
  2. 在具身视觉/触觉表征预训练中，MAE 的像素重建预训练和对比学习（如 SigLIP / CLIP）各自更擅长保留什么信息（细粒度空间几何 vs 高层语义）？

---

## DL-007：AE、VAE、VQ-VAE 与 KL 散度原理

- **题目编号**：`DL-007`
- **覆盖原题**：VAE 和普通 AutoEncoder 有什么区别？｜VQ-VAE 相对于 VAE 的优势是什么？｜KL 散度是什么？为什么 VAE 需要 KL 散度？
- **难度**：基础
- **知识标签**：`AutoEncoder`, `VAE`, `VQ-VAE`, `KL Divergence`, `ELBO`, `Reparameterization`
- **考察重点**：
  - 讲清 AE（点映射、潜空间不连续）与 VAE（分布映射 + 重参数化 + ELBO 目标）的本质差异。
  - 推导 KL 散度在 VAE 中的正则作用（防止方差塌缩与潜空间空洞），并讲清 VQ-VAE 的离散码本、Straight-Through Estimator 与防后验坍缩优势。
- **参考答案**：
  1. **VAE vs 普通 AE**：普通 AE 将输入映射为确定性潜向量 $z$，只最小化重建误差，导致潜空间不连续、存在大量“空洞”，无法直接从先验采样生成新样本；VAE 编码器输出后验高斯分布参数 $(\mu(x), \log\sigma^2(x))$，经**重参数化技巧** $z = \mu + \sigma \odot \epsilon\;(\epsilon \sim \mathcal{N}(0, I))$ 使采样可微，并最大化变分下界（ELBO）：
     $$\mathcal{L}_{\text{VAE}} = \mathbb{E}_{q_\phi(z|x)}[-\log p_\theta(x|z)] + \beta \, D_{\text{KL}}\big(q_\phi(z|x)\,\|\,p(z)\big)$$
  2. **KL 散度及其作用**：$D_{\text{KL}}(q \| p) = \int q(z)\log\frac{q(z)}{p(z)}dz \ge 0$ 度量两个分布的非对称差异。在 VAE 中强迫每个样本的后验 $q_\phi(z|x)$ 靠近标准正态先验 $\mathcal{N}(0, I)$：（1）避免编码器把方差 $\sigma \to 0$ 退化成普通 AE；（2）让不同样本的后验分布平滑重叠、填满潜空间，从而保证推理时直接采样 $z \sim \mathcal{N}(0, I)$（如 ACT 推理置 $z=0$）能解码出合理样本。
  3. **VQ-VAE 相对 VAE 的优势**：将连续潜空间替换为离散嵌入码本（Codebook）$e_k \in \mathbb{R}^D$，通过最近邻量化 $z_q = e_{\arg\min_k \|z_e - e_k\|_2}$ 配合直通估计器（STE）反传梯度 + Codebook/Commitment Loss。优势：（1）天然规避强解码器下的**后验坍缩（Posterior Collapse）**；（2）无高斯假设导致的重建模糊；（3）离散索引序列可直接喂给自回归 Transformer（如动作离散化 BeT/VQ-BeT、世界模型视频 token）。
- **常见错误**：
  - 把 KL 散度当成对称距离（$D_{\text{KL}}(P\|Q) \neq D_{\text{KL}}(Q\|P)$）。
  - 忘讲重参数化技巧（VAE）或直通估计器 STE（VQ-VAE 解决 `argmin` 不可导）。
- **可选追问**：
  1. VQ-VAE 训练中经常出现 **Codebook Collapse（码本利用率极低）**，工程上怎么缓解（如 EMA 更新、死码重置、FSQ 有限标量量化）？
  2. 在 ACT 中，为什么推理时直接把 CVAE 的 $z$ 设为全零向量，而不是随机从 $\mathcal{N}(0, I)$ 采样？

---

## DL-008：$\mu$-law 编码、Mean Pooling 信息损失、MoE 与 LoRA

- **题目编号**：`DL-008`
- **覆盖原题**：μ-law 编码有什么作用？｜Mean Pooling 会丢失哪些信息？｜MoE 和普通 MLP 有什么区别？｜LoRA 为什么能实现参数高效微调？
- **难度**：进阶
- **知识标签**：`Mu-Law`, `Mean Pooling`, `MoE`, `LoRA`, `PEFT`
- **考察重点**：
  - 理解 $\mu$-law 非线性压扩对小幅精细信号分辨率的提升。
  - 识别 Mean Pooling 的空间/时序位置信息坍塌，掌握 MoE 稀疏路由容量扩展与 LoRA 低秩增量微调的数学原理。
- **参考答案**：
  1. **$\mu$-law 编码**：非线性压扩变换 $F(x) = \text{sign}(x)\frac{\ln(1+\mu|x|)}{\ln(1+\mu)}$（$x \in [-1, 1]$）。它对**接近 0 的小幅值区间分配更高分辨率**、对大辐值区间压缩，非常适用于离散化动作增量或力/音频信号——因为机器人精密操作中大量关键微调动作集中在零附近，均匀分箱会导致小动作量化误差过大。
  2. **Mean Pooling 丢失的信息**：对序列 $H \in \mathbb{R}^{L \times D}$ 取均值 $\bar{h} = \frac{1}{L}\sum_i h_i$ 是置换不变操作，会**彻底丢失空间位置结构**（物体在左上还是右下、触觉接触点位于指尖哪一侧）、**时序先后关系**，且在长序列下会**稀释局部稀疏关键信号**（例如接触区域只占 5% Patch 时被 95% 背景平均淹没）。
  3. **MoE vs 普通 MLP**：普通稠密 MLP 对每个 Token 激活全部权重；MoE（Mixture of Experts）包含 $E$ 个专家 FFN 和一个路由器 Router $g(x) = \text{TopK}(\text{Softmax}(W_g x))$，每个 Token 仅激活 Top-$K$（如 $K=2$）专家并加权求和。从而将**模型总参数容量与单 Token 计算量（FLOPs）解耦**（同时在多模态 VLA 中也可做按模态分流的软/硬专家，如 VLM Expert vs Action Expert），代价是显存占用大与需要负载均衡辅助损失防路由塌缩。
  4. **LoRA 原理**：基于“大模型下游任务适应的权重更新矩阵 $\Delta W$ 具有低内在秩（Low Intrinsic Rank）”假设，冻结原权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，仅训练低秩分解支路 $W = W_0 + \frac{\alpha}{r} B A$（$A \in \mathbb{R}^{r \times d_{\text{in}}}$ 高斯初始化，$B \in \mathbb{R}^{d_{\text{out}} \times r}$ **零初始化**，$r \ll \min(d_{\text{in}}, d_{\text{out}})$）。优势：（1）可训练参数与优化器状态显存暴降；（2）初始 $\Delta W = 0$ 保护预训练先验；（3）推理时可直接合并 $W_0 + \frac{\alpha}{r}BA$ 实现**零额外推理延迟**。
- **常见错误**：
  - 把 LoRA 的初始化搞反（如果把 $A$ 和 $B$ 都零初始化，梯度全为 0 无法更新！必须一个高斯/Kaiming、一个零初始化）。
  - 认为 MoE 能省显存（实际上 MoE 省的是 FLOPs，所有专家权重仍需驻留显存）。
- **可选追问**：
  1. 在视触觉融合中，如果要对空间特征做门控，为什么先做 Mean Pooling 再算标量门控权重可能会漏掉局部边缘接触？应该怎么改（如空间/Token 级门控或 Attention Pooling）？
  2. 相比在普通线性层加 LoRA，在 VLA 后训练中对 VLM 使用 LoRA 而对 Action Expert 全参微调，背后的考量是什么？

---

## DL-009：GQA vs MHA vs MQA 与 RoPE vs 绝对位置编码

- **题目编号**：`DL-009`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（2.2 #1 / 3.1 #6 / 3.1 #9）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`GQA`, `MQA`, `MHA`, `RoPE`, `KV Cache`, `Positional Encoding`
- **考察重点**：
  - 对比 MHA、MQA、GQA 的 K/V 头共享结构及对 KV Cache 显存和解码带宽的压缩比例。
  - 解释为什么现代 VLM/LLM（Llama / Qwen / Gemma / $\pi_0$）普遍采用 **RoPE（旋转位置编码）** 替代传统绝对位置编码。
- **参考答案**：
  1. **MHA vs MQA vs GQA**：
     - **MHA**（Multi-Head）：$H$ 个 Q Head 配 $H$ 组独立 K/V Head，表达力最强但 KV Cache 显存与 Decode 带宽开销最大；
     - **MQA**（Multi-Query）：所有 $H$ 个 Q Head 共享 **1 组** K/V Head，KV Cache 压小 $H$ 倍，但可能掉精度、训练不稳定；
     - **GQA**（Grouped-Query）：折中方案，将 $H$ 个 Q Head 分为 $G$ 组，每组共享 1 组 K/V Head（如 $H=32, G=8$ 则每 4 个 Q 共享 1 组 K/V），显存和带宽降 $4\times$ 且几乎不掉点。
  2. **RoPE vs 绝对位置编码**：绝对位置编码直接加在词嵌入上，只编码绝对下标，外推到更长序列极差且经多层网络后相对距离信息衰减；**RoPE 在每一层直接对 Q 和 K 的两两特征维施加旋转矩阵 $R(m\theta)$**，使得点积 $\langle R(m\theta)q, R(n\theta)k \rangle = q^T R((n-m)\theta) k$ **天然只依赖于相对位置 $(n-m)$**，无额外参数、外推性更好，且不修改 V（仅旋转匹配打分，不污染内容向量）。
- **常见错误**：
  - 误以为 GQA 减少了 Q 的投影计算量（Q 仍保留全部 $H$ 头，减少的是 K/V 投影与 KV Cache 显存/读写）。
  - 误以为 RoPE 也旋转了 V（只旋转 Q 和 K！）。
- **可选追问**：
  1. 在 GQA 中实现 KV Cache 时，`repeat_interleave` 广播 K/V 是在存储时就展开还是在计算注意力前一刻才展开？为什么？
  2. 多模态 VLM 扩展到 2D 图像或时空视频时，RoPE 如何升级为 2D/3D RoPE（M-RoPE）？

---

## DL-010：BatchNorm vs LayerNorm、`model.eval()`、Temperature 与 CLIP / BLIP 损失

- **题目编号**：`DL-010`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（3.2 #3/#4 / 3.3 #1/#2 / 3.4 #3/#4/#5）
- **更新时间**：`2026-12-21`
- **难度**：基础
- **知识标签**：`BatchNorm vs LayerNorm`, `model.eval()`, `Temperature`, `CLIP`, `BLIP`
- **考察重点**：
  - 准确指出 BatchNorm（沿 batch 维）与 LayerNorm（沿单样本特征维）的差异及为何 Transformer / 变长序列 / 小 batch 真机训练选 LayerNorm / RMSNorm。
  - 讲清 `model.eval()` 对 Dropout 与 BatchNorm 的影响（现代纯 LN+无 Dropout 大模型推理仍建议设 `eval()` 养成规范）、Temperature 调节 Softmax 分布尖锐度，以及 CLIP/BLIP 预训练损失。
- **参考答案**：
  1. **BatchNorm vs LayerNorm**：BN 对每个通道跨整个 Batch（及空间）求均值方差，推理期依赖滑动统计量 `running_mean/var`，**小 batch（如 batch=1/2）或变长 padding 序列会严重失稳**；LN 对**单个样本内部**跨特征维求均值方差，与 Batch 大小完全无关、训练推理行为完全一致，是 Transformer 标配（LLM 常用更快的 RMSNorm：省去减均值与偏置）。
  2. **`model.eval()` 作用**：① **关闭 Dropout**（不随机丢弃且不再做 $1/(1-p)$ 缩放）；② **切换 BN 使用 `running_mean/var`** 而非当前 batch 统计量。即便现代 LLM/VLA 推理时经常 `dropout=0` 且用 LN/RMSNorm，调用 `eval()` 仍是必须工程习惯（避免子模块含默认 Dropout/BN 时悄然掉点）。
  3. **Temperature $\tau$**：在 Softmax 前除以下采样温度 $z_i / \tau$：$\tau \to 0$ 分布极端尖锐趋近贪心 `argmax`（确定性强但易重复）；$\tau > 1$ 分布更平坦（多样性高但易胡说）；在 CLIP 对比学习里可学习温度参数同样用于调节正负样本对相似度梯度尖锐度。
  4. **CLIP 与 BLIP 三大 Loss**：
     - **CLIP**：对称图文对比损失 **ITC**（InfoNCE，拉近同对图文、推远 batch 内异对图文）；
     - **BLIP** 三损失：**ITC**（对比对齐）、**ITM**（图文匹配二分类 + 难负例挖掘 Hard Negative Mining）、**LM**（基于图像自回归生成描述 Captioning）。
- **常见错误**：
  - 认为 `model.eval()` 会自动关闭梯度计算（不会！关梯度必须用 `torch.no_grad()` 或 `torch.inference_mode()`！）。
- **可选追问**：
  1. 对比 `torch.no_grad()` 和 `torch.inference_mode()` 的区别，以及为什么 `batch_size=1` 在线真机 RL 时往往用 LayerNorm 而不用 BatchNorm？

---

## DL-011：多卡分布式训练（DP / DDP / FSDP / TP / PP）与长序列 KV Cache 显存优化

- **题目编号**：`DL-011`
- **来源**：CSDN面经同步《具身智能VLA面经总结（小鸡毛版）》（`blog.csdn.net/2303_77547168/article/details/161990436`）（3.1 #7 / 3.5 #2）
- **更新时间**：`2026-12-21`
- **难度**：进阶
- **知识标签**：`Distributed Training`, `DDP`, `FSDP`, `ZeRO`, `TP/PP`, `KV Cache`
- **考察重点**：
  - 清晰区分 DP、DDP、FSDP（ZeRO-3）、TP（张量并行）、PP（流水线并行）各自切分的对象与通信开销。
  - 列举长序列机器人任务中防 KV Cache 爆显存的实用手段。
- **参考答案**：
  1. **分布式并行全景**：
     - **DP**（单进程多线程，已淘汰）：主卡显存与 GIL 瓶颈严重；
     - **DDP**（多进程数据并行）：每卡放完整模型+优化器，仅切数据 batch，反向传播用 **All-Reduce** 同步梯度（单卡能放下模型时首选）；
     - **FSDP / ZeRO**：ZeRO-1 切优化器状态、ZeRO-2 再切梯度、**ZeRO-3 / FSDP 连模型参数也切到各卡**，前/反向按需 All-Gather 用完即释放，显著降低单卡显存门槛；
     - **TP（张量并行，如 Megatron）**：把单层大矩阵按行/列切到多卡（通信极密，只适合机内 NVLink 高速互联）；
     - **PP（流水线并行）**：按模型层切分到不同卡（通信量小，适合跨机，需 Micro-batch 缓解流水线气泡）。
  2. **长序列防 KV Cache OOM**：GQA/MQA、视觉/触觉 Token 压缩（Resampler / Pixel Shuffle）、**滑动窗口注意力（Sliding Window）**、**PagedAttention（vLLM 分页防碎片）**、KV Cache **INT8/FP8 量化**、以及 VLA 场景下的**低频关键帧抽样/Prefix KV 复用**。
- **常见错误**：
  - 混淆数据并行（切 Batch）与张量并行（切单层权重矩阵），或以为 DDP 能把放不进单卡的大模型“平摊”到多卡上（不能！每卡仍存完整模型，需要 FSDP/ZeRO-3 或 TP/PP！）。
- **可选追问**：
  1. 如果用 `bf16` 训练一个 7B 模型并开 AdamW，大致需要多少 GB 显存存权重、梯度和优化器状态？（经验估算：16 bytes/param × 7B ≈ 112 GB，不含激活值！）

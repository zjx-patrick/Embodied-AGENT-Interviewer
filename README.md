# Embodied-AGENT-Interviewer（具身智能算法面试官）

面向具身智能算法、VLA、强化学习与机器人真机系统岗位的定制化 Agent Skill 与长期学习工作空间。

## 目录结构

```text
.
├── .agents/
│   └── skills.json                  # Antigravity 工作区 Skill 自动发现配置
├── embodied-ai-interviewer/         # 通用可复用 Agent Skill 本体（不含动态学习记录）
│   ├── SKILL.md                     # Skill 入口与精简调度流程
│   ├── references/                  # 按需加载的规则、候选人画像与九大领域题库
│   │   ├── candidate-profile.md     # 候选人背景与真实仓库项目锚点
│   │   ├── interview-rules.md       # 8 种面试模式、动态追问与抽题比例
│   │   ├── scoring-rubric.md        # 10 分制评分标准、反馈格式与间隔复习机制
│   │   ├── deep-learning.md         # 深度学习与多模态基础题库
│   │   ├── imitation-learning.md    # 模仿学习（BC / ACT / DP / Flow Matching）题库
│   │   ├── vla.md                   # VLA 架构、Token 化与动作解码题库
│   │   ├── reinforcement-learning.md# 强化学习、离线/在线 RL 与残差 RL 题库
│   │   ├── tactile.md               # 视触觉传感、AnyTouch2 与多模态融合题库
│   │   ├── robot-control.md         # 运动学/动力学、导纳/阻抗力控与接触稳定性题库
│   │   ├── deployment.md            # 真机底座、同步对齐、异步推理与安全工程题库
│   │   ├── project-interview.md     # 基于真实仓库（MoCo-VLA / NeroL20-agentic）的简历深挖题库
│   │   ├── stress-interview.md      # 针对简历四大项目的 58 题压力面试专项题库（含代码/实验核查点）
│   │   └── coding.md                # 手撕代码题库（PyTorch 模块 / RL / 机器人几何计算）
│   └── templates/                   # 独立学习记录初始化模板
│       ├── learning-progress.json
│       ├── mistake-book.md
│       └── interview-report.md
└── learning-records/                # 独立的用户可写学习记录目录（与 Skill 本体解耦）
    ├── learning-progress.json       # 题目掌握度、复习次数与下次复习日期
    ├── mistake-book.md              # 错题与薄弱点复盘本
    └── reports/                     # 每轮面试总结报告
```

## 快速开始

- **默认学习模式**：直接说「开始具身智能模拟面试」或「进入学习模式」。
- **切换模式**：自然语言指定「真实面试模式」「压力面试模式」「简历深挖模式」「八股复习模式」「手撕代码模式」「错题复习模式」「论文面试模式」。
- **跨工作区调用**：本仓库已通过全局配置链接至 `~/.gemini/config/skills/embodied-ai-interviewer`，在任意 Antigravity 会话中均可自动识别和激活。

# OpenDou：单张 RTX 4090 超越 NeurIPS 2022 *PerfectDou* 的开源斗地主 AI 框架

## 1. 项目简介

**OpenDou** 是一个基于 C++17 与 PyTorch 构建的全量开源斗地主深度强化学习与实时非完全信息搜索框架。相比此前学术界最强的 *PerfectDou* 与 *DouZero*，OpenDou 以单卡算力实现了更高的样本效率与正面胜率优势，核心对比如下：

- **训练算力与耗时**：仅需单张消费级 RTX 4090 训练约 16 GPU-hours，对比 *PerfectDou* 依赖的 880 核 CPU 加 8 张 GPU 分布式集群，以及 *DouZero* 的 4 张 GPU 加 48 核服务器多日训练。
- **样本收敛效率**：仅消耗约 2.4 亿训练 frames 即完成超越，样本需求量不到 *PerfectDou* 25 亿 frames 的十分之一、不到 *DouZero* 100 亿 frames 的四十分之一。
- **官方复式对决胜率**：在对手官方未修改的镜像复式评测中，对阵 *PerfectDou* 综合胜率达 **54.0%–54.2%** 且 `Net ADP` 转正，对阵 *DouZero ADP* 综合胜率达 **55.8%**，对阵人类监督基线 *DouZero SL* 达 **69.2%**。
- **单步推理与思考延迟**：纯神经网络直出单步均耗不足 3 ms，开启 `3-Ply Expectimax + Zobrist-TT` 实时残局精确搜索后单步均耗约 70 至 180 ms。
- **全栈代码与权重开源**：完整开源 C++17 向量化博弈引擎、全量 27472 种精确牌型 `Role-Specialized MoE` 网络、`Detached PTIE` 训练器、多核残局求解器与预训练权重，彻底填补 *PerfectDou* 训练代码闭源与抽象动作黑盒的空白。

完整论文逆向拆解与消融实验报告请参阅 [SOTA_V4_VS_PERFECTDOU.md](SOTA_V4_VS_PERFECTDOU.md)。

---

## 2. 官方基准对决结果

所有测试均在对手官方未修改的 `GameEnv` 中采用镜像复式发牌制进行，同一副牌由双方轮流担任地主与农民各打一局，五成胜率与零分差代表绝对平局。

| 对手官方基线 | 评测环境 | OpenDou 推理模式 | 综合胜率 WP | 净得分差 Net ADP |
| :--- | :--- | :--- | :---: | :---: |
| **PerfectDou** | `perfectdou.env.game` | `0-ply` 纯神经网络直出 | **53.0%** | -0.01 |
| **PerfectDou** | `perfectdou.env.game` | `0-ply` Model Soup 权重平均 | **54.2%** | **+0.04** |
| **PerfectDou** | `perfectdou.env.game` | **Fast Search 实时搜索** | **54.0%** | **+0.04** |
| **DouZero ADP** | `douzero.env.game` | `0-ply` 纯神经网络直出 | **55.8%** | **0.00** |
| **DouZero SL** | `douzero.env.game` | `0-ply` 纯神经网络直出 | **69.2%** | **+0.87** |

下图展示了单张 RTX 4090 自博弈训练过程中，每隔三百轮迭代在官方未修改评测集上对阵 *PerfectDou* 与 *DouZero* 的真实胜率与净得分差爬升轨迹：

![OpenDou Training Win-Rate and Net ADP Curve](assets/win_rate_curve.png)

---

## 3. 系统架构与核心技术

OpenDou 由非完全信息特征主干、分角色专家动作打分器、训练期全知价值网络与推理期混合搜索器四部分组成：

```mermaid
flowchart LR
    subgraph Obs["Imperfect-Info Input"]
        C15["15-Rank Card Tensor"]
        H24["Causal Move History"]
    end
    subgraph Trunk["Rank-Grounded Backbone"]
        Conv["Multi-Scale Rank Conv1d + Rank Transformer"]
        HT["Causal History Transformer"]
        Bel["Explicit Hidden-Card Belief Head"]
        C15 --> Conv --> Bel
        H24 --> HT --> Bel
        Bel -->|"Per-Rank Belief Feedback"| Tok["Spatial State Tokens"]
    end
    subgraph MoE["Role-Specialized MoE Experts"]
        Act["Exact Legal Action Conv1d over Move and Remainder"]
        XA["Rank-Grounded Cross-Attention"]
        SC["Legal-Action SetContext"]
        Out["Action Logits + Dual Q_wp / Q_adp"]
        Tok --> XA
        Act --> XA --> SC --> Out
    end
    subgraph PTIE["Detached PTIE Critic"]
        Orc["Detached 3-Hand Bidirectional Transformer"]
        Tok --> Orc
    end
    subgraph Search["Real-Time Thinking Engine"]
        WS["Efraimidis-Spirakis Belief World Sampler"]
        P3["Full-Round 3-Ply Blueprint Expectimax"]
        TT["Multi-Core Zobrist-TT Alpha-Beta Solver"]
        Bel --> WS --> P3
        WS --> TT
        Out --> P3
        Orc --> P3
    end
```

相比 *PerfectDou* 与 *DouZero*，OpenDou 在模型与工程上做出了以下关键改进：

- **零动作空间抽象与 `SetContext` 横向对比**：直接对全部精确合法牌型及其出牌后剩余手牌做多尺度一维卷积与 `Cross-Attention` 评估，并通过 `SetContext` 聚合全体候选动作的均值与极值特征，彻底消除 *PerfectDou* 抽象动作裁剪后靠静态启发式公式盲选带牌的缺陷。
- **显式隐牌信念闭环 `Belief Feedback`**：新增辅助监督头显式预测两名对手在每个牌点上的持有张数分布，并将预测分布反向投影回各牌点 Token，使策略网络直接感知断张成炸风险与大牌分布位置。
- **主干梯度解耦的 `Detached PTIE Oracle Critic`**：全知 Critic 独立采用三方手牌双向 `Rank Transformer`，并在接入共享特征前截断梯度回传，配合分角色 `GAE` 独立归一化与地主农民双阵营梯度质量配平，无需闭源的最小手数中间奖励塑形即可稳定收敛。
- **无策略融合的中盘 `Full-Round 3-Ply Blueprint Expectimax`**：推理期根据隐牌信念分布做无放回加权采样，中盘向下推演完整一轮三方出牌，中间对手与队友节点严格使用非完全信息低温策略先验加权，仅在回到本方回合的叶节点调用 `Oracle Critic`，杜绝完美信息泄露。
- **多核 C++17 `Zobrist-TT` 迭代加深残局精确求解**：进入残局后无缝切换至带置换表与杀手启发排序的 `Iterative-Deepening Alpha-Beta` 引擎，在 Linux `OpenMP` 与 macOS `std::thread` 下均可多核并行精确求解对杀路径。
- **单进程 C++17 + `bfloat16` 向量化强化学习引擎**：环境推演、合法动作生成与张量编码全部在原生 C++17 内存中批量执行，单卡即可高吞吐完成采样与 `PPO` 更新，同时完整覆盖叫地主、抢地主与加倍规则。

---

## 4. 快速上手

运行环境仅需 Python 3.8+、C++17 编译器、`numpy` 与 `torch`，首次导入时会自动编译本地 C++ 动态库：

```bash
pip install -r requirements.txt
python3 tests.py
```

在 Python 代码中加载预训练权重并调用实时思考引擎：

```python
from thinking_model import SotaV4ThinkingModel

# mode 可选 "0ply" | "fast" | "deep"
bot = SotaV4ThinkingModel(
    ckpt_path="weights/sota_v4_ptie.pt",
    mode="deep",
    device="cpu",
)

# 直接传入牌面字符串获取最优出牌建议
move_str, move_obj, meta = bot.recommend_from_cards(
    hand="778899JQKA2BR",
    role="landlord",
    last_move="445566",
    last_move_role="landlord_down",
    cards_left_by_role={"landlord": 13, "landlord_down": 6, "landlord_up": 8},
)
print(move_str, meta["win_prob"], meta["top_candidates"])
```

启动终端交互式人机对局与实时出牌提示界面：

```bash
python3 play_cli.py --ckpt weights/sota_v4_ptie.pt --mode deep
```

---

## 5. 基准复现与单卡训练

以下脚本可分别复现对阵官方 *PerfectDou*、官方 *DouZero* 以及单卡从零训练流程：

- **对阵官方 `PerfectDou`**：需准备克隆好的 `PerfectDou` 官方仓库及兼容其预编译编码库的 Python 3.7 环境。
```bash
# 纯神经网络直出对决
python bench_vs_perfectdou.py --perfectdou-dir /path/to/PerfectDou --ckpt weights/sota_v4_ptie.pt --deals 500 --workers 10

# 开启 3-Ply Expectimax + 多核 Zobrist-TT 残局搜索对决
python bench_vs_perfectdou.py --perfectdou-dir /path/to/PerfectDou --ckpt weights/sota_v4_ptie.pt --deals 200 --workers 4 --device cuda --omp-threads 3 --search --ab-cards 34 --ab-budget 80000 --m-end 36 --use-3ply --m-mid 16 --b2 3 --b3 2 --skip-prob 0.88
```

- **对阵官方快手 `DouZero`**：需准备克隆好的 `DouZero` 仓库及官方 `baselines` 权重目录。
```bash
python3 bench_vs_douzero.py --douzero-dir /path/to/DouZero --ckpt weights/sota_v4_ptie.pt --deals 500 --workers 10 --baselines sl douzero_WP douzero_ADP
```

- **单卡 RTX 4090 从零自博弈训练**：
```bash
OMP_NUM_THREADS=20 python3 train_sota_v4_gpu.py \
  --n-groups 256 --group-size 4 \
  --ppo-epochs 2 --batch-size 4096 \
  --lr 4.5e-5 --target-ent 0.25 --gae-lambda 0.96 \
  --grpo-weight 0.0 --vo-weight 0.80 --wp-weight 0.88 \
  --nobid-frac 0.85 --pfsp-frac 0.30 \
  --iters 10000 --eval-every 300 --save-every 500 \
  --save-dir checkpoints_v4_ptie
```

---

## 6. 目录结构与开源协议

核心模块按引擎、模型、搜索与评测四层组织：

| 文件 | 功能说明 |
| :--- | :--- |
| `sota_v4_model.py` | `Role-Specialized MoE`、`Belief Feedback`、`SetContext` 与解耦 `OracleCriticV4` 网络定义 |
| `ddz_fast.cpp` / `fast_env.py` | C++17 `OpenMP` 向量化斗地主环境与 `PTIE` 张量编码器 |
| `ddz_search.cpp` / `search_agent.py` | C++17 多核 `Zobrist-TT Alpha-Beta` 残局求解器、隐牌世界采样与多层 `Expectimax` 搜索 |
| `thinking_model.py` | 统一 Python 推理与实时思考接口 `SotaV4ThinkingModel` |
| `train_sota_v4_gpu.py` | 单卡 `bfloat16` `Detached-PTIE PPO` + `PFSP` 自博弈训练器 |
| `bench_vs_perfectdou.py` / `bench_vs_douzero.py` | 官方 `PerfectDou` 与 `DouZero` 镜像复式评测脚本 |
| `engine.py` / `play_cli.py` / `tests.py` | 纯 Python 规则参考引擎、终端对战界面与单元测试 |
| `weights/sota_v4_ptie.pt` | 预训练模型权重 |

本项目基于 [MIT License](LICENSE) 协议开源。

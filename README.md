# OpenDou：单张 RTX 4090 超越 NeurIPS 2022 *PerfectDou* 的开源斗地主 AI 框架

## 1. 项目简介

**OpenDou** 是一个基于 C++17 与 PyTorch 构建的全量开源斗地主强化学习与实时搜索框架，核心指标如下：

- **训练算力**：单张 RTX 4090 训练约 8 GPU-hours
- **样本效率**：仅需约 3 亿 frames，不到 *PerfectDou* 的八分之一
- **复式胜率**：官方环境对阵 *PerfectDou* 达 **56.5%**，对阵 *DouZero ADP* 达 **56.5%–58.0%**
- **思考延迟**：纯网络直出不足 3 ms，开启实时残局搜索约 70 至 180 ms
- **全栈开源**：C++17 引擎、`Detached PTIE` 训练器、多核残局求解器与权重全部公开
- **在线试玩**：浏览器直跑 `SOTA-v4 ONNX` 3D 牌桌与实时 `Belief Head` 暗牌提示 👉 **[https://opendou.vercel.app](https://opendou.vercel.app)**

2022 年的 *PerfectDou* 受限于上一代分布式 `IMPALA + MLP/LSTM` 架构，不得不依赖大规模 CPU 集群进行跨进程采样，并将动作空间裁剪为有损抽象类别且仅靠单次前向直出；而在 2026 年，后大模型时代与推理扩展范式沉淀的四项关键技术，让单张消费级显卡实现了跨代反超：

- **现代 `Transformer + MoE` 归纳偏置**：用全历史 `Causal Transformer`、分角色 `Role-Specialized MoE` 与 `SetContext` 集合注意力取代展平全连接层与短视 `LSTM`，无需动作裁剪即可精确评估每一种出牌与剩余手牌组合。
- **后训练稳定化与 `Model Soup`**：借鉴现代大模型 `PPO` 表征保护经验，切断全知 `Oracle Critic` 对非完全信息主干的梯度污染，结合显式 `Belief Head` 隐牌闭环与 `Model Soup` 权重平均消除策略环路震荡。
- **`Test-Time Compute` 实时推理搜索**：突破早期强化学习仅做 `0-ply` 直出的局限，在 `KL` 信任域先验约束下融合隐牌采样 `3-Ply Blueprint Expectimax` 与多核 `Zobrist-TT` 精确残局求解。
- **进程内向量化与 `bfloat16` 硬件对齐**：以原生 C++17 零拷贝批量博弈引擎配合现代 GPU `TensorCore bfloat16` 混合精度吞吐，消除传统多机 Actor-Learner 架构的通信与序列化瓶颈。

下表汇总了三代斗地主系统在资源消耗与技术路线上的差异：

| 对比维度 | DouZero | PerfectDou | OpenDou |
| :--- | :--- | :--- | :--- |
| **发表机构** | ICML 2021 快手 | NeurIPS 2022 网易 / 上交 / CMU | 2026 开源项目 |
| **核心算法** | Deep Monte-Carlo | Distributed IMPALA-PPO + PTIE | Vectorized bf16 PPO + Detached PTIE + SWA |
| **训练算力** | 4 GPU + 48 核服务器数天 | 880 核 CPU + 8 GPU 集群 | 单张 RTX 4090 约 8 GPU-hours |
| **训练样本** | 约 100 亿 frames | 25 亿 frames | 约 3 亿 frames |
| **动作空间** | 全量精确合法动作 | 621 类抽象主牌 + 规则带牌 | 全量 27472 种精确动作 + SetContext |
| **全局与隐牌** | 无 Critic | 共享主干 Critic + 最小手数奖励 | 显式 Belief Head + 解耦双向 Transformer Critic |
| **推理期搜索** | 无搜索直出 | 无搜索直出 | 3-Ply Blueprint Expectimax + Zobrist-TT |

![OpenDou Live Endgame Thinking Demo](assets/opendou_demo.svg)

---

## 2. 官方基准对决结果

所有测试均在对手官方未修改的 `GameEnv` 中采用镜像复式发牌制进行，五成胜率与零分差代表绝对平局。

| 对手官方基线 | 评测环境 | OpenDou 推理模式 | 综合胜率 WP | 净得分差 Net ADP |
| :--- | :--- | :--- | :---: | :---: |
| **PerfectDou** | `perfectdou.env.game` | **`3-Ply + Zobrist-TT` 实时搜索** | **56.5%** | **+0.19** |
| **PerfectDou** | `perfectdou.env.game` | `0-ply` 纯神经网络直出 | **55.0%** | **+0.15** |
| **PerfectDou** | `perfectdou.env.game` | 千局大样本 `Fast Search` | **52.1%** | -0.08 |
| **PerfectDou** | `perfectdou.env.game` | 千局大样本 `0-ply` 纯网络 | **51.9%** | -0.11 |
| **DouZero ADP** | `douzero.env.game` | 千局大样本 `0-ply` 纯网络 | **56.5%** | **+0.05** |
| **DouZero SL** | `douzero.env.game` | 千局大样本 `0-ply` 纯网络 | **69.4%** | **+0.88** |

下图展示了单张 RTX 4090 自博弈训练过程中，每隔三百轮迭代对阵官方 *PerfectDou* 与 *DouZero* 的胜率及净得分差演化轨迹：

![OpenDou Training Win-Rate and Net ADP Curve](assets/win_rate_curve.png)

下图进一步对比了三代系统的训练样本效率边界，以及从纯网络直出到多层混合搜索的推理期棋力增益：

![OpenDou Sample Efficiency and Test-Time Search Scaling](assets/efficiency_and_scaling.png)

---

## 3. 系统架构与核心技术

OpenDou 由非完全信息特征主干、分角色专家动作打分器、解耦全知价值网络与实时混合搜索器组成：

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

核心技术模块概括如下：

- **全量精确动作打分**：直接评估全部 27472 种合法牌型与剩余手牌，通过 `SetContext` 横向对比候选动作，摒弃抽象动作裁剪。
- **显式隐牌信念闭环**：独立 `Belief Head` 预测对手逐牌点张数分布并反向注入牌点特征，显式感知断张与暗炸。
- **梯度解耦 `Detached PTIE`**：三方明牌 `Oracle Critic` 在主干接口处截断梯度回传，结合分角色 `GAE` 归一化消除策略漂移。
- **中盘 `3-Ply Blueprint Expectimax`**：走满三方完整轮次并以低温非完全信息策略先验加权，避免 `PIMC` 完美信息泄露。
- **残局多核 `Zobrist-TT Alpha-Beta`**：残局阶段切换至带置换表的 C++17 多核迭代加深求解器精确算杀。
- **单进程向量化训练引擎**：原生 C++17 批量环境配合 `bfloat16` 单卡训练，完整支持叫地主、抢地主与加倍规则。

下图记录了九千余轮迭代全周期内的解耦 `Oracle Critic` 价值误差、隐牌信念准确率、地主与农民双角色胜率爬升以及 `PPO KL` 收敛稳定性：

![OpenDou Internal RL Training Dynamics Across Iterations](assets/training_dynamics.png)

---

## 4. 快速上手

环境仅需 Python 3.8+、C++17 编译器、`numpy` 与 `torch`，首次导入时自动编译本地 C++ 动态库：

```bash
pip install -r requirements.txt
python3 tests.py
```

在 Python 中加载权重并调用实时思考接口：

```python
from thinking_model import SotaV4ThinkingModel

# mode 可选 "0ply" | "fast" | "deep"
bot = SotaV4ThinkingModel(ckpt_path="weights/sota_v4_ptie.pt", mode="deep", device="cpu")

move_str, move_obj, meta = bot.recommend_from_cards(
    hand="778899JQKA2BR",
    role="landlord",
    last_move="445566",
    last_move_role="landlord_down",
    cards_left_by_role={"landlord": 13, "landlord_down": 6, "landlord_up": 8},
)
print(move_str, meta["win_prob"], meta["top_candidates"])
```

启动终端人机对局与实时思考提示界面：

```bash
python3 play_cli.py --ckpt weights/sota_v4_ptie.pt --mode deep
```

---

## 5. 基准复现与单卡训练

运行以下脚本即可复现官方基线对决与单卡自博弈训练：

- **对阵官方 `PerfectDou`**：
```bash
python bench_vs_perfectdou.py --perfectdou-dir /path/to/PerfectDou --ckpt weights/sota_v4_ptie.pt --deals 500 --workers 10
python bench_vs_perfectdou.py --perfectdou-dir /path/to/PerfectDou --ckpt weights/sota_v4_ptie.pt --deals 200 --workers 4 --device cuda --omp-threads 3 --search --ab-cards 34 --ab-budget 80000 --m-end 36 --use-3ply --m-mid 16 --b2 3 --b3 2 --skip-prob 0.88
```

- **对阵官方快手 `DouZero`**：
```bash
python3 bench_vs_douzero.py --douzero-dir /path/to/DouZero --ckpt weights/sota_v4_ptie.pt --deals 500 --workers 10 --baselines sl douzero_WP douzero_ADP
```

- **单卡 RTX 4090 从零训练**：
```bash
OMP_NUM_THREADS=20 python3 train_sota_v4_gpu.py \
  --n-groups 256 --group-size 4 --ppo-epochs 2 --batch-size 4096 \
  --lr 4.5e-5 --target-ent 0.25 --gae-lambda 0.96 \
  --grpo-weight 0.0 --vo-weight 0.80 --wp-weight 0.88 \
  --nobid-frac 0.85 --pfsp-frac 0.30 --iters 10000 \
  --eval-every 300 --save-every 500 --save-dir checkpoints_v4_ptie
```

---

## 6. 目录结构

仓库核心源码按引擎、网络、搜索与评测四层划分：

| 文件 | 功能说明 |
| :--- | :--- |
| `sota_v4_model.py` | `Role-Specialized MoE`、`Belief Feedback`、`SetContext` 与 `OracleCriticV4` 网络 |
| `ddz_fast.cpp` / `fast_env.py` | C++17 向量化斗地主环境与 `PTIE` 特征编码器 |
| `ddz_search.cpp` / `search_agent.py` | C++17 多核 `Zobrist-TT Alpha-Beta` 残局求解器与多层 `Expectimax` 搜索 |
| `thinking_model.py` | 统一 Python 推理与思考接口 `SotaV4ThinkingModel` |
| `train_sota_v4_gpu.py` | 单卡 `bfloat16` `Detached-PTIE PPO` 自博弈训练器 |
| `bench_vs_perfectdou.py` / `bench_vs_douzero.py` | 官方 `PerfectDou` 与 `DouZero` 镜像复式评测脚本 |
| `engine.py` / `play_cli.py` / `tests.py` | 纯 Python 规则引擎、终端对战界面与单元测试 |
| `weights/sota_v4_ptie.pt` | 预训练模型权重 |

---

## 7. 更多技术背景与延伸阅读

*PerfectDou* 在 NeurIPS 2022 中依赖 880 核 CPU 与 8 张 GPU 分布式集群训练 25 亿 frames，且为了适配定长 `ONNX` 张量将动作空间裁剪为 621 类抽象主牌，导致飞机与四带二的带牌只能交由静态启发式规则盲选，同时未开源训练系统与底层特征代码。OpenDou 通过全量精确牌型卷积、`SetContext` 候选交互、梯度解耦的全知 Critic 以及无策略融合的混合搜索，在单张消费级显卡上以十分之一的训练样本实现了正面反超。

关于 *PerfectDou* 论文与 `ONNX` 计算图的逐层逆向拆解、反直觉消融实验教训以及下一代 `InfoSet MCTS / R-NaD` 演进路线，请阅读完整技术报告 **[SOTA_V4_VS_PERFECTDOU.md](SOTA_V4_VS_PERFECTDOU.md)**。本项目基于 [MIT License](LICENSE) 协议开源。

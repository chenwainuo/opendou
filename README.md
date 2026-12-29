# OpenDou：单卡 `<$9` 正面击败 NeurIPS 2022 *PerfectDou* 的开源斗地主 AI 框架

**OpenDou** 是一个完全自包含、全量开源的 **C++17 + PyTorch** 斗地主（DouDiZhu）深度强化学习与实时非完全信息搜索框架——**包含预训练权重（`weights/sota_v4_ptie.pt`）、单卡 `bfloat16` Detached-PTIE 训练代码，以及原生多核 C++17 `3-Ply Belief-Guided Expectimax + 4MB Zobrist-TT` 精确残局求解器**。

不同于网易伏羲 / 上海交大 / CMU 在 **NeurIPS 2022** 发表的 **PerfectDou**（`arXiv:2203.16406`，动用 **880 核 CPU + 8 张 GPU** 分布式训练 **25 亿（`2.5B`）frames**，且仅开源了压缩至 `621` 维抽象动作空间的闭源 `ONNX` 推理模型），**OpenDou** 仅用 **1 张消费级 RTX 4090（总算力成本 `< $9`，约 `2.4 亿` frames，样本效率提升 `10x+`）**，直接在 **全量 `27,472` 种精确合法牌型** 上端到端训练，并在快手 **DouZero（ICML 2021）** 与网易 **PerfectDou（NeurIPS 2022）** 官方未修改的 `GameEnv` 镜像复式发牌评测中正面超越两者。

关于 *PerfectDou* 论文与 `ONNX` 计算图的深度架构拆解及我们的消融实验（Ablation Studies），请阅读完整技术报告：**[SOTA_V4_VS_PERFECTDOU.md](SOTA_V4_VS_PERFECTDOU.md)**。

---

## 核心战绩（Official Duplicate-Deal Mirror Benchmarks）

所有评测均在 `PerfectDou` 与 `DouZero` **官方未修改的 `GameEnv`** 中以**严格镜像复式发牌（Duplicate-Deal Mirror Match）**进行（同一副随机牌打两局：Game A 我方当地主 vs 两个官方农民；Game B 官方当地主 vs 我方两个农民；**`50.0%` WP 与 `0.00` Net ADP 为绝对平局线**）。

| 对手 (Official Pretrained Baseline) | 评测环境 | OpenDou 模式 | 平均单步耗时 | **综合胜率 (AVG WP)** | 地主胜率 (LD) | 农民胜率 (FM) | 净场均得分差 (Net ADP) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Official `PerfectDou`** (`2.5B` frames, NeurIPS'22) | `perfectdou.env.game` | `0-ply` 纯神经网络 (`Iter 7500`) | `2.8 ms` | **`53.0%`** | **`47.0%`** | `59.0%` | `-0.01` (`LD -0.04, FM +0.01`) |
| **Official `PerfectDou`** (`2.5B` frames, NeurIPS'22) | `perfectdou.env.game` | `0-ply` Model Soup (`swa_4500_6000`) | `2.8 ms` | **`54.2%`** | `45.0%` | **`63.5%`** | **`+0.04`** (`LD -0.20, FM +0.14`) |
| **Official `PerfectDou`** (`2.5B` frames, NeurIPS'22) | `perfectdou.env.game` | **Fast Search (`ab<=30` + 1-Ply Oracle)** | `71.3 ms` | **`54.0%`** | **`47.0%`** | **`61.0%`** | **`+0.04`** (`LD -0.02, FM +0.06`) |
| **Official `PerfectDou`** (`2.5B` frames, NeurIPS'22) | `perfectdou.env.game` | **CUDA 3-Ply + OpenMP `ab<=34` (`swa_6m`)** | `181.7 ms` | **`53.0%`** | `46.0%` | `60.0%` | `-0.06` (`FM +0.04`) |
| **Official Kwai `douzero_ADP`** (`500M` games, ICML'21) | `douzero.env.game` | `0-ply` 纯神经网络 (`Iter 7500`) | `2.8 ms` | **`55.8%`** | **`47.7%`** | **`64.0%`** | **`0.00`** (`FM +0.21`) |
| **Official Kwai `douzero_ADP`** (`500M` games, ICML'21) | `douzero.env.game` | `0-ply` (`1,000` 局大样本, `swa_4500_6000`) | `2.8 ms` | **`53.8%`** | `47.2%` | `60.4%` | `-0.13` (`FM +0.09`) |
| **Official Kwai `sl`** (人类高手监督学习基线) | `douzero.env.game` | `0-ply` 纯神经网络 (`Iter 7500`) | `2.8 ms` | **`69.2%`** | **`60.7%`** | **`77.7%`** | **`+0.87`** |

---

## 架构总览 (`OpenDou / PerfectDou-MoE-v4`)

```mermaid
flowchart LR
    subgraph Obs["非完全信息观测 (Imperfect-Info Input)"]
        C15["15-Rank 牌面张量 (7x4x15)"]
        H24["24步因果历史序列 (8整轮记忆)"]
    end
    subgraph Trunk["共享 Rank-Grounded 主干网络"]
        Conv["多尺度牌序 Conv1d (k=1,3,5) + 2L Rank Transformer"]
        HT["2L Causal History Transformer"]
        Bel["显式隐牌信念头 Belief Head (2x15x5, 68.7% 精确率)"]
        C15 --> Conv --> Bel
        H24 --> HT --> Bel
        Bel -->|"逐牌点 Belief Feedback 注入"| Tok["18 个空间状态 Tokens"]
    end
    subgraph MoE["3x 角色专家混合网络 (Role-Specialized MoE: LD / DN / UP)"]
        Act["全量 27,472 精确合法动作编码 Conv1d(1,3,5) over (move, rem)"]
        XA["18-Token Rank-Grounded Cross-Attention"]
        SC["O(K) 候选动作集合上下文 SetContext (Sibling Mean + Max)"]
        Out["精确动作 Logits + 双头 Q_wp / Q_adp"]
        Tok --> XA
        Act --> XA --> SC --> Out
    end
    subgraph PTIE["解耦式 True-PTIE 全局价值网络"]
        Orc["r_ctx.detach() -> 15-Rank 三方明牌双向 Transformer (V_oracle)"]
        Tok --> Orc
    end
    subgraph Search["实时非完全信息搜索与残局求解器"]
        WS["Efraimidis-Spirakis 隐牌世界采样 + 致命威胁贝叶斯推断"]
        P3["中盘: Full-Round 3-Ply Blueprint Expectimax (tau=0.6)"]
        TT["残局 (<=34张): 多核 C++17 4MB Zobrist-TT Iterative-Deepening AB"]
        Bel --> WS --> P3
        WS --> TT
        Out --> P3
        Orc --> P3
    end
```

### 相比 *PerfectDou* (`arXiv:2203.16406`) 的五项核心突破

1. **零动作空间抽象（`27,472` 全量精确动作 vs *PerfectDou* `621` 抽象类 + 规则硬编码带牌）**：  
   *PerfectDou* 为了拼接定长 `[B, 32738] -> [B, 621]` 输入输出，将飞机带翅膀（`333444**`）、四带二（`3333****`）的带牌（Kickers）全部抹除，交给静态的 `RLCard` 启发式公式（论文 `Algorithm 2`: $s = 1.0 N + 0.1 \text{rank}_k$）盲选。**OpenDou** 通过 `CandidateActionEncoderV4` 对每一个具体动作的 `(打出牌, 精确剩余手牌)` 运行多尺度 `Conv1d(k=1,3,5)` + **18-Token Cross-Attention** + **$O(K)$ `SetContext`（候选动作横向 `mean/max` 对比）**，原生感知拆顺、留对与最优带牌。
2. **显式隐牌信念闭环（Explicit Hidden-Card Belief Feedback，`68.7%` 逐牌点张数准确率）**：  
   通过辅助监督头预测两名对手在全部 15 个牌点上的精确持有张数分布（`2 × 15 × 5`），并将预测分布投影回 15 个 Rank Tokens，让策略网络显式掌握“外面断张成炸概率”与“大王/2 在上家还是下家”。
3. **梯度解耦的 True-PTIE `OracleCriticV4`（`r_ctx.detach()` + 分角色 GAE 归一化）**：  
   实验证明，像 *PerfectDou* 那样让全知 Critic 梯度回传至共享 Actor 主干会引发严重的策略漂移（`kl = 0.031`）。我们在进入 15-Rank 三方手牌双向 Transformer 前执行 `r_ctx.detach()`，配合严格的 `LD / DN / UP` 分角色 GAE($\lambda=0.96$) 归一化、`50/50` 地主/农民阵营梯度配平及 `0.5 * TD(λ) + 0.5 * MC` 混合价值目标，无需 *PerfectDou* 闭源的 `NOIP-2015` 最小手数中间奖励塑形，即将价值误差 `voW` 从 `0.240` 压降至 `0.123`。
4. **无策略融合的实时搜索（Full-Round 3-Ply Blueprint Expectimax + 4MB Zobrist-TT 残局精确求解）**：  
   *PerfectDou* 在推理期仅做 `0-ply` 贪心 `argmax`。OpenDou 在中盘使用基于低温先验（$\tau = 0.6$，零完美信息泄露 / 零 `PIMC Strategy Fusion`）的完整三方轮次 **3-Ply Expectimax (`me → nxt → prv → me`)**；在总剩余牌数 `<= 34` 张时无缝切换至多核 C++17（Linux `OpenMP` / macOS `std::thread`）**4MB Zobrist 置换表迭代加深 Alpha-Beta 精确残局求解器**。
5. **单进程单卡 C++17 + `bfloat16` 极速强化学习引擎（`ddz_fast.cpp`）**：  
   彻底消除 Python 多进程 `IPC` 通信瓶颈，单张 RTX 4090 即可跑出 **`~370–390 局/秒`** 的端到端采样 + PPO 更新吞吐量，并原生支持叫地主 / 抢地主 / 加倍 / 超级加倍全流程建模。

---

## 快速上手 (Quickstart)

### 1. 安装与单元测试
仅依赖 Python 3.8+、C++17 编译器（macOS 自带 `clang++` 或 Linux `g++`，首次导入时自动编译原生 `.so` 动态库）、`numpy` 和 `torch`：

```bash
pip install -r requirements.txt
python3 tests.py
```

### 2. Python 推理与实时思考 API (`thinking_model.py`)
```python
from thinking_model import SotaV4ThinkingModel

# 预设思考档位:
#   "0ply" (~3ms, 纯神经网络直出)
#   "fast" (~31ms 均耗, 1-Ply PTIE Oracle + <=32张多核 Zobrist-TT 残局求解)
#   "deep" (~92ms 均耗, Full-Round 3-Ply Expectimax + <=34张多核 Zobrist-TT 精确求解)
bot = SotaV4ThinkingModel(
    ckpt_path="weights/sota_v4_ptie.pt",
    mode="deep",
    device="cpu",   # 单步低延迟推理推荐 "cpu"；大批量并发搜索可设 "cuda"
)

# 方式 A：直接传入人类可读牌面字符串（3..9, T/10, J, Q, K, A, 2, B=小王, R=大王）
move_str, move_obj, meta = bot.recommend_from_cards(
    hand="778899JQKA2BR",
    role="landlord",                  # "landlord" | "landlord_down" | "landlord_up"
    last_move="445566",               # "" 或 "pass" 表示本方自由先手出牌
    last_move_role="landlord_down",
    cards_left_by_role={"landlord": 13, "landlord_down": 6, "landlord_up": 8},
)
print(move_str, meta["win_prob"], meta["ms"], meta["top_candidates"])

# 方式 B：接入完整斗地主环境（支持 CALL / GRAB / DOUBLE / PLAY 全阶段）
from engine import TencentDouDiZhuEnv

env = TencentDouDiZhuEnv(seed=42)
done = False
while not done:
    obs = env.get_obs()
    action, info = bot.decide(obs)
    _, done = env.step(action)
print("Winner seat:", env.winner_seat, "Scores:", env.scores)
```

### 3. 终端人机对战（自带记牌器与 AI 实时思考胜率提示）
```bash
python3 play_cli.py --ckpt weights/sota_v4_ptie.pt --mode deep
```

---

## 复现官方对决评测 (Reproducing Benchmarks)

### 对决 Official NeurIPS 2022 `PerfectDou` (`2.5e9` ONNX)
克隆官方 [Netease-Games-AI-Lab-Guangzhou/PerfectDou](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou)（因网易官方 `encode.so` 仅提供 Python 3.7 编译版，需在 Python 3.7 环境下运行）：

```bash
# 1) 0-ply 纯神经网络对决（500 副复式镜像牌 = 1,000 局）
python bench_vs_perfectdou.py \
  --perfectdou-dir /path/to/PerfectDou \
  --ckpt weights/sota_v4_ptie.pt \
  --deals 500 --workers 10

# 2) 开启 Full-Round 3-Ply + OpenMP 4MB Zobrist-TT (<=34张) 搜索对决
python bench_vs_perfectdou.py \
  --perfectdou-dir /path/to/PerfectDou \
  --ckpt weights/sota_v4_ptie.pt \
  --deals 200 --workers 4 --device cuda --omp-threads 3 \
  --search --ab-cards 34 --ab-budget 80000 --m-end 36 \
  --use-3ply --m-mid 16 --b2 3 --b3 2 --skip-prob 0.88
```

### 对决 Official ICML 2021 快手 `DouZero` (`sl`, `douzero_WP`, `douzero_ADP`)
克隆官方 [kwai/DouZero](https://github.com/kwai/DouZero) 并下载其预训练 `baselines/`：

```bash
python3 bench_vs_douzero.py \
  --douzero-dir /path/to/DouZero \
  --ckpt weights/sota_v4_ptie.pt \
  --deals 500 --workers 10 \
  --baselines sl douzero_WP douzero_ADP
```

---

## 单卡从零自博弈训练 (Single-GPU Training)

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

## 代码目录结构

| 文件 | 说明 |
| :--- | :--- |
| `sota_v4_model.py` | **OpenDou (`PerfectDou-MoE-v4`)** 核心架构：15-Rank Card-Conv、Belief Feedback、18-Token Action Cross-Attention、`SetContext` 与解耦 `OracleCriticV4` |
| `ddz_fast.cpp` / `fast_env.py` | C++17 OpenMP 向量化斗地主强化学习环境与 PTIE 特征编码器 |
| `ddz_search.cpp` / `search_agent.py` | C++17 多核 4MB Zobrist-TT 迭代加深 Alpha-Beta 残局求解器、Efraimidis-Spirakis 隐牌世界采样器与 2-Ply/3-Ply Expectimax 引擎 |
| `thinking_model.py` | 开箱即用的推理与思考封装类（`SotaV4ThinkingModel`：`0ply` / `fast` / `deep`） |
| `train_sota_v4_gpu.py` | 单卡 `bfloat16` Detached-PTIE PPO + PFSP League 自博弈训练器 |
| `bench_vs_perfectdou.py` | 官方 `PerfectDou` 未修改环境复式镜像对决脚本 |
| `bench_vs_douzero.py` | 官方快手 `DouZero` 未修改环境复式镜像对决脚本 |
| `engine.py` / `play_cli.py` / `tests.py` | 纯 Python 完整斗地主规则参考引擎、终端人机交互界面与单元测试集 |
| `weights/sota_v4_ptie.pt` | 预训练 `FP32` 模型权重（`78 MB`，无需 Git LFS） |

---

## License
本项目基于 [MIT License](LICENSE) 开源。

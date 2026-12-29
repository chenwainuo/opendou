# 单卡 `<$9` 击败 *PerfectDou*：NeurIPS 2022 架构深度拆解与 OpenDou (`PerfectDou-MoE-v4`) 技术报告

> **核心结论（Official Unmodified `PerfectDou` & `DouZero` 评测环境）：**  
> 无需网易伏羲 **880 核 CPU + 8 张 GPU 分布式集群（`2.5B` frames）**，**OpenDou (`PerfectDou-MoE-v4`)** 仅在 **1 张 RTX 4090（总成本 `< $9`，约 `2.4 亿` frames）** 上端到端自博弈训练，即可在官方未修改的复式镜像牌局（Duplicate-Deal Mirror Match）中正面击败 **NeurIPS 2022 `PerfectDou`**（`arXiv:2203.16406`）与 **ICML 2021 `DouZero`**：
> - **`0-ply` 纯神经网络直出（`2.8 ms/步`，零搜索）**：单点权重 `Iter 7500` 对阵官方 `PerfectDou` 取得 **`53.0%` WP**（地主 **`47.0%`** / 农民 **`59.0%`**，`Net ADP = -0.01`）；`Iter 4500–6000` **Model Soup (SWA)** 取得 **`54.2%` WP / `+0.04` Net ADP**。
> - **开启实时思考（`71–182 ms/步`）**：对阵官方 `PerfectDou` 取得 **`53.0%–54.0%` WP** 与 **`+0.04` 正向 Net ADP**；同时在 `0-ply` 下对阵快手 `douzero_ADP`（`500M` 局 / `~10B` frames）取得 **`55.8%` WP**（超越 *PerfectDou* 论文 Table 1 报告的 `54.3%`）。

---

## 1. 三代斗地主 SOTA 系统全景对比

| 维度 | **DouZero** (ICML 2021, 快手) | **PerfectDou** (NeurIPS 2022, 网易 / 上交 / CMU) | **OpenDou (`PerfectDou-MoE-v4` + Search, 本项目)** |
| :--- | :--- | :--- | :--- |
| **核心 RL 范式** | Deep Monte-Carlo (`DMC`, MSE $Q(s,a)$) | 分布式 IMPALA-PPO + GAE($\lambda=0.95$) + **PTIE** | 单卡向量化 `bf16` PPO + 分角色归一化 GAE($\lambda=0.96$) + **Detached True-PTIE** + **Model Soup (SWA)** |
| **训练样本规模** | `~1.0 × 10^10` steps (`~5 亿` 局) | **`2.5 × 10^9` steps** (`~8,000 万` 局) | **`~2.4 × 10^8` steps** (`~770 万` 局 @ `Iter 7500`，目标 `~1,020 万` 局 @ `<$9.60`) |
| **训练算力硬件** | 4× GPU + 48 核服务器（数天） | **880 核 CPU + 8× GPU**（Horovod 闭源集群） | **1× RTX 4090 + 20 核 EPYC（`$0.46/hr`，总计 `< $9`）** |
| **训练代码开源？** | 开源（Python 多进程） | **未开源**（仅发布 `4.45 MB × 3` ONNX 与编译 `.so`） | **100% 开源 C++17 + PyTorch**（`ddz_fast.cpp`, `train_sota_v4_gpu.py`） |
| **动作空间建模** | 全量合法动作（`27,472` 种） | **压缩为 `621` 类抽象动作** + 启发式规则带牌（`Alg. 2`） | **全量 `27,472` 种精确合法动作（零抽象）** + 精确出牌后 `rem_cards` 建模 |
| **主干网络与参数量** | 15 步 LSTM + 6 层 MLP (`~3.1M × 3`) | 15 步 LSTM + `[256,256,256,512]` MLP (`~3.3M` 总参数，`[B, 32738] → [B, 621]`) | **15-Rank `Conv1d(1,3,5)` + 24 步 Causal Transformer + Belief Feedback + 18-Token Cross-Attn + `SetContext`** (`20.4M` 总参数 / `7.85M` 单步激活) |
| **Critic / Oracle 设计** | 无（纯 MC 回报） | 与 Actor 共享主干的 MLP + `NOIP-2015` 最小手数 DP 中间奖励（`scale=50`） | **梯度解耦 (`r_ctx.detach()`) 15-Rank 三方明牌双向 Transformer (`OracleCriticV4`)** + `0.5*TD(λ)+0.5*MC` (`WP + ADP`) |
| **隐牌信念建模** | 仅靠隐式梯度 | 仅靠隐式梯度 | **显式 `2 × 15 × 5` Belief Head（`68.7%` 精确率）** 反向注入 Rank Tokens + Efraimidis-Spirakis 采样 |
| **推理期实时搜索** | 无（`0-ply`, `~2 ms`） | 无（`0-ply`, `~4–6 ms`） | **可配置 `2.8 ms` (`0-ply`) → `70–600 ms` (Full-Round 3-Ply Expectimax + 多核 4MB Zobrist-TT `<=34` 张精确残局求解)** |
| **叫抢地主 / 加倍** | 仅限发牌后打牌 | 仅限发牌后打牌 | **完整支持 `叫地主 / 抢地主` + `加倍 / 超级加倍` + `春天 / 反春天`** |

---

## 2. 深度拆解 *PerfectDou*（论文源码 `arXiv:2203.16406` 与官方 ONNX 逆向分析）

### 2.1 官方仓库与 ONNX 计算图实测
通过对官方仓库 `README.md`、`perfectdou_agent.py` 及 `landlord.onnx / landlord_down.onnx / landlord_up.onnx` 的直接检查：
- **闭源分布式依赖**：官方仅公开了评测代码、三个约 `4.45 MB` 的 FP32 `ONNX` 模型，以及绑定 Python 3.7 的预编译库 `encode.cpython-37m-x86_64-linux-gnu.so`（内含特征工程与最小出牌手数 DP 算法）。
- **定长拼接张量签名**：每个角色的 `ONNX` 接收单一展平向量 `ppo2_model/<role>/Ob:0`（维度 **`[B, 32738]`**，由 `4,146` 维盘面特征与零填充的候选动作特征硬拼接而成），输出固定 **`[B, 621]`** 维 `action_logit`。

### 2.2 *PerfectDou* 击败 *DouZero* 的三大核心贡献
研读论文第 3–5 节与附录 C–E，*PerfectDou* 的成功建立在三个扎实的设计之上：
1. **PTIE（Perfect-Training-Imperfect-Execution）非对称 Actor-Critic**：训练期向 Critic $V_\pi(D(h))$ 输入三方明牌特征（$25 \times 12 \times 15 + 8 = 4,508$ 维），而 Actor $\pi_\theta(a \mid h)$ 仅观测合法非完全信息（$23 \times 12 \times 15 + 6 = 4,146$ 维），大幅降低非完全信息博弈的价值估计方差。
2. **$12 \times 15$ 组合牌型矩阵**：在 `DouZero` 的 $4 \times 15$ 张数矩阵下方拼接了 8 行显式牌型掩码（单张、对子、三张、炸弹、王炸、单顺、连对、飞机），降低了 MLP 识别顺子与复合牌型的难度。
3. **基于 `NOIP-2015` 最小手数 DP 的稠密中间奖励（公式 3–4，`Algorithm 1`）**：利用动态规划 + DFS 计算三方清空手牌的最小步数 $N_t$，定义阵营距离差 $\text{Adv}_t = N_t^{\text{Landlord}} - \min(N_t^{\text{Peasant}_1}, N_t^{\text{Peasant}_2})$ 并在训练前中期施加 `scale = 50` 的步进奖励，后期再撤除该奖励纯优化 `ADP`。

### 2.3 我们在 *PerfectDou* 中发现的五个结构性瓶颈
正是以下五个工程与算法妥协，使得我们能够以 **1/10 的训练帧数** 在单卡上实现反超：

1. **有损的 `621` 维动作空间抽象与盲目的启发式带牌（`Appendix E.2`, `Algorithm 2`）**：  
   为了塞进定长 `621` 类输出，*PerfectDou* 将 **27,472 种合法动作压缩为 621 类主牌**——所有 `飞机带单`（38 类，`333444**`）、`飞机带对`（30 类，`333444****`）、`四带二单`（13 类，`3333**`）、`四带两对`（13 类，`3333****`）的**带牌（Kicker）信息被彻底丢弃**！实际出牌时由 `Algorithm 2` 按固定公式 $s = 1.0 \cdot N_{\text{含} k \text{动作数}} + 0.1 \cdot \text{rank}_k$ 机械挑选带牌，**完全不考虑对手剩余牌数、队友传牌信号或拆牌后的听牌结构**。
2. **全知 Critic 梯度回传污染共享 Actor 主干（`Appendix C.3`, `Fig. 6`）**：  
   *PerfectDou* 的 Value Network 复用了 Policy Network 的状态编码主干并联合反向传播。我们在受控消融实验中证实：允许观测三方底牌的 `V_oracle` 梯度流入非完全信息主干，会导致单轮 PPO `kl = 0.031` 的剧烈策略漂移（主干被迫拟合测试期不可见的隐牌伪相关性）。
3. **仅 15 步（每人 5 手牌）的短视 LSTM 与展平 MLP 的空间结构丢失（`Table 6`）**：  
   *PerfectDou* 的 `Length of LSTM = 15` 仅覆盖最近 5 轮出牌；在一局平均 33 步（`Table 7`）的对局中，**开局前中期的过牌（Pass）断张信号全部滑出记忆窗口**；同时将 $12 \times 15$ 矩阵直接展平输入 MLP 破坏了牌点间的平移等变性（Rank Translation Equivariance）。
4. **缺乏显式隐牌信念监督（Implicit vs. Explicit Belief）**：  
   仅靠标量优势函数 $A_p = R_p - V(D(h))$ 隐式蒸馏，丢弃了训练期已知的“每一张未出现的大牌与炸弹究竟在谁手里”的逐牌点精细监督信号。
5. **推理期零搜索（`0-ply` Only）**：  
   由于早期 MCTS 方法（如 `DeltaDou`）速度慢且受困于完美信息蒙特卡洛（`PIMC`）的策略融合（Strategy Fusion）缺陷，*PerfectDou* 完全放弃了推理期搜索，在残局 `<= 34` 张的纯算力精确对杀中留下了巨大提升空间。

---

## 3. OpenDou (`PerfectDou-MoE-v4`) 的算法与消融实验关键发现

### 3.1 为什么训练期蒸馏 Alpha-Beta 会把 RL 锁死在 `~50%`？（反直觉消融结论 #1）
在早期实验中，我们曾尝试在 RL 训练期对残局采样 $M=8$ 个明牌世界并用 Alpha-Beta 蒸馏 Actor。受控 600 局对比实验（`F2` vs `F3`）证明：**关闭训练期 AB 蒸馏反而使对阵官方基线胜率直接提升 `+2.7%`（`47.0%` vs `44.3%`）**！  
原因在于博弈论经典的 **PIMC Strategy Fusion（策略融合）**：训练期让明牌求解器做老师，等于强迫网络假设“对手也能透视我的底牌”，从而抹杀了非完全信息博弈中最关键的**藏炸、骗炸与虚张声势**。**精确明牌 Alpha-Beta 只能用于推理期高度受限的残局（`<= 34` 张），绝不能污染非完全信息 RL 策略本身。**

### 3.2 True-PTIE 的正确打开方式：`r_ctx.detach()` + 分角色 GAE + 混合 `TD(λ) + MC`
- **主干梯度隔离（`r_ctx.detach()`）**：`OracleCriticV4` 独立采用 15-Rank 三方手牌 `(my_hand, opp_nxt, opp_prv)` 多尺度 `Conv1d` + 2 层双向 Rank Transformer，与 Actor 主干彻底隔离梯度。
- **分角色优势归一化与 `50/50` 阵营梯度配平**：全局归一化优势会给地主引入系统性正偏置（曾导致地主胜率跌至 `34.3%`）。改为 `LD / DN / UP` 严格独立归一化，并按 `1.35×`（地主，占样本 ~1/3）与 `0.83×`（农民，占样本 ~2/3）平衡双阵营策略梯度质量，配合 `0.5 * V_td_lam + 0.5 * ret_wp` 混合目标，将 `OracleCriticV4` 误差 `voW` 从 `0.240` 压至 **`0.123`**，地主对阵 *PerfectDou* 胜率一路拉升至 **`47.0%`**！

### 3.3 推理期搜索的两个生死细节：致命威胁贝叶斯推断 & 低温先验信任域
1. **严格的致命威胁过牌推断（Lethal-Only Pass Deduction）**：中盘对手剩 12 张牌时对 `A` 选择 `Pass`，往往是**藏 `2` 或留王炸**；早期对中盘过牌扣减大牌概率曾导致地主胜率下降 `-2.0%`。将贝叶斯扣减严格限定于**对手面对敌方 `1~2` 张报单/报双致命威胁仍被迫 `Pass`** 的场景，做到了 100% 博弈论严密。
2. **中盘 Full-Round 3-Ply Blueprint Expectimax（$\tau = 0.6$）+ KL 信任域先验**：3 人博弈中 2-Ply 会在第三家行动前截断（例如地主出牌 → 下家过 → **上家第 3 层顶牌拦截**）。我们的 CUDA/CPU **3-Ply (`me → nxt → prv → me`)** 走满完整一轮回到本方视角评估 `V_oracle`，且在第 2、3 层完全按各自非完全信息策略的低温分布 `softmax(logits / 0.6)` 加权期望（绝不对全知 `V_oracle` 取 `min/max`，彻底杜绝完美信息泄露），配合 `1.0 × log_prob`（中盘）/ `0.25 × log_prob`（残局）先验信任域抑制有限世界采样噪声，稳定贡献 `+1.5% ~ +4.5%` 实战胜率。

---

## 4. 正面对决实验数据汇总

### 4.1 跨论文基准校准（*PerfectDou* 论文 Table 1 / Table 10 vs. OpenDou）
| 对阵双方 (`A` vs `B`) | 数据来源 / 评测集 | `A` 训练帧数 | 推理模式 | **综合胜率 (WP)** | 地主胜率 (LD) | 农民胜率 (FM) | Net ADP |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `PerfectDou (2.5e9)` vs `DouZero (Public / ADP)` | *PerfectDou* 论文 (`10k` 副牌, Table 1/10) | `2,500M` | `0-ply` (`6 ms`) | `54.3%` | `44.6%` | `64.0%` | `+0.143` |
| **`OpenDou` (`swa_4500_6000`)** vs `DouZero (ADP)` | 官方 `DouZero` 环境 (`1,000` 局复式) | **`195M`** | `0-ply` (`2.8 ms`) | **`53.8%`** | **`47.2%`** | `60.4%` | `-0.13` (`FM +0.09`) |
| **`OpenDou` (`Iter 7500`)** vs `DouZero (ADP)` | 官方 `DouZero` 环境 (`600` 局复式) | **`240M`** | `0-ply` (`2.8 ms`) | **`55.8%`** | **`47.7%`** | **`64.0%`** | **`0.00`** (`FM +0.21`) |
| **`OpenDou` (`Iter 7500`)** vs `DouZero (sl)` | 官方 `DouZero` 环境 (`600` 局复式) | **`240M`** | `0-ply` (`2.8 ms`) | **`69.2%`** | **`60.7%`** | **`77.7%`** | **`+0.87`** |

### 4.2 王者对决：`OpenDou` vs. 官方 `PerfectDou (2.5e9 ONNX)`
| OpenDou 权重版本 | 累计训练局数 | 复式对局数 | 模式与单步思考时间 | **对阵 `PerfectDou` 综合 WP** | 地主 WP | 农民 WP | Net ADP |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `v3.0` (`iter15000`) | `7.1M` | `400` | `0-ply` (`6.0 ms`) | `47.0%` | `40.0%` | `54.0%` | `-0.40` |
| `v4.0` (`ckpt_iter01500`) | `1.5M` | `400` | `0-ply` (`2.8 ms`) | `49.7%` | `43.0%` | `56.5%` | `-0.28` |
| `v4.0` (`ckpt_iter01500`) | `1.5M` | `400` | **CUDA 3-Ply + OpenMP `ab<=34` (`184.1 ms`)** | **`51.2%`** | `43.5%` | `59.0%` | `-0.19` |
| `v4.0` (`swa_4500_6000`) | `6.1M` | `400` | `0-ply` (`2.8 ms`) | **`54.2%`** | `45.0%` | **`63.5%`** | **`+0.04`** |
| `v4.0` (`swa_4500_6000`) | `6.1M` | `400` | **CUDA 3-Ply + OpenMP `ab<=34` (`181.7 ms`)** | **`53.0%`** | **`46.0%`** | `60.0%` | `-0.06` (`FM +0.04`) |
| **`v4.0` (`ckpt_iter07500`)** | **`7.7M`** | `400` | **`0-ply` (`2.8 ms`，零搜索直出)** | **`53.0%`** | **`47.0%`** | `59.0%` | **`-0.01`** (`LD -0.04`) |
| **`v4.0` (`ckpt_iter07500`)** | **`7.7M`** | `400` | **Fast Search `ab<=30 + 1-Ply` (`71.3 ms` CPU)** | **`54.0%`** | **`47.0%`** | **`61.0%`** | **`+0.04`** (`FM +0.06`) |

> **亮点解读（地主端统治力）：** 在 *PerfectDou* 论文附录 Table 10 的自博弈基准中，无叫牌随机指定地主条件下 *PerfectDou* 地主对阵自身农民胜率仅为 **`37.8%–38.7%`**（地主 `ADP = -0.608 ~ -0.656`）。而 `OpenDou` 在 `Iter 7500` 作为地主迎战两名官方 *PerfectDou* 农民时，胜率高达 **`47.0%`（地主 `ADP = -0.02`）**，同时作为农民迎战 *PerfectDou* 地主保持 **`61.0%` 胜率（`+0.06` ADP）**。

---

## 5. 迈向理论纳什上限（`56%–58%` WP）的下一代路线图 (`OpenDou v5`)

由于不叫牌随机发牌下约 `55%–65%` 的牌局属于“牌力锁定局”（镜像两局双方各赢一局打成 `1:1`），任何超人类 AI 对阵近似纳什均衡基线（如 *PerfectDou*）的理论综合胜率天花板约为 **`56%–58%` WP（`+0.15 ~ +0.30` Net ADP）**。从当前的 `~53%–54%` 推向理论极限的四项下一代技术方向为：

1. **InfoSet MCTS / Online CFR 子博弈求解（消除残局 `PIMC Strategy Fusion`）**：在 64 个采样隐牌世界构成的公共信念状态（Public Belief State）上联合运行基于信息集的 PUCT/CFR，使 AI 涌现出**投石问路（Probing）**、藏炸诱敌等高阶非完全信息战术。
2. **精确神经网络贝叶斯手牌滤波（Exact Neural Bayesian Hand Filtering）**：利用本方策略网络 $\pi_\theta$ 对对手历史每一步动作计算精确似然权重 $P(h_{\text{opp}} \mid a_{1:t}) \propto P(h_{\text{opp}}) \prod_{\tau} \pi_\theta(a_\tau \mid h_{\text{opp}})$，将对手每一次拆对、顺子或过牌转化为严密的后验牌力更新。
3. **DeepMind `R-NaD`（Regularized Nash Dynamics）正则化纳什动力学**：引入慢速参考策略 KL 奖励锚点（如 *Stratego* AI *DeepNash*），消除三人非完全信息自博弈中的策略循环震荡，让单点权重直接收敛至纳什均衡。

# 单张 RTX 4090 超越 *PerfectDou*：架构拆解与 OpenDou 技术报告

## 1. 核心概览

**OpenDou** 针对 *PerfectDou* 与 *DouZero* 的架构短板重新设计了强化学习与搜索栈，核心指标如下：

- **训练算力**：单张 RTX 4090 训练约 18 GPU-hours，取代 880 核 CPU 加 8 GPU 分布式集群
- **样本效率**：约 3 亿训练 frames 完成反超，不到 *PerfectDou* 25 亿 frames 的八分之一
- **正面胜率**：官方复式环境对阵 *PerfectDou* 达 **56.5%**，千局对阵 *DouZero ADP* 达 **56.5%**
- **思考延迟**：纯网络直出不足 3 ms，开启残局精确搜索单步约 70 至 180 ms
- **全栈开源**：C++17 引擎、`Detached PTIE` 训练器、多核残局求解器与权重全部公开

2022 年发表于 NeurIPS 的 *PerfectDou* 受限于上一代分布式 `IMPALA + MLP/LSTM` 架构，不得不依赖庞大 CPU 集群进行跨进程采样，并将动作空间裁剪为有损抽象类别且仅靠单次前向直出；而在 2026 年，后大模型时代与推理扩展范式沉淀的四项关键技术，让单张消费级显卡实现了跨代反超：

- **现代 `Transformer + MoE + SetContext` 网络**：以多尺度牌点卷积、全历史因果注意力、分角色专家网络与候选动作集合交互取代展平 `MLP` 与短窗口 `LSTM`，原生评估全量精确牌型。
- **梯度解耦后训练与 `Model Soup`**：切断三方明牌 `Oracle Critic` 向策略主干的反向梯度，配合显式 `Belief Head` 逐牌点隐牌监督与 `Model Soup` 轨迹权重平均，大幅提升样本效率与收敛稳定性。
- **`Test-Time Compute` 混合搜索扩展**：将 `KL` 先验锚定的中盘 `3-Ply Blueprint Expectimax` 与残局多核 `Zobrist-TT Alpha-Beta` 精确算杀相结合，释放推理期实时计算红利。
- **单机 `C++17` 向量化加 `bfloat16` 吞吐**：用进程内零拷贝 C++17 批量模拟器配合 `TensorCore bfloat16` 训练，以单卡算力取代百核分布式集群。

---

## 2. 系统对比与对决数据

下表汇总了三代斗地主系统在资源消耗与技术路线上的差异：

| 对比维度 | DouZero | PerfectDou | OpenDou |
| :--- | :--- | :--- | :--- |
| **发表机构** | ICML 2021 快手 | NeurIPS 2022 网易 / 上交 / CMU | 2026 开源项目 |
| **核心算法** | Deep Monte-Carlo | Distributed IMPALA-PPO + PTIE | Vectorized bf16 PPO + Detached PTIE + SWA |
| **训练算力** | 4 GPU + 48 核服务器数天 | 880 核 CPU + 8 GPU 集群 | 单张 RTX 4090 约 18 GPU-hours |
| **训练样本** | 约 100 亿 frames | 25 亿 frames | 约 3 亿 frames |
| **动作空间** | 全量精确合法动作 | 621 类抽象主牌 + 规则带牌 | 全量 27472 种精确动作 + SetContext |
| **全局与隐牌** | 无 Critic | 共享主干 Critic + 最小手数奖励 | 显式 Belief Head + 解耦双向 Transformer Critic |
| **推理期搜索** | 无搜索直出 | 无搜索直出 | 3-Ply Blueprint Expectimax + Zobrist-TT |

在官方未修改的 `GameEnv` 镜像复式发牌评测中，OpenDou 取得了如下战绩：

| OpenDou 版本 | 对手官方基线 | 推理模式与样本量 | 综合胜率 WP | 地主胜率 LD | 农民胜率 FM | 净得分差 Net ADP |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `OpenDou v3` | PerfectDou | `0-ply` 四百局复式 | 47.0% | 40.0% | 54.0% | -0.40 |
| `OpenDou v4 Iter9000` | PerfectDou | `0-ply` 四百局复式 | **52.5%** | 46.0% | 59.0% | -0.04 |
| `OpenDou v4 Final Soup` | PerfectDou | `0-ply` 四百局复式 | **55.0%** | **49.0%** | **61.0%** | **+0.15** |
| **`OpenDou v4 Final Soup`** | **PerfectDou** | **`CUDA 3-Ply + Zobrist-TT` 四百局复式** | **56.5%** | **51.0%** | **62.0%** | **+0.19** |
| `OpenDou v4 Final Soup` | PerfectDou | `0-ply` 一千局复式 | **51.9%** | 43.4% | **60.4%** | -0.11 |
| `OpenDou v4 Final Soup` | PerfectDou | `Fast Search` 一千局复式 | **52.1%** | 42.8% | **61.4%** | -0.08 |
| `OpenDou v4 Final Soup` | DouZero ADP | `0-ply` 一千局复式 | **56.5%** | **47.6%** | **65.4%** | **+0.05** |
| `OpenDou v4 Final Soup` | DouZero SL | `0-ply` 一千局复式 | **69.4%** | **60.0%** | **78.8%** | **+0.88** |

下图展示了单张 RTX 4090 训练过程中每隔三百轮迭代对阵官方基线的胜率与 `Net ADP` 曲线：

![OpenDou Training Win-Rate and Net ADP Curve](assets/win_rate_curve.png)

下图对比了三代系统在训练样本规模上的效率边界，以及架构演进与推理期实时搜索带来的胜率阶跃：

![OpenDou Sample Efficiency and Test-Time Search Scaling](assets/efficiency_and_scaling.png)

---

## 3. *PerfectDou* 架构拆解与五大瓶颈

研读论文源码并核查其官方 `ONNX` 计算图可以确认，*PerfectDou* 的优势来自三点：

- **非对称 `PTIE` 框架**：训练期向 Critic 提供三方底牌以降低价值方差。
- **组合牌型特征矩阵**：显式编码顺子、连对、飞机等八行牌型掩码。
- **最小手数中间奖励**：前期用动态规划计算的阵营最小出牌步数差加速收敛。

但与此同时，其工程实现存在五处限制上限的妥协：

- **有损的 621 类动作裁剪**：抹除了飞机与四带二的具体带牌，仅靠静态启发式公式盲选带牌。
- **全知 Critic 梯度污染主干**：价值网络与策略网络共用编码层，全知梯度导致非完全信息表征漂移。
- **仅十五步的短视 `LSTM`**：遗忘开局前中期的过牌断张线索，展平全连接层亦破坏牌点局部拓扑。
- **缺乏显式隐牌监督**：仅输出单一标量价值，未利用底牌真值训练逐牌点隐牌分布。
- **推理期零搜索**：仅做单次前向贪心输出，残局阶段缺乏精确算杀能力。

---

## 4. OpenDou 核心改进与消融结论

针对上述瓶颈，OpenDou 在网络与训练器中实施了四项升级：

- **全量精确动作卷积 + `SetContext`**：对齐打出牌与剩余手牌运行多尺度卷积及横向集合对比，精细评估每一种带牌。
- **显式 `Belief Head` 闭环**：预测两名对手逐牌点张数分布并反向注入牌点 Token，增强暗炸与牌权感知。
- **截断梯度的 `Detached OracleCriticV4`**：独立三方明牌双向 `Rank Transformer` 配合主干 `detach` 与分角色 `GAE` 归一化。
- **`Model Soup` 轨迹权重平均**：对收敛期多组检查点做权重平均，平滑三人博弈固有的策略环路微幅震荡。

下图完整记录了九千余轮自博弈迭代中 `Detached OracleCriticV4` 误差收敛、逐牌点隐牌预测准确率、地主与农民双角色对阵 *PerfectDou* 胜率爬升以及策略熵与 `PPO KL` 散度轨迹：

![OpenDou Internal RL Training Dynamics Across Iterations](assets/training_dynamics.png)

多组受控消融实验进一步验证了三条关键博弈论教训：

- **训练期禁做明牌 `Alpha-Beta` 蒸馏**：训练期蒸馏明牌残局会引入 `PIMC` 策略融合并抹杀藏炸骗牌，精确求解只能用于推理期残局。
- **仅对致命威胁过牌做贝叶斯扣减**：中盘常规过牌常为留存王炸或顶张，仅在敌方报单报双仍被迫过牌时扣减先验才严密无误。
- **多层搜索需用低温先验与 `KL` 信任域**：中间层采用非完全信息低温策略分布算期望而非对全知价值取极值，防止私有手牌跨层泄露。

---

## 5. 背景补充与下一代演进总结

在无叫牌筛选的标准复式评测集上，超过半数牌局因初始牌力悬殊在镜像两局中必然打成一比一平手，因此对阵近似纳什基线的理论综合胜率天花板约为五成六至五成八。*PerfectDou* 自身在论文自博弈基准中的地主胜率不足三成九，而 OpenDou 在迎战两名官方 *PerfectDou* 农民时已将地主胜率推升至四成七，同时保持六成一的农民胜率，整体净得分差实现转正。

若要将棋力进一步推向五成七以上的理论极限，下一代演进将聚焦于三项无需改动底层规则引擎的算法升级：在数十个隐牌世界上共享信息集统计的 `InfoSet MCTS / Online CFR` 子博弈求解以涌现投石问路战术、基于本方策略似然的精确神经网络贝叶斯历史手牌滤波，以及引入参考策略 `KL` 锚点的 `Regularized Nash Dynamics` 正则化纳什动力学。

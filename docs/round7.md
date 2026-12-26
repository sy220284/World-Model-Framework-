# 第七轮研究 | 深层求解、跨域复用与配对响应

2026-12-26。限合成数值研究。F、G、G2、H 均在生成正式结果前用 Git 提交冻结代码、出题和门槛。F、G、G2 的训练进程与终测标签隔离。H 为同进程模拟器开发实验。所有生成器均由研发方设计，未做外部第三方或真实行业验证。新能力均为显式选项。

## F · 深层候选求解

[协议](../experiments/deep-independent/protocol.md) · [逐题结果](../experiments/deep-independent/records-f.json.gz)

| 方法 | 低阶 | 单隐层 | 深层 | 结构外 | 总通过 | 拟合 CPU 秒 | 进程 CPU 秒 | 累计墙钟秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nested | 51 | 59 | 0 | 0 | 110/240 | 62.48 | 98.42 | 103.94 |
| deep | 51 | 60 | 54 | 0 | 165/240 | 55.99 | 90.70 | 95.95 |

20 个种子、12 个机制，每层 60 题。相对原方法 55 胜 0 负，三个深层机制分别通过 17、20、17 题。相同上限为 256 次候选评分、64 个展开节点、5 秒 CPU、25 秒墙钟。所有原通过任务保留。拟合 CPU 下降约 10.4%，单次测时仅用于冻结门槛。更复杂的可变分母、多波叠加和嵌套激活仍为 0/60。部分深层任务受起点及样本分布影响，未获得全局收敛保证。

先运行联合回归，随后从残差与导数的投影中选择第二个输入方向，同时迭代两个系数，并检验分母在激活之前或之后的作用。每个完整拟合表达式都送入同一解释器评分，投影、更新与分母筛选计入 CPU。只在 2 至 5 个变量、16 至 512 行、至少 96 次候选时执行新增步骤，否则沿用前序方法。外部 JSONL / CSV 的 learn 支持 `--schedule deep --budget 256`，沿用原验证、发布及按版本预测流程，不能与持久库复用参数混用。

## G 与 G2 · 跨域迁移和生成排序

[G 协议](../experiments/domain-transfer/protocol.md) · [G 数据](../experiments/domain-transfer/records-g.json.gz) · [G2 协议](../experiments/domain-transfer/protocol-g2.md) · [G2 数据](../experiments/domain-transfer/records-g2.json.gz)

库存、知识和益智三个合成域分别使用独立输入名、范围与概率分布，按随机顺序进入。共享有限表达式语法，任务独立抽取，没有指定上一代哪个结构在下一代必然重现。第一域供学习，后两个域全部计分。每个模式每个种子启用独立进程。整个会话按 CPU 和累计墙钟计费，含结构提取及筛选。终测在训练进程退出后生成。每题 64 次候选，验证数据只验证整程序及其来源。

| 实验 | 方式 | 后两域合计 | 进程 CPU 秒 | 累计墙钟秒 |
|---|---|---:|---:|---:|
| G | 无历史 | 114/320 | 22.17 | 22.72 |
| G | 固定顺序 | 118/320 | 21.42 | 21.83 |
| G | 训练投影筛选 | 132/320 | 22.00 | 22.51 |
| G | 投影加历史排序 | 131/320 | 26.87 | 27.34 |
| G2 | 无历史 | 146/400 | 28.39 | 28.86 |
| G2 | 原投影筛选 | 182/400 | 26.51 | 27.10 |
| G2 | 保留本地特征 | 192/400 | 24.03 | 24.63 |
| G2 | 保留本地特征加历史排序 | 193/400 | 26.55 | 27.12 |

G 的主对照新增 28 题，丢失 11 题且 CPU 超标。11 题全在三变量知识任务。先插入历史特征会挤占本地特征位置。G2 使用新的 20 个种子，固定本地特征池，仅在第一轮剩余误差需要解释时，借用当前正交基检查至多 36 个历史扩展。通过 192/400，相对无历史新增 46 题且全部有历史来源，原通过任务无退化。分别从 69、26、51 题升至 79、49、64 题。排序组相对保护组 7 胜 6 负，益智退化 1 题，未过门槛。两次实验不可拼接为一个样本。尚未证明开放环境下持续增长或生成器自主进化。

研究接口 `TransferStudy(names,mode="protected").domain(domain,schema,tasks,budget=64)` 每域一次。schema 只接受 1 至 4 个显式无量纲字段，单位字符串为 `1`。tasks 元素为来源 ID、机制族 ID、训练样本及独立验证样本。只在内存中以内联表达式复用，不能据此将源域权限迁移到新域。示例见 [隔离进程](../experiments/domain-transfer/worker.py)。

## H · 不预选目标的配对响应

[协议](../experiments/paired-response/protocol.md) · [批次记录](../experiments/paired-response/records-h.json.gz)

20 个种子 × 3 域 × 5 种机制。单字段对照找回 60/60 个单字段响应、0/60 个混合响应。增加同单位加权差值后，两类均为 60/60。拓展组共检查 4500 个候选，未见误报，含空效应与终测机制变化各 60 批。字典外非线性响应 0/60。拓展组 CPU 25.09 秒，对照 10.80 秒，额外计算成本明确存在。

每个回合有 control、treatment 两个实体，各有时间 0 和 1 两条记录。初始观测只能有一个字段不同。对每个变化输入，遍历下一时刻字段及同单位字段对，利用训练数据估计输出组合和输入响应。报告中的目标为处理组与对照组的 left 差减去 ratio 倍 right 差，预测值为同一 expression 在两组初始输入上的差。训练至少 24 对，验证与终测各至少 12 对。输入、回合与记录互斥，验证和终测只能否决。只适用于受控模拟器。观测表不能验证随机分配、隐藏混杂或因果路径，学习的线性组合也不等价于开放语义。

```sh
python -E -S -B -m ywm_research discover-interventions --train train.jsonl --validation validation.jsonl --final final.jsonl
python -E -S -B -m unittest discover -s tests_research
python -E -S -B experiments/verify_round7.py
```

加 `--single-only` 可运行单字段对照。归档核验检查文件指纹、配对、资源和汇总。原始响应通过冻结生成器重建，归档核验不能替代复跑。

## 完整复跑

使用 Linux、Python 3.12 和未占用的工作树路径。正式种子随提交号变化，需在对应冻结提交运行。

```sh
git worktree add --detach ../check-f 26617f8a57c8fa07f970501886de82a14739921e
git worktree add --detach ../check-g 890554b267c8ca753c687a844f3ffb6f8d8704b3
git worktree add --detach ../check-g2 71ad555d6e0a25934023efb4746ffe0fdcd570d2
git worktree add --detach ../check-h 8325d1f47d2a38aaf42b10eaa286a70734da8a5e
(cd ../check-f && python -E -S -B experiments/deep-independent/evaluate_deep.py F.json)
(cd ../check-g && python -E -S -B experiments/domain-transfer/evaluate_transfer.py G.json)
(cd ../check-g2 && python -E -S -B experiments/domain-transfer/confirm.py G2.json)
(cd ../check-h && python -E -S -B experiments/paired-response/evaluate_paired.py H.json)
```

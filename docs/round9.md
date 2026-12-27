# 第九轮集成与验收

目标是检验一条新规律在发现之后，能否通过额外验证、进入任务库、跨进程执行，并给下一轮学习提供可追溯的材料。任务发布与递归研究分别保留自己的准入条件。

## 可复核结果

在仓库根目录使用 Python 3.12，仅需标准库。脚本使用合成数据生成器，启动独立进程，经真实 CLI 发布并关闭数据库，再从新连接执行。测试目录只由复验脚本引入。

```bash
python -E -S -B -m unittest discover -s tests_research -v
python -E -S -B experiments/verify_round8.py
python -E -S -B experiments/verify_round9.py > /tmp/ywm-round9.json
cmp experiments/round9/records.json /tmp/ywm-round9.json
```

[本次记录](../experiments/round9/records.json)在同一环境连续生成两次，字节相同。不同解释器、平台或数学库的浮点差异可能改变内容摘要。第八轮归档保持原样，校验已有记录不等于重新训练。

|受控验证|结果|可解释范围|
|---|---|---|
|下一步字段差|第五批 24 条最大绝对误差 1.12×10⁻¹⁶ 以内|同一生成规律，独立样本|
|配对响应|第五批 32 条最大绝对误差 1.23×10⁻¹⁵ 以内|已知配对与单字段干预，不能证明真实因果|
|递归复用|三个进程各验证 3 题，第三代启用补充结构|固定题族，记录完整表达式和预测|
|跨域|库存和知识各 3 题，后者匹配库存父结构|无量纲变量，依赖显式接口|
|表征否决|归一化均方误差约 0.06204，线性对照约 2.12×10⁻³²|强基线阻止了一个弱候选，不能据此比较全部算法|

这些样例用于验证执行路径。开放语义、外部公共基准、独立盲评以及长期净收益仍未验证。

## 离线发现如何进入任务库

```bash
python -m ywm_research publish-offline --store tasks.sqlite --source series --context difference \
  --train train.jsonl --validation selection.jsonl --final final.jsonl --fresh fresh.jsonl --fields a b
python -m ywm_research publish-offline --store tasks.sqlite --source simulator --context response \
  --train pairs-train.jsonl --validation pairs-selection.jsonl --final pairs-final.jsonl \
  --fresh pairs-fresh.jsonl --fields c d --changed a --grow
```

前面三批数据重算候选和原有确认结果。第四批独立验收，均方误差上限为 10⁻⁸，最大绝对误差上限为 10⁻⁴。数据必须保持同一模式，批次间不得复用观测 ID、经历或预测输入。相同请求可重试。原始数据由调用方保存，数据库保留身份、摘要和版本凭据。

第一例计算下一时刻的 a−b。第二例输入对照组当前字段和 `treated.a`，预测 Δc−ratio×Δd，其中 Δ 为处理组减对照组。用返回的 `step` 生成目标，按 `release_id` 核对计划再运行。[完整示例](../experiments/verify_round9.py)另用第五批数据计算真实结果。

在同一来源内，账本按领域、经历、实体、真实时刻和字段保存已知事实的摘要。阶段任务、显式反馈和外部数值样本共用这一检查，包括非输入字段。未知值不占用已知事实，冲突会回滚当前写入事务。来源、字段意义与任务家族仍须如实声明。旧账本自动增加索引表，无法从旧摘要还原未记录的事实。

### 同一能力的更新

数值学习的训练集和验证集各至少要有两个不同输入。同一上下文、同一合同只启用一条公式。新公式必须在训练集和独立验证集上都修正旧公式的错误，训练输入不能共线。账本保留通过验收的数值验证输入，替换时逐点回放，旧输入不会送入拟合过程。新增存储计入容量上限，不保留整份原始世界。旧库缺少回放输入时，先用新证据重新验证原公式。

通常要求历史预测变化不超过 10⁻⁴。允许统一偏移校准，条件是新旧公式在训练、验证和历史输入上的差值一致。斜率变化等会改写历史预测的情形保守拒绝。若返回 `published=false` 和 `blocked_reason`，则 `release_id` 指向保留的原能力，验证样本已消耗，重试不会重复计数。

## 递归复用和版本迁移

`python -m ywm_research recursive-advance --store generations.sqlite --request generation.json` 接收 names、budget 和 tasks。每项任务依次给出来源 ID、家族、训练集、验证集，每条样本为输入字典与目标值。跨域时提供 domain 和无量纲 schema。首代省略 expected，此后填入上一代 digest。每次写入前重放历史并核对表达式、预测和谱系。递归学习还会核对拟合公式实际使用的输入，避免通过替换无关列重复使用证据。历史越长，重放成本越高。研究记录不会自动获得任务执行权限。

生产者被替换后，旧计划仍会被阻止。按依赖顺序调用 `stage-migrate`，用新的独立训练和验证事实重新执行上游。替换表是旧发布 ID 到新发布 ID 的 JSON 对象。目标语义、阶段和时间跨度必须匹配。通过时在同一事务里启用新绑定并退役旧绑定，随后重新规划。同一能力改绑上游时须走迁移入口，不能通过新建任务保留两个活动绑定。旧凭据保持原样，失效的生产者不能通过直接激活旧绑定绕过检查。

```bash
python -m ywm_research stage-migrate --store tasks.sqlite --release "$old_consumer" \
  --replacements replacements.json --train-query train-q.jsonl --train-outcomes train-y.jsonl \
  --validation-query valid-q.jsonl --validation-outcomes valid-y.jsonl
```

表征训练命令和 Python 函数默认都要求超过三种基线，缺少可用对照时拒绝。复现弱基线开发实验时须显式传入 `--allow-weak-baseline` 或 `require_superiority=False`。所有对照使用相同的可见目标，最后可见值缺失时退回训练均值。

## 初生世界的实际执行

先安装仓库根目录的运行依赖，使用新检查点。

```bash
python ywm_runtime.py world garden.json --seed 34500 --steps 650 --research-store garden.sqlite
python ywm_runtime.py world garden.json --steps 150 --research-store garden.sqlite
```

首个个体只使用已经认识的动作和未受阻的位移，取 12 个坐标样本训练，在后续地图用 6 个不同输入验收。通过后，规划时按发布的表达式推算自由移动，重启和每步决策前核对活动版本。撤销后停用原绑定，不自动切换到其他版本。两个存档须一起保留。碰撞、动作语义和其他个体不在这个预测任务内。运行时仍沿用 10.0 兼容字段，V11 指虚拟世界实验。

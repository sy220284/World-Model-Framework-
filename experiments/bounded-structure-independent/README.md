# 第五轮 A：基础结构候选生成独立封存评估

**结论：新有界结构候选方法带来局部真实误差及成本改善，但未通过预注册主通过率与分域非退化门槛，应保留 fixed 默认；bounded 只作显式研究入口。** 8种子是探索性结果，不证明普适优势。

## 冻结输入及原始结果

- 首次冻结源码本地提交 `836b17d5d46447e1efca74cb8f767bf1c6becfb4`、Git tree `dd5174b3c2bb8616de6b2cfe494988bf9e5b0075`。
- 同一源码树远端发布提交 `33bbd1c0744547a7875fced631241affdec6d91b`。
- 8 独立种子×3良性数值领域×3结构复杂度，共72任务。3456训练、1728独立验证、2304最终盲输入标签，输入/身份独立并含新范围偏移。两搜索臂候选上限256、单候选64展开节点、总展开上限16,384；相同训练唯一择优、验证准入而非改选原则。
- 训练/验证 MSE准入≤1e-8；终盲要求准入且NRMSE≤1e-6、最大误差≤1e-6×max(1,训练尺度)。拒绝但存在有限可执行候选时，实际候选终盲误差单独记录，不能当作成功；对未准入标签仍施加预冻结10分惩罚。全部72任务计分。
- 五臂每臂8个独立fresh-process worker，总40/40完成，0worker异常、0超时、0候选预算违规。真实总CPU108.05s、wall109.57s、最大batch RSS25,020KiB，Python3.12.16。共享主机另有低优先级任务，初始load5.68/6.92/7.50，结束5.57/6.59/7.32，测时不等同无资源竞争环境。

| 方法 | 准入且终盲通过 | 惩罚NRMSE | 全部候选实际NRMSE（拒绝也评） | 实际CPU / wall |
|---|---:|---:|---:|---:|
| fixed | 37/72（51.39%） | 4.8611 | 0.26611 | 52.79 / 53.18s |
| bounded-structure | 40/72（55.56%） | 4.4444 | 0.22435 | 38.12 / 38.66s |
| 训练均值 | 0/72 | 10.0000 | 1.33144 | 7.06 / 7.36s |
| 原始线性ridge | 8/72 | 8.8889 | 0.99115 | 4.82 / 4.97s |
| 二阶ridge | 16/72 | 7.7778 | 0.46499 | 5.27 / 5.40s |

新方法相对fixed：
- 通过率提升4.17个百分点，4胜、1负、67任务通过状态不变；未达到预设+10个百分点。
- 拒绝惩罚误差改善8.57%、全部冻结候选实际NRMSE改善15.69%；CPU减少27.79%、wall减少27.31%，成本门槛通过。这是实测局部效益，不是算法普适净收益。
- 实际评分fixed 10,362、新方法10,331；新方法记录46,179个实际计费展开节点、2,216,592 node-row诊断，旧fixed node-row 12,571,248，两臂都无预算违规。旧版没有同口径累计展开字段，不将缺失字段解释成零。候选计量不是真实CPU时间。
- fixed有35/72训练欠拟合，bounded有32/72训练欠拟合，无独立验证单独拒绝或已准入后终盲失败；两个符号臂全部2304个终盲输入均存在有限候选预测，未准入仍分别1120和1024标签计失败惩罚。

### 真实分层表现

| 分层 | fixed通过 | bounded通过 | 结果 |
|---|---:|---:|---|
| 简单 | 24/24 | 24/24 | 均完整 |
| 二阶复合 | 13/24 | 16/24 | 有改善 |
| 多算子 | 0/24 | 0/24 | 仍未能形成准入 |
| 库存 | 14/24 | 16/24 | 改善 |
| 知识关系数值 | 8/24 | 10/24 | 改善 |
| 抽象益智 | 15/24 | 14/24 | -4.17个百分点，未过≤2个百分点不退化门槛 |

二阶统计基线是最强固定统计对照（实际候选NRMSE0.4650），其多算子实际误差0.5135低于fixed 0.5631和bounded 0.5401，但并未通过多算子严格准入。该分层差异不能靠平均分掩盖。

主预注册准入通过率+10pp及分域非退化不满足；尽管成本和部分误差门槛达到，整体 net gain=false。**不再用本轮已揭盲数据优化并重新报告为新独立结果；后续必须另封新机制、更大种子和更强基线。**

## 独立性与证据

所有数据是纯合成良性归一化库存、知识表格与抽象益智数值，不涉及个人记录、实体控制或外部动作。每个fresh worker临时目录只有公共模型绑定和评分辅助，不含公式生成器或整体语料；只收到训练/验证及无标签终盲输入。独立父进程收到固定预测后计算全部误差；不访问旧次盲数据或研发示例。

- `protocol-a.json`：预冻结数据、预算、朴素统计比较及门槛。
- `corpus_a.py`：独立可复现语料生成器（生成文件原始SHA `41a24f4f6fe62d7b75d3b203fedb26f93a9f7b979bde5cc41ffbe8ab6deefcaa`，不重复存储）。
- `binding-rules.json`、`scoring.py`、`worker_a.py`、`evaluator_a.py`：实际冻结独立执行及数值评分代码。
- `frozen-manifest-a.json`：冻结源码和所有脚本、语料指纹，原SHA `f8973228a9726864aa26169a76ea69df3fdea6787fadbb7092d516bfd3729e9b`。
- `sealed-report-a.json.gz`：40批全部任务的原始结果（含拒绝、候选计量、分层、配对和成本），不含原始盲标签/输入/预测数组或模型表达式。
- 原始解压报告SHA `2b1a342f482cbefe2e4b594bd317479c6e4c63a8d8fcd9af5eac36d615dd649d`。
- `verify_evidence.py`：离线重建语料指纹、核对每个input-only worker的payload指纹、预算、惩罚、指标与门槛。
- `same_tree_replay.py`：明确远端实际commit+tree的新复跑，不冒充原历史执行；只替换冻结身份检查，原评价器、数据、预算与评分规则不变。

### 离线核验

```sh
sha256sum -c SHA256SUMS
python3.12 -B verify_evidence.py
```

### 原本地冻结源码完整复跑

从已有历史提交的仓库根目录运行，独立临时工作树，Linux Python3.12.x：

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" 836b17d5d46447e1efca74cb8f767bf1c6becfb4
mkdir "$tmp/run"
cp experiments/bounded-structure-independent/{protocol-a.json,corpus_a.py,binding-rules.json,scoring.py,worker_a.py,evaluator_a.py,frozen-manifest-a.json} "$tmp/run/"
cd "$tmp/run"
python3.12 -B corpus_a.py
python3.12 -B evaluator_a.py --repo "$tmp/source" \
  --head 836b17d5d46447e1efca74cb8f767bf1c6becfb4 \
  --tree dd5174b3c2bb8616de6b2cfe494988bf9e5b0075 \
  --out "$tmp/reproduced-a.json"
```

### 远端同源码树独立复跑

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" 33bbd1c0744547a7875fced631241affdec6d91b
mkdir "$tmp/run"
cp experiments/bounded-structure-independent/{protocol-a.json,corpus_a.py,binding-rules.json,scoring.py,worker_a.py,evaluator_a.py,frozen-manifest-a.json,same_tree_replay.py} "$tmp/run/"
cd "$tmp/run"
python3.12 -B same_tree_replay.py --repo "$tmp/source" --check-only
python3.12 -B corpus_a.py
python3.12 -B same_tree_replay.py --repo "$tmp/source" --out "$tmp/reproduced-same-tree-a.json"
```

远端复跑验证指定远端commit、完全一致Git tree、洁净工作区，每个worker前后重新核对；外层明确保存实际源码身份、历史冻结引用和原生复跑报告指纹。CPU/wall及含测时的JSON字节不要求一致，原报告只能以历史归档SHA核验。不得覆盖失败证据。

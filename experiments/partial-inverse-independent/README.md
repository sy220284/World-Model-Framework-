# C：局部逆向子目标基础结构候选生成独立封存评估

**结论：新 decomposed 搜索未在独立封存任务中形成任何新增能力，额外报告行工作增加81.03%，不晋升；fixed 保留默认。建议从当前活动研发路径移出本次 partial_inverse 方案，原冻结 Git commit、数据、算法实现及全部正负实验历史保留用于独立复验。** 本目录的复验入口必须指定原冻结源码树，不依赖当前 HEAD 是否仍存在该实验模块。

## 冻结源码、协议与语料

- 正式本地冻结提交 `9c753283520e9e69a97da7e7fbed603867fed365`；Git tree `994e09f1aa0d36b9aa97c5fad64a2d9b9cdb7f6a`。
- 已发布的完整等树提交 `bbb8998a6b4db85d3a019a47c5ad908bab6f61b1`；需按此历史提交另建洁净工作树复跑（不在当前默认应用路径复现旧实验）。
- 确认有界、新增模块冻结内容 blob 分别为 `fba7bf288251a7225cb87cca26818dc1a90fd7ca`、`044e05250973f90b3a4524ef90ee8b3cf47c00fe`。本次独立评价器只调用公开 API，不查研发组具体公式/留出标签；旧 A/B 已揭盲语料不参与 C。
- 6个新独立种子 × 3领域 × 3结构复杂度，9预先确定机制族，各6个独立参数实例，54配对任务。2,592训练行、1,296独立验证行、1,728终盲行（5,616独立episode），终盲包含只部分变量及全部变量超出训练值域的情形；生成器验证同一任务内全部输入、ID和episode隔离。
- 数据仅为新合成良性库存数值、知识关系数值、抽象益智；无真实个人数据、外部服务或外部动作。
- 三臂全部使用相同任务、独立 fresh worker、相同训练候选评分上限256、单候选64展开节点、累积评分展开上限16,384、训练/验证MSE阈值1e-8。相同候选/节点上限不是相同实际工作量证明；实际共同工作口径与限制在见到任何结果前另冻结于 `resource-clarification-c.json`。主工作行代理上限786,432/任务；新增逆向、投影索引及匹配的额外行工作真实计入。其他臂无法通过公开接口完整证明非候选辅助工作行和共同实际工作硬上限；不视不可比计数为零，不假称等算力。固定方法缺累计展开节点计量，仅有理论上界及实测节点行。
- 同训练唯一候选＋独立验证否决；只允许准入且独立终盲NRMSE≤1e-6、最大绝对误差≤1e-6×max(1,训练标签标准差)才通过。未准入、异常、缺失/超时全部计惩罚10并保留；有限拒绝候选的真实终盲误差作为额外描述性指标，绝不当作通过。
- 每个worker仅收到独立训练/验证标签及终盲无标签输入，不传机制公式/语料生成器/原始终盲标签；独立父进程收到固定候选预测后计算误差。正常 API 隔离，不宣称恶意Python代码硬沙箱。162 fresh workers 交错顺序，单worker超时120s；无基于中间结果的选择性停止/重复。

## 实测结果（162/162任务尝试完整）

| 方法 | 准入且终盲通过 | 惩罚NRMSE ↓ | 全部实际候选NRMSE ↓ | CPU / wall |
|---|---:|---:|---:|---:|
| fixed | 12/54（22.22%） | 7.77778 | 1.082216 | 51.09 / 51.92s |
| bounded | 12/54（22.22%） | 7.77778 | 0.923670 | 33.07 / 33.41s |
| decomposed | 12/54（22.22%） | 7.77778 | 0.923670 | 35.01 / 35.51s |

各臂42/54均训练欠拟合；无缺候选、无独立验证单独拒绝、无准入后终盲失败，所有拒绝仍存在有限实际候选供独立描述性评分（不得算成功）。每臂1,344个未准入终盲标签计失败惩罚。162/162原始逐任务checkpoint与完整原报告逐项相同。0预算违规、0worker异常、0超时。总worker CPU119.17s、wall120.84s、最大RSS20,548KiB，Linux Python3.12.16。计时包含真实进程启动/拟合/验证预测/终盲预测，父进程数据生成与汇总不在worker计时中；共享资源实际初始load0.75/1.11/3.08，结束2.21/1.44/2.93。

### 分层与保持

| 分层 | fixed | bounded | decomposed |
|---|---:|---:|---:|
| 简单 | 12/18 | 11/18 | 11/18 |
| 二阶复合 | 0/18 | 1/18 | 1/18 |
| 多算子 | 0/18 | 0/18 | 0/18 |
| 库存 | 6/18 | 6/18 | 6/18 |
| 知识关系 | 0/18 | 0/18 | 0/18 |
| 抽象益智 | 6/18 | 6/18 | 6/18 |

- decomposed 相对 bounded **0胜、0负、54平**；保持12/12，54/54内容ID及全部候选误差相同，9机制族无一净增通过。相对 fixed 1胜、1负、52平，保持11/12，不得因综合通过数相同掩盖原简单机制退化。
- 预注册要求至少两个不同机制族各自真实净增加≥1个准入且终盲通过任务、整体及分域/分复杂度不劣、bounded原通过保持100%、整体惩罚误差不劣。此次质量/保持/不退化通过，但**机制族增益门槛失败**。
- 新方法相对有界搜索的CPU比例1.05864（+5.86%，低于1.25上限），wall增加约6.29%；同时共同实际工作完整计量未证实，独立资源接受门槛不通过。该口径已在见到C结果前明确；不得从等候选上限推断等算力。
- 相对于 fixed，bounded/decomposed 仅保有实际候选描述性误差改善，综合严格通过数未增长；bounded 仍是显式研究候选，decomposed 不晋升。**C是六种子的探索性结果、不确立普适优劣。后续不得针对本组公式或标签改算法后复报为新盲测。**

### 真实辅助工作与未触发分解

| 真实计量 | fixed | bounded | decomposed |
|---|---:|---:|---:|
| 候选评分次数 | 11,640 | 11,585 | 11,585 |
| 累计评分展开节点 | 未报告 | 53,073 | 53,073 |
| 候选节点行代理 | 12,339,168 | 2,547,504 | 2,547,504 |
| 实际执行节点行（单独报告） | 12,339,168 | 840,192 | 840,192 |
| 额外辅助行 | 未单独报告 | 未单独报告 | 2,064,302 |
| 合计可报告训练工作行代理 | 12,339,168（候选口径） | 2,547,504（候选口径） | 4,611,806（候选+额外辅助） |

decomposed 有42/54任务实际启动辅助工作：逆向目标行517,248，投影行249,336，匹配行1,297,718，合计2,064,302，126个分解子目标，但**0匹配、0新增分解候选评分**。报告的合计工作行代理相对bounded增加81.03%，两者本体候选次数、节点行、实际执行节点行、最终内容ID完全相同。各任务公开报告工作行proxy最大312,144/65,520/114,672，均未超共同786,432。缺失的其他臂额外辅助行是未知计量，而非相加为零的实际算力。完整固定分域结果、任务失败类别、CPU、实际计费及各项附加计量都保留。综合净收益gate=false。

## 证据与归档验证

- `protocol-c.json`、`pre-frozen-c.sha256`、`resource-clarification-c.json`：初始冻结及结果前冻结资源口径。数据和评分不随测试结果更改。
- `corpus_c.py`：新独立合成语料生成，生成出的原始JSON SHA256 `e2bdf21c1369912bde764c90a3d7d44151dd3590e00dc8de127d2f02b14aa007`，不重复存储大语料。
- `binding-c.json`、`worker_c.py`、`evaluator_c.py`、`scoring_c.py`：正式绑定、实际执行、计量及评分。
- `frozen-manifest-c.json`：正式源码、各冻结文件及远端同树指纹，SHA256 `1666cfabce073228cd241f0e7fd503230492b8fc73cca1e7ad0b079fe9a91c67`。
- `sealed-report-c.json.gz`：162个任务的完整独立原报告，保留失败、准入、候选实际数值评分、资源和分层结果，不含真实标签、预测/输入数组、模型表达式或私有路径。解压原报告SHA256 `c1102dbfa8a39e0d4daebbea539058361c2a6ac96b4e6d0cceea8c8ac6be5794`。
- `verify_evidence.py`：离线重建源语料、检查冻结哈希、逐task输入-only payload指纹、训练尺度、预算/辅助计量、惩罚及聚合门槛。核验归档不能代替完整模型复跑。
- `same_tree_replay.py`：明确核验指定远端实际commit和相同的冻结tree，在该源码上新复跑，记录原历史冻结引用、实际执行身份及原生新报告SHA。数据、评分和正式评价器原字节不改。

### 离线归档核验

```sh
sha256sum -c SHA256SUMS
python3.12 -B verify_evidence.py
```

### 正式本地历史源码独立复跑

仅在有历史本地提交的仓库根执行，使用临时洁净工作树。不要在当前HEAD运行已退役实现。

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" 9c753283520e9e69a97da7e7fbed603867fed365
mkdir "$tmp/run"
cp experiments/partial-inverse-independent/{protocol-c.json,corpus_c.py,scoring_c.py,pre-frozen-c.sha256,resource-clarification-c.json,binding-c.json,worker_c.py,evaluator_c.py,frozen-manifest-c.json} "$tmp/run/"
cd "$tmp/run"
python3.12 -B corpus_c.py
python3.12 -B evaluator_c.py --repo "$tmp/source" \
  --head 9c753283520e9e69a97da7e7fbed603867fed365 \
  --tree 994e09f1aa0d36b9aa97c5fad64a2d9b9cdb7f6a \
  --out "$tmp/reproduced-c.json"
```

### 远端同源码树独立复跑

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" bbb8998a6b4db85d3a019a47c5ad908bab6f61b1
mkdir "$tmp/run"
cp experiments/partial-inverse-independent/{protocol-c.json,corpus_c.py,scoring_c.py,pre-frozen-c.sha256,resource-clarification-c.json,binding-c.json,worker_c.py,evaluator_c.py,frozen-manifest-c.json,same_tree_replay.py} "$tmp/run/"
cd "$tmp/run"
python3.12 -B same_tree_replay.py --repo "$tmp/source" --check-only
python3.12 -B corpus_c.py
python3.12 -B same_tree_replay.py --repo "$tmp/source" --out "$tmp/reproduced-same-tree-c.json"
```

远端复跑在每个worker前后核对指定历史源码身份、完全相同的tree、洁净工作区；新测计时及其JSON字节不要求与原归档完全一致。保留所有负结果，禁止覆盖历史证据。本研究调用仅限独立良性数值研究内核，不运行旧历史实验。

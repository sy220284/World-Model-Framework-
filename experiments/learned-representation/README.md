# 第三轮：学习式时序世界表征的独立评价

**结论：获得可运行的学习式时序预测与冻结读出，但未达到预注册的独立预测、迁移、有效秩或质量—成本净收益门槛。** 不应据此宣布通用世界模型、能力自生或自进化。末次可见值基线在本轮最强，应保留为真实基线。

## 冻结对象与结果

- 源码提交：`6f7986eeefed54e68cdc8a76e22908b4acbc33ad`
- Git tree：`e20461a172259b01ebcfbbe5e1bc48b5a32d5d06`
- 数据：纯合成库存观察与文档关系图统计；2域、3个种子、384个独立 episode、5,376个观察、4,224个合法历史窗口、21,766个可见未来目标。源训/选、独立普通与缺失留出、两个陌生数据机制的支持/选择/留出均按完整 episode 隔离。
- 每次输入只含过去3步的6属性、时间年龄及缺失掩码；未来1步6目标。未知不补成零或预测值，未观察真值不评分。编码器100轮、4维、学习率0.025；读出候选和准入门槛在独立评价前冻结。
- Python 3.12.16，六个 fresh-process worker，**6/6完成，0异常、0超时**；总真实 CPU 141.24s，端到端 wall 146.92s，fresh-process 峰RSS 22,388KiB。共享主机另有低优先级测试，wall不等同无竞争延迟。

### 主实验

以下为按独立 episode 和可见目标等权的 NRMSE，包含预注册的拒绝惩罚（每个未预测的可见目标按归一化绝对误差10计算）；数值越低越好。通过episode阈值为 NRMSE ≤ 0.65。

| 方法 | 源留出 clean+missing | 陌生机制早期（支持1/2/4 episode） | 支持8 episode | 源通过数 | 失败目标（全部评估） |
|---|---:|---:|---:|---:|---:|
| 末次可见 | 0.5585 | 0.5240 | 0.5262 | 51/72 | 0/20,057 |
| 训练均值 | 0.9480 | 1.1363 | 1.1265 | 13/72 | 0/20,057 |
| 原始窗口＋掩码岭读出 | 0.5892 | 0.6559 | 0.5673 | 44/72 | 0/20,057 |
| 冻结表示岭读出 | 6.8967 | 6.9449 | 6.9227 | 9/72 | 13,301/20,057 |
| 原始＋冻结表示岭读出 | 6.8873 | 6.8998 | 6.8709 | 10/72 | 13,301/20,057 |
| 编码器直接预测 | 6.9542 | 零样本 7.0859 | 不适用 | 3/72 | 5,306/7,979 |

6个预测编码器仅库存域2/3通过准入；库存1批及知识域3/3共4批因训练或选择表示坍缩被拒绝。两批接受模型仍分别在普通留出、新机制留出的有效秩未达到2。拒绝是正常、有意的质量门禁，而非worker故障；本研究未用测试数据调整模型，也没有静默切换成其他方法挽救表示臂。

仅在接受的两个库存批次中做**条件性描述**（不能代替完整无偏评估）：源留出原始/表示/混合 NRMSE 0.6645/0.6902/0.6620；陌生机制支持8 episode 分别为0.6099/0.7680/0.6126，末次可见为0.5717。没有显示稳定迁移优势。

### 真实时间、样本效率及宽接口次要评价

- 全批可比较工作量下，末次可见 CPU 2.70s、wall 3.07s；原始岭读出 74.12s/76.71s；冻结表示与混合分别 15.64s/16.41s 和52.89s/55.11s（各包含一次共享预训练）。因拒绝而减少实际工作量，不可把该成本降低称为增益。峰RSS是批次进程峰值而非分模型独立测量。
- 达到预定 NRMSE 0.65 目标的完整支持 episode 数，冻结表示相对末次 12个配对机制中1个更少、10个更多、1个相同或均未达到；混合1个更少、8个更多、3个相同或均未达到。
- 另按预先限定的库存 on_hand / 知识 edges 单目标、支持1/4 episode 实际调用冻结读出迁移 API。24次比较8次完成、16次因预训练未接受而不可用。接受子集下实际 raw/latent/hybrid 42/4/46维，保留全部输入，每臂实际1个线性候选；因符号搜索32维上限所有臂公平关闭符号候选，不能宣称生成新符号原语。接受子集的指定目标 k1/k4 的NRMSE：raw 3.356/4.494、latent 1.095/0.467、hybrid 37.102/1.949。此为条件性探索结果，不覆盖拒绝样本，不等于主实验质量净增益。

原始归档 JSON SHA-256：
`06db432441ef98c54e5d8d797e6dc98046c7f12398cf124a53af9f20f57c8cde`。
冻结 manifest SHA-256：
`08282e0077eeb727dab3c49cd96b95fad497c4e235e01dad3b4c2f5929775040`。
语料由确定性生成器重建，原始 JSON 文件 SHA-256：
`114f047a0d357d21fa1bc6c69ffdcc96950cc304dbdb81b52929a0ca839b69ac`，
不重复储存生成后的整份语料。所有样本都是公开后可复现实验用的合成数值，不是用户记录；本轮揭盲后不得继续当作新盲测使用。

## 文件与复验

- `protocol.json`：主实验预先冻结数据、评分、候选、准入和资源规则。
- `secondary_protocol.json`：真实迁移接口的次要实验规则。
- `corpus.py`：独立可确定性生成的合成数据。
- `binding.py`：公共时序契约绑定，逐窗口核对真实输入与 independently reconstructed source facts。
- `scoring.py`：独立评分器、同一岭读出、可见性掩码、有效秩及时间测量。重新冻结前仅缓存每组共享的充分统计量；公开数据的四个λ全部系数及选择结果逐项完全相等，未修改数据、阈值或候选。
- `worker.py`、`transfer_secondary.py`、`evaluator.py`：实际独立执行、迁移与汇总脚本。
- `frozen_manifest.json`：确切实现提交与文件指纹。
- `sealed-report.json.gz`：原始完整结果（所有批次、逐episode评分、失败、成本、准入及次要评价），不含模型权重或原始预测数组。
- `verify_evidence.py`、`SHA256SUMS`：无需运行模型即可重建数据指纹，核对归档报告、可见目标计数、10分拒绝惩罚和预注册门槛结论。

### 快速离线核对（不运行模型）

在本目录使用 Python 3.12：

```sh
sha256sum -c SHA256SUMS
python3.12 -B verify_evidence.py
```

### 完整重新执行（约数分钟）

从当前仓库根目录运行，确保本机已有冻结提交，Linux标准库 Python 3.12.x。将脚本复制到独立临时目录，避免在当前分支改写归档。

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" 6f7986eeefed54e68cdc8a76e22908b4acbc33ad
mkdir "$tmp/run"
cp experiments/learned-representation/{protocol.json,secondary_protocol.json,corpus.py,binding.py,scoring.py,worker.py,transfer_secondary.py,evaluator.py,frozen_manifest.json} "$tmp/run/"
cd "$tmp/run"
python3.12 -B corpus.py
python3.12 -B evaluator.py \
  --repo "$tmp/source" \
  --head 6f7986eeefed54e68cdc8a76e22908b4acbc33ad \
  --out "$tmp/reproduced-report.json"
```

完整执行核对源码树洁净、语料和脚本指纹、相同数据/模型配置；每批另存检查点。重新执行应复核质量、样本数和拒绝判定，不要求 CPU/wall 或包含运行成本的JSON字节完全重现。历史归档用原始SHA校验；不得以运行时间变化替换负面结果。

## GitHub 同源码树远端复验

历史原始执行使用本地提交 `6f7986eeefed54e68cdc8a76e22908b4acbc33ad`；GitHub 发布该源码的提交为 `bde610b2c51d6ff1dd20125a3f72cecb49d17704`，二者源码树为同一 `e20461a172259b01ebcfbbe5e1bc48b5a32d5d06`，但提交身份及历史父节点不应混同。仅持有远端提交时，**不能把远端 commit 冒充原始本地历史执行**。可用独立入口 `same_tree_replay.py` 核对远端确切 commit、tree 和洁净状态，再调用原始冻结评价器；该适配仅替换不得满足的本地 commit ancestry 检查，每批前后重新核对确切身份；固定语料、模型配置、预测、评分和资源规则均不变。中间 native 报告保留原始冻结引用 ID，最终外层报告明确记录实际远端执行 commit、tree、旧冻结 ID 和 native 报告 SHA。原始历史报告和 manifest 不修改。

在含远端提交的仓库根目录执行（先正常获取远端仓库）：

```sh
repo="$(pwd)"
tmp="$(mktemp -d)"
git worktree add --detach "$tmp/source" bde610b2c51d6ff1dd20125a3f72cecb49d17704
mkdir "$tmp/run"
cp experiments/learned-representation/{protocol.json,secondary_protocol.json,corpus.py,binding.py,scoring.py,worker.py,transfer_secondary.py,evaluator.py,frozen_manifest.json,same_tree_replay.py} "$tmp/run/"
cd "$tmp/run"
python3.12 -B same_tree_replay.py --repo "$tmp/source" --check-only
python3.12 -B corpus.py
python3.12 -B same_tree_replay.py \
  --repo "$tmp/source" \
  --out "$tmp/reproduced-same-tree-report.json"
```

`--check-only` 不训练和评估模型。运行结果是**同源码树的新复跑**，不是历史原始执行；原始 SHA 校验与快速离线复验仍针对归档结果。复跑可单独检查输出目录中的 native 报告、每批检查点和执行身份记录。

## 下一步研究边界

该实验只支持独立数值观察、知识关系统计和冻结预测读出，不验证直接图推理、因果世界预测或通用能力生成。优先调查表示坍缩、与朴素基线的实际差距、小样本高维读出不稳定；继续研发须使用另行冻结的新机制与新数据，不把此轮揭盲数据重新作为验证集。

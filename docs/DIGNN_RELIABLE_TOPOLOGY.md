# DIGNN: bank 审核的拓扑引导文本注意力

新增 `dignn_fusion: reliable_attention`。原 `attention/mean/topology/text`
模式及其检查点结构不变。此模式需重新训练，不能直接加载旧模式检查点。
新模式默认 `dignn_text_mode: mean`：不构建 topic，直接对节点文本做跨注意力。
这里 `mean` 只描述保留的文本回退读出，并不表示新的跨注意力使用均匀权重。

这是一种结合 RADAR 与 TGA-CMF 思想的监督学习扩展，不是两篇模型的复现，
也不是 RADAR 的测试时自适应。RADAR 的 bank 检索与低预测熵筛选提供参考，
TGA-CMF 的 Graph → Text 方向提供跨分支证据选择。

## 模型计算

1. 保留当前 `StanceStructureProbe`，输出 `topology_graph = zG`。
2. 独立拓扑分类头预测 `pG = softmax(CG(zG))`，计算归一化预测熵
   `uG = -sum(pG * log(pG)) / log(C)`。熵用于筛选，交叉熵用于训练。
3. 在冻结的训练集实例 bank 中，按拓扑表示余弦相似度检索。
   排除同一事件，只保留相似度不低于阈值的 top-k 参考。
4. 参考权重为 `softmax(similarity / temperature - beta * entropy)`。
   加权得到参考类别分布 `r` 和拓扑锚点 `a`。
5. bank 模式的门控同时要求：自身低熵、参考数达到下限、参考综合分布低熵、
   自身与参考的 argmax 类别一致。无有效参考时关闭门控。所有门控/检索均停止梯度。
6. 默认 Query 来自当前 `zG`。可选锚点修正为 `(1-rho)*zG + rho*a`，
   默认 `rho=0`；修改 Query 不会改变审核当前 `zG` 的条件。
7. 当前配置直接使用节点文本表示 `[N,H]` 作 K/V，包含源帖和回复。
   按事件进行分段 softmax，事件之间不交互，也不按最大节点数补齐 batch。
   文本回退读出仍为源帖表示与全图节点均值的 MLP。
   可选 topics 模式兼容源帖和话题 token，但当前三份新配置均不启用它。
8. 计算单头缩放点积注意力，得到 `context`，执行
   `zT_new = zT + gate * MLP([zT,context])`。
   最终表示为 `MLP([zT_new,gate*zG])`，沿用 DIGNN 分类器。
   门控关闭时，文本残差和拓扑直连都严格为零，没有未门控的拓扑捷径。

这里的文本回退路径是新模型中的 `classifier(fuse([zT,0]))`，不是旧模型的
`dignn_fusion: text` 检查点。当前 mean 文本分支只从节点特征编码。
若手动切回 topics，则该分支自身会使用传播边和 stance，此时门控仅限制新增通道。

## 损失

`L = L_final + wG*CE(y,pG) + wT*CE(y,pT) + wB*CE(r,pG) + L_existing`。

- `L_final` 仍由 EINTrainer 调用 `classification_loss`，验证损失仅包含该主任务项。
- 三个辅助交叉熵在模型 `auxiliary_loss()` 中加入，避免 trainer 的 class_weights
  分支绕过辅助监督。现有主任务 class_weights 不会自动应用于这三项辅助损失。
- bank 软目标停止梯度；仅在参考足够可靠且参考 argmax 与训练真标签一致时使用。
  自身尚不确信的拓扑可以接受该监督，但不能因此提前指导文本。
- 预热期间保留拓扑、文本独立 CE 和原话题损失，关闭文本引导与 bank CE。
- 没有增加强制预测熵最小化，也没有增加锚点对齐损失。

## bank 生命周期与数据边界

`EINTrainer.train_epoch` 在优化结束后调用 `refresh_training_bank(train_loader)`：

- 临时切换 eval/no_grad，用当前编码器重新扫描训练集。
- 仅纳入拓扑预测正确且低熵的训练事件。新快照清空旧项，容量内去重，超过容量
  时按本次训练 loader 的遍历顺序 FIFO 淘汰；它不是类均衡 bank。
- 当前模型编码所有入库表示，避免多年/多轮旧表示无限积累。下一训练轮读上一轮
  的快照，因此仍可能有一轮内的表示漂移；验证使用当轮结束后刷新的 bank。
- 预热 W 轮时，零起始 epoch `W-1` 结束后首次构建 bank，epoch `W` 开始引导。
  W=0 时第一轮训练起初为空，第一轮结束后构建。
- 刷新恢复模型 train 状态和 PyTorch CPU/CUDA 全局 RNG。默认 loader 无显式独立
  generator、无随机数据增强；如自行更换这些设置，应另外控制其随机状态。
- forward 不入库；验证/测试不刷新、不更新参数、不使用标签决定注意力。
  测试标签仅在得到预测后用于报告指标。
- bank 张量、ID、计数、写入位置和 epoch 随 `state_dict` 保存。单独加载选定
  检查点即可推理，不需要重读训练集。
- 不支持跨检查点参数平均：不同 bank 的槽位不能按元素平均，配置会明确报错。
- 每个事件的原始节点特征、多重集边端点特征、关系及根特征生成无标签指纹，
  用于跨 batch/epoch 自身排除。该指纹对节点/边排列不变；文本只用于识别重复
  事件，不进入相似度、拓扑分类头或置信度计算。完全相同的观测、或这些多重集
  无法区分的事件会被保守地视为重复项。

每轮额外进行一次训练集编码。probe 响应可复用已有 LRU 缓存，但文本编码和
CPU 指纹仍有成本。bank 存储为 O(M*(H+C))，检索为 O(B*M*H)。
节点级注意力在投影后只需要 O(N*H) 的打分和聚合，不构建 N×N 矩阵，
也不构建 `[B,max_nodes,H]` 补齐张量。

## 配置和运行

新增 Pheme、Weibo、DRWeibo 三份 `*_DIGNN_ReliableTopology_word2vec.yaml`，
继承各自现有 DIGNN 数据划分、特征、probe 与优化超参数，将文本改为节点模式，使用独立结果目录。
以下初始值尚未通过真实数据调参：

```yaml
dignn_fusion: reliable_attention
dignn_text_mode: mean
dignn_reliable_gate: bank
dignn_bank_capacity: 1024
dignn_bank_topk: 8
dignn_bank_min_refs: 2
dignn_bank_warmup_epochs: 5
dignn_topology_entropy_threshold: 0.5
dignn_bank_entropy_threshold: 0.5
dignn_bank_min_similarity: 0.5
dignn_bank_temperature: 0.2
dignn_bank_entropy_weight: 1.0
dignn_bank_anchor_mix: 0.0
dignn_topology_ce_weight: 0.5
dignn_text_ce_weight: 0.5
dignn_bank_ce_weight: 0.1
```

```bash
python main.py --config_filename configs/EIN/Weibo_DIGNN_ReliableTopology_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Pheme_DIGNN_ReliableTopology_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/DRWeibo_DIGNN_ReliableTopology_word2vec.yaml --seed 0
```

`--device cpu` 或 `--device cuda:0` 可覆盖配置设备。

消融可设 `dignn_reliable_gate: none/entropy/bank`，保持所有辅助 CE 权重相同，
分别比较无审核、只审核自身熵、加 bank 审核。预热在三种模式下均生效。
若要彻底取消 bank 的训练作用，还需设置 `dignn_bank_ce_weight: 0`，
并保持 `dignn_bank_anchor_mix: 0`。原 `dignn_fusion: attention` 是旧融合基线。

## 诊断与验证

模型 `get_diagnostics()` 暴露拓扑熵、gate、参考数、参考熵、bank 大小、
注意力与 gate×attention、三项辅助 CE、bank 监督比例。

EINTrainer 的训练/验证 TensorBoard 和测试返回指标包含：

- `dignn_gate_rate`：通过率。
- `dignn_topology_accuracy`：拓扑独立分类准确率。
- `dignn_topology_gated_accuracy`：通过样本的拓扑准确率；无人通过时省略。
- `dignn_guidance_accuracy_gain`：当前预测准确率减去同模型关闭引导的回退准确率。
- `dignn_guidance_gated_accuracy_gain`：仅在通过样本上计算上述差值；无人通过时省略。

这些准确率/收益按样本数聚合，而不是对 batch 的条件准确率直接平均。
回退比较共享当前模型参数，不等价于重新训练一个文本基线，也不是因果证明。
低熵和近邻一致只是可靠性代理，需在验证集选择阈值，并检查类别覆盖和通过率。

```bash
python -X utf8 -m unittest discover -s tests -p "test_dignn*.py" -v
```

新增测试覆盖空 bank、预测冲突、参考分歧、相似度不足、自身排除、FIFO 去重、
预热、门控关闭时的输出与梯度隔离、话题 mask、独立头与跨注意力反向传播、
不确定拓扑接受 bank CE、检查点恢复、推理标签无关性、节点置换、三份配置的
实际 trainer 更新与 bank 刷新。真实多种子性能和 CUDA 仍需在训练环境评估。

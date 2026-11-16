# StanceClusterGAT：立场引导的文本聚簇与结构注意力

## 研究动机与边界

一条讨论包含两个互补问题：**讨论内容如何形成相容或冲突的群体，以及这些
关系如何分布在传播结构中**。据此，模型保留文本属性与拓扑两个分支。

- 文本分支利用已有 LLM 父子 stance，学习事件内的软分簇；support 提供
  拉近/同簇约束，deny 提供有间隔的排斥/异簇约束，再聚合簇内文本、交互簇间信息。
- 拓扑分支以不含文本的结构属性初始化节点，通过带立场偏置的 GAT 编码传播结构。
  在内容注意力分数相同的条件下，support 获得更高权重，deny 获得更低权重。
- 两个分支在事件级别注意力融合，预测真假标签。

默认分支的 support/deny 都相对于**直接父帖**，不是相对于源帖的全局阵营。
默认不采用“反对的反对等于支持”的转换；可选阵营 pooling 监督使用预处理阶段
按 XOR 计算的根相对 `node_state`，仅把它当作弱标签。LLM 标签是有噪声的观测，使用软约束，
不以 hard cannot-link 强制每对节点都满足约束。support 不代表真实，deny 也不代表
不重要；降低 deny 注意力是本次用户指定的平滑先验，需要通过消融检验。

这是一个新实现，尚未完成真实数据的多种子性能评估，不声称优于已有 DIGNN，
也不声称软簇一定具有人工命名的语义。两个分支共享 stance，不能描述为统计独立。

## 模型流程

```mermaid
flowchart TD
    X[节点 Word2Vec] --> H[节点文本 MLP]
    S[父子 stance] --> C[事件内立场引导软聚簇]
    H --> C
    C --> P[按分配权重聚合簇内文本]
    P --> A[源帖锚点与簇之间的多头注意力]
    A --> T[源帖条件化的簇注意力读出]
    E[父子回复图] --> F[8 维纯结构节点属性]
    F --> G[带立场偏置的多层 GAT]
    S --> G
    G --> R[根节点与全图均值读出]
    T --> V[双分支注意力融合]
    R --> V
    V --> Y[真假分类]
```

实现集中于 `model/StanceClusterGAT.py`，内部有中文说明；不依赖 DIGNN 的
编码器，也不修改 DIGNN 的现有模型或配置。训练复用 EINTrainer、数据划分和
ResGCNTreeDataset 缓存。输入格式为：

| 字段 | 含义 |
| --- | --- |
| `x [N,200]` | 源帖、评论的文本向量 |
| `directed_edge_index [2,E]` | 父帖 → 回复帖 |
| `directed_edge_stance [E]` | 0=support，1=deny，-1=unknown |
| `batch [N]` | 各节点所属事件，按事件连续存放 |
| `root_index [B]` | 可选，全局源帖下标；缺省为每个事件的首节点 |
| `node_state [N]` | 仅开启阵营 pooling 训练监督时需要：0=根相对支持，1=反对，-1=未知 |
| `node_state_mask [N]` | 可选 bool，有效弱标签掩码；根节点始终排除 |
| `y [B]` | 仅损失函数读取的真假标签 |

旧缓存只有 `edge_index/edge_stance` 时，两者严格配对，再按根恢复方向。
拒绝跨事件边、有向环、多父节点、重复边已知标签冲突。支持单节点、无边事件以及
有向森林中的孤立节点；未知深度和未知 stance 不伪造为已知关系。

## 文本属性分支

### 1. 两个空间的不同职责

节点原始文本经过 MLP 得到 `h_v`，用于最终簇内内容聚合；额外线性投影并
L2 归一化得到 `z_v`，用于聚簇与距离约束：

```text
h_v = TextMLP(x_v)
z_v = normalize(W_metric h_v)
d(u,v) = 1 - z_u · z_v                  # 范围 [0,2]
```

把 stance 约束放在任务相关的投影空间，不要求所有语义表达都变成支持/反对的
同一个坐标。该空间确实参与分簇，不是只计算一个与预测脱节的辅助损失。

### 2. 推理时也执行的软分簇

每个事件使用 `min(scgat_clusters, 节点数)` 个槽位。源帖和所有评论均参与分配，
所以源帖-评论边也参与约束。槽位用源帖表示和全事件文本均值进行条件化初始化。
随后迭代更新：

```text
semantic_logits[v,k] = cosine(z_v, slot_k) / temperature
message[v,k] = mean_support_neighbors S[u,k] - mean_deny_neighbors S[u,k]
S[v,:] = softmax(semantic_logits[v,:] + assignment_strength * message[v,:])
```

初始化 `S` 使用纯文本分数；每轮基于上一轮的 `S` 计算消息。邻居约束对一对
父子节点双向施加，但不赋予父帖新的反向立场。两种关系分别平均，未知边不参与。
中间轮次用簇内加权 `z` 更新槽位 GRU。每行 `S` 和为 1，未知文本/立场不会
使节点被删除。该过程在训练和推理时都执行，无跨事件近邻、词表或记忆库。

### 3. 簇内聚合与簇间注意力

```text
mass_k = sum_v S[v,k]
cluster_k = sum_v S[v,k] h_v / max(mass_k, eps)
tokens = [独立源帖 h_root, cluster_1 + mass_feature_1, ...]
tokens = MultiheadAttention + residual + LayerNorm + FFN
```

质量特征为 `log(1+mass)` 和 `mass/N`。源帖已参与分簇，但还保留独立锚点，
避免小源帖信号被大量评论平均稀释。读出用源帖和每簇的拼接、绝对差、逐元素乘积
计算相关性，再对簇注意力加权。小簇可获得高权重，不按质量硬裁剪。

簇间交互采用内容注意力，**本版不再次构造 stance 主题传播图**；stance 的作用
集中于分簇约束和分配修正，与旧 DIGNN topics 的“先纯语义分簇，再主题图传播”不同。

### 4. 辅助损失

```text
L_metric_support = mean(d(u,v))
L_metric_deny = mean(relu(margin - d(u,v))²)
p_same(u,v) = sum_k S[u,k] S[v,k]
L_assignment_support = mean(-log(p_same))
L_assignment_deny = mean(-log(1-p_same))
```

每个事件先分别平均 support/deny，再平均存在的关系类型，最后跨事件平均。
未知关系不进入这两个损失；达到间隔的 deny 不再被无限推远。聚簇概率另行约束，
确保“表示距离远”能落实到“更倾向不同簇”。

小权重的 `L_diversity` 惩罚非空槽位分配列的重复性，用簇质量乘积加权，
不要求各簇一样大或强制分满 K 个簇。单节点的三种辅助损失均为零。

### 5. 可选根相对阵营 pooling 弱监督（v1）

三份 YAML 均新增以下参数，默认关闭；不写这些参数也保持原行为：

```yaml
scgat_camp_pool_supervision: false
scgat_camp_pool_weight: 0.1
```

开启方式：把 `scgat_camp_pool_supervision` 改为 `true`。建议另存实验配置并修改
`result_name`，例如 `stance_cluster_gat_pheme_camp_pool_v1_batchsize128`，避免覆盖基线。
本版只添加 pooling 损失，不额外引入节点 CE、阵营质量约束或修改分类读出。

保留原有 K 个槽位，使用最终分簇概率 S 对文本 h 求簇均值 c；新预测头根据
`[h_root, c, abs(h_root-c), h_root*c]` 预测每个槽位的支持/反对概率 Q：

```text
Q[k,:] = softmax(CampHead(root_cluster_relation[k]))
P[node,:] = S[node,:] @ Q             # 两列固定为 support、deny
v[node] = normalize(stop_gradient(x[node]))
pred_pool[camp] = sum_valid P[node,camp] * v[node] / sum_valid P[node,camp]
target_pool[camp] = mean(v[node] where node_state[node] == camp and valid)
L_camp_pool = mean_present_camps ||pred_pool - target_pool||²
L_total = L_original + scgat_camp_pool_weight * mean_valid_events L_camp_pool
```

该路径使监督梯度经过 S 回到真实分簇，而不只是训练独立节点预测头。两个 pooling
使用同一有效评论集合，值均为固定、L2 归一化的输入文本，避免可训练的两侧表示
共同缩小来降低损失。使用平方欧氏距离（维度求和），使输入维数不直接缩放损失。
该方法仍存在均值相同但分组不同的不可辨识性，不保证逐节点恢复 XOR 标签。

- 根节点不参与监督集合，但保留原有根参与分簇及根条件化；未知 `-1` 或 mask=false
  的节点不参与任何一侧的监督 pooling。
- 只平均事件中有标签的阵营；无有效评论的事件跳过，整个 batch 都无标签则返回
  可反传的零损失。单阵营事件不强制产生另一阵营，其约束可能较弱。
- 仅训练且权重>0、fusion 不为 `topology` 时读取弱标签；训练缺少 `node_state`
  显式报错，不静默把全部节点当支持。验证/推理不读取该字段，也不计算监督目标。
- `scgat_text_stance: false` 仅控制原父子边约束，此新监督有独立开关。完整去除
  stance 作用还需保持 `scgat_camp_pool_supervision: false`。
- 关闭时不实例化新头，不增加 state_dict 项，不消耗额外随机数、不读取弱标签；
  原模型计算路径及旧检查点严格加载保持兼容。开启时新增头，需要相应的新检查点；
  若从旧检查点热启动，可用 `strict=False` 并核对 missing keys 仅为 `camp_supervisor.*`。
- 数据加载器的旧 `comment.get('state', 0)` 会把缺失 state 默认成支持，模型无法从
  已缓存的零值恢复缺失信息。启用前需确认源 JSON state 完整；缺失标签应编码为
  `-1` 或通过 `node_state_mask` 排除。本改动不修改共享数据加载器及旧缓存。

训练日志增加 `scgat_camp_pool_loss` 和 `scgat_camp_label_coverage`（事件等权的
有效评论比例；验证时无监督目标，记录为零）。`scgat_log_details: true` 时
`get_diagnostics()['camp_assignment']` 暴露 `[N,2]` 概率，包含根节点的预测值，
但统计评论阵营时应排除根。`encode_views()` 同时提供可微的概率及损失。

## 拓扑分支与 GAT

`structural_features()` 生成以下 8 维节点属性，可在该函数内替换：

1. 是否源帖；
2. `log(1+入度)`；
3. `log(1+出度)`；
4. `log(1+根深度)`，未知深度填 0 并另设标志；
5. 根深度是否已知；
6. 是否叶节点；
7. 是否孤立节点；
8. `log(1+事件节点数)`。

这些量不读取文本、stance、用户状态或真假标签。随后映射到隐藏维度，
通过 GAT 更新。每条传播边产生父→子和子→父两条消息，并显式加入自环；
两个方向与自环使用不同方向参数，避免丢失父子角色。

```text
base_score(j→i) = LeakyReLU(a_src · Wh_j + a_dst · Wh_i + direction_bias)
score(j→i) = base_score(j→i) + beta * sign(stance)
sign = +1(support), -1(deny), 0(unknown/self)
alpha(j→i) = softmax_over_incoming_neighbors(score(j→i))
```

softmax 对每个接收节点、每个 head 的入边分别归一化。当内容分数及方向相同时，
support/deny 的权重比为 `exp(2*beta)`。不同内容分数时排序可能改变；实现是
**偏置先验，不是所有 support 必定高于所有 deny 的硬排序**。deny 边不删除，
残差和最终全节点均值读出也保留节点自身信息。

GAT 后拼接根表示和全事件节点均值，经 MLP 得到拓扑事件表示。两路表示按
`[topology, text]` 的顺序学习融合权重，再做线性分类。

## 配置、运行及消融

三份配置均明确设为 `device: cuda`，CUDA 不可用时现有入口会报错，不静默回退。
初始超参数尚未调优；固定数据划分和选择规则后，应只用验证集调参。

```bash
python main.py --config_filename configs/EIN/DRWeibo_StanceClusterGAT_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_StanceClusterGAT_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Pheme_StanceClusterGAT_word2vec.yaml --seed 0
```

可添加 `--device cuda:1` 选择显卡。省略 `--seed` 沿用入口的 0–4 五种子流程。
新的 `result_name` 与 DIGNN 不同，避免混写已有结果。无需重新生成 LLM stance。

总训练目标：

```text
L = L_classification + 0.1 L_metric + 0.05 L_assignment + 0.01 L_diversity
```

验证阶段只计算分类损失，默认选择最小 `val_loss` 的检查点；物理损失恒为零。
指标仍沿用 EINTrainer，其中现有 AUC 按硬预测标签计算，此实现没有改变该统计口径。

| 消融问题 | 配置改动 |
| --- | --- |
| 文本侧 stance 是否有用 | `scgat_text_stance: false`，关闭分配消息及两种 stance 边损失 |
| 推理时的分配修正是否有用 | `scgat_assignment_strength: 0`，保留训练约束 |
| 节点表示距离约束是否有用 | `scgat_metric_weight: 0` |
| 同簇概率约束是否有用 | `scgat_assignment_weight: 0` |
| 簇间交互是否有用 | `scgat_cluster_attention_layers: 0`，仍保留最终注意力读出 |
| 结构注意力的立场先验是否有用 | `scgat_stance_bias: 0` |
| 是否需要两个分支 | `scgat_fusion: text` 或 `topology`；后者禁用文本辅助损失 |
| 可学习融合是否有用 | `scgat_fusion: mean` |

上述单分支消融只改变预测/损失路径，两分支目前仍都会计算，不能直接当作该单分支
独立实现的速度基准。关闭文本 stance 也不意味着消除拓扑分支的 stance。
移除全部 stance 作用需同时设置 `scgat_text_stance: false` 和 `scgat_stance_bias: 0`。

## 后续修改入口与诊断

| 想修改的部分 | 文件内位置 |
| --- | --- |
| 拓扑初始节点属性 | `structural_features` 和 `topology_input` 输入维度 |
| support/deny 权重先验 | `StanceBiasedGAT.forward` |
| 聚簇时邻居如何引导 | `StanceClusterEncoder.assignment_messages` |
| 拉近/推远与同簇约束 | `StanceClusterEncoder.pair_losses` |
| 簇间注意力 | `ClusterInteraction` |
| 两分支融合 | `StanceClusterGAT.forward` |

`encode_views(data)` 返回可微的两路表示、结构属性、节点软分配、簇质量、
簇读出权重与逐层 GAT 权重。适合自行做可视化或添加损失。

`get_diagnostics()` 返回 detached 摘要；`scgat_log_details: true` 时增加节点分配
和完整逐边注意力。训练器向 TensorBoard 记录 `scgat_*` 损失、有效簇数量、
已知立场比例和两路融合权重。注意力描述信息聚合权重，不等同于因果解释。

聚簇和注意力均在单个事件内计算；不构造 N×N 文本相似度矩阵。簇间注意力
是 K 规模，GAT 使用稀疏边。当前事件循环包含边筛选和 CPU 输入校验，仍可能
限制 GPU 吞吐，不以“稀疏实现”直接推断训练速度。

```bash
python -X utf8 -m unittest discover -s tests -p 'test_stance_cluster_gat.py' -v
```

测试涵盖分批不变性、节点置换、根参与分簇、未知立场、旧缓存配对、结构侧文本
隔离、support/deny 梯度方向、注意力先验、反向传播、检查点往返和三份配置的
真实训练器单步更新。CUDA 测试仅在设备可用时执行；功能测试不替代真实性能实验。

"""立场引导聚簇与结构注意力双分支模型（StanceClusterGAT）。

建模动机：同一事件中，局部支持关系提供“可以聚合”的证据，反对关系
提供“应保留差异”的证据。文本分支据此组织讨论簇；拓扑分支从结构位置
出发，用带立场先验的 GAT 编码传播模式，最后融合两个事件级表示。

阅读/修改顺序：
1. read_event_graph：只做输入校验和旧缓存兼容，不读取真假标签/用户状态。
2. structural_features：拓扑分支的 8 维初始节点属性，可在此替换结构描述。
3. StanceBiasedGAT：修改 support/deny 如何影响邻居注意力。
4. StanceClusterEncoder：修改距离约束、软聚簇、簇间注意力及文本读出。
5. StanceClusterGAT：两路融合、辅助损失和现有 EINTrainer 接口。

约定：stance=0 支持，1 反对，-1 未知，均相对于直接父帖。
默认不把反对的反对转换为支持；可选 camp pooling 监督使用已有 XOR node_state 弱标签。
两个分支共享 stance，因此不声称统计独立。
这是新的可检验建模假设，并非已验证优于 DIGNN 的模型。
"""

from collections import deque
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import softmax as segment_softmax


def _positive_int(args, name, default):
    value = getattr(args, name, default)
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative(args, name, default):
    value = float(getattr(args, name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def read_event_graph(data, in_feats):
    """返回 x、父→子边、对齐的 stance、batch、roots、sizes、depth。

    新缓存优先用 directed_edge_index/directed_edge_stance。
    旧缓存必须把 edge_stance 与原 edge_index 配对，不能直接套在另一组边上。
    仅接受传播森林；跨事件边、多父节点、环和重复边标签冲突均显式报错。
    未知立场可以使用，但不会被当成 support；未知根深度用 -1 表示。
    """
    x = data.x.float()
    if x.ndim != 2 or x.size(0) == 0 or x.size(1) != in_feats:
        raise ValueError("Expected nonempty x with shape [N, in_feats]")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Node text features must be finite")
    n = x.size(0)
    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(n, dtype=torch.long, device=x.device)
    if (batch.shape != (n,) or batch.dtype != torch.long or batch.device != x.device
            or int(batch[0]) != 0 or bool((batch[1:] < batch[:-1]).any())):
        raise ValueError("batch must be sorted long [N], starting at zero, on x.device")
    sizes = torch.bincount(batch)
    if bool((sizes == 0).any()):
        raise ValueError("Empty events are unsupported")
    roots = getattr(data, "root_index", None)
    if roots is None:
        roots = getattr(data, "rootindex", None)
    roots = sizes.cumsum(0) - sizes if roots is None else torch.as_tensor(roots, device=x.device).reshape(-1)
    if (roots.dtype != torch.long or roots.numel() != sizes.numel()
            or bool(((roots < 0) | (roots >= n)).any())
            or not torch.equal(batch[roots], torch.arange(sizes.numel(), device=x.device))):
        raise ValueError("Each event needs one globally indexed root")

    edges = getattr(data, "directed_edge_index", None)
    directed = edges is not None
    stance = getattr(data, "directed_edge_stance", None) if directed else None
    if stance is None and getattr(data, "edge_stance", None) is not None:
        edges, stance, directed = data.edge_index, data.edge_stance, False
    elif not directed and getattr(data, "directed_edge_stance", None) is not None:
        raise ValueError("directed_edge_stance needs its matching directed_edge_index")
    if edges is None:
        edges = data.edge_index
    if (edges is None or edges.ndim != 2 or edges.size(0) != 2
            or edges.dtype != torch.long or edges.device != x.device):
        raise ValueError("Expected long edges [2,E] on x.device")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= n):
        raise ValueError("Edge endpoint outside graph")
    if bool((batch[edges[0]] != batch[edges[1]]).any()):
        raise ValueError("Edges cannot connect different events")
    if stance is None:
        stance = edges.new_full((edges.size(1),), -1)
    if (stance.dtype != torch.long or stance.shape != (edges.size(1),)
            or stance.device != x.device or not bool(((stance >= -1) & (stance <= 1)).all())):
        raise ValueError("Aligned edge stances must be long [E]: -1, 0 or 1")

    # CPU 上一次遍历即可校验森林及计算深度，避免按深度逐层同步 GPU。
    # 合并重复边时保留已知标签，拒绝 support/deny 冲突，不增加新的传播边。
    pairs = {}
    for (u, v), label in zip(edges.detach().cpu().t().tolist(), stance.detach().cpu().tolist()):
        if u == v:
            continue
        pair = (u, v) if directed else (min(u, v), max(u, v))
        previous = pairs.get(pair, -1)
        if previous >= 0 and label >= 0 and previous != label:
            raise ValueError("Duplicate edge has conflicting stance labels")
        pairs[pair] = max(previous, label)
    neighbors = [[] for _ in range(n)]
    incoming = [0] * n
    for u, v in pairs:
        neighbors[u].append(v)
        incoming[v] += 1
        if not directed:
            neighbors[v].append(u)
    root_ids = roots.detach().cpu().tolist()
    if directed:
        if max(incoming) > 1 or any(incoming[root] for root in root_ids):
            raise ValueError("Expected parent-to-child forest with root indegree zero")
        queue = deque(i for i in range(n) if incoming[i] == 0)
        remaining, visited = incoming[:], 0
        while queue:
            u = queue.popleft()
            visited += 1
            for v in neighbors[u]:
                remaining[v] -= 1
                if remaining[v] == 0:
                    queue.append(v)
        if visited != n:
            raise ValueError("Propagation forest cannot contain cycles")
    depths = [-1] * n
    queue = deque(root_ids)
    for root in root_ids:
        depths[root] = 0
    while queue:
        u = queue.popleft()
        for v in neighbors[u]:
            if depths[v] < 0:
                depths[v] = depths[u] + 1
                queue.append(v)
    if not directed:
        oriented, incoming = {}, [0] * n
        for (u, v), label in pairs.items():
            if min(depths[u], depths[v]) < 0 or abs(depths[u] - depths[v]) != 1:
                raise ValueError("Cannot orient legacy graph: provide a rooted forest")
            u, v = (u, v) if depths[u] < depths[v] else (v, u)
            incoming[v] += 1
            oriented[u, v] = label
        if max(incoming) > 1:
            raise ValueError("Legacy graph has multiple parents")
        pairs = oriented
    ordered = sorted(pairs)
    edges = torch.tensor(ordered, device=x.device, dtype=torch.long).reshape(-1, 2).t().contiguous()
    stance = torch.tensor([pairs[pair] for pair in ordered], device=x.device, dtype=torch.long)
    depth = torch.tensor(depths, device=x.device, dtype=torch.long)
    return x, edges, stance, batch, roots, sizes, depth


def structural_features(edges, batch, roots, sizes, depth, dtype):
    """拓扑初始属性 [N,8]；不读文本、真假标签、用户状态或 stance。

    顺序：根标记、log(1+入度)、log(1+出度)、log(1+根深度)、
    根深度是否已知、叶节点标记、孤立节点标记、log(1+事件节点数)。
    度和深度先 log1p，缓和大讨论树的数值范围；深度不是时间戳。
    若要改为结构探针/位置编码，可替换此函数和 topology_input 第一层维度。
    """
    n = batch.numel()
    incoming = torch.bincount(edges[1], minlength=n).to(dtype)
    outgoing = torch.bincount(edges[0], minlength=n).to(dtype)
    root_flag = torch.zeros(n, device=batch.device, dtype=dtype)
    root_flag[roots] = 1
    return torch.stack((root_flag, incoming.log1p(), outgoing.log1p(),
                        depth.clamp_min(0).to(dtype).log1p(), (depth >= 0).to(dtype),
                        (outgoing == 0).to(dtype), ((incoming + outgoing) == 0).to(dtype),
                        sizes[batch].to(dtype).log1p()), dim=-1)


class StanceBiasedGAT(nn.Module):
    """标准加性多头 GAT 分数 + 固定立场偏置；按接收节点做 softmax。

    score(j→i) = LeakyReLU(a_src Wh_j + a_dst Wh_i + direction_bias)
                 + beta * sign(stance)
    sign = +1(support), -1(deny), 0(unknown/self)。

    beta=0 是无立场偏置消融。相同内容分数下 support 权重一定更大；
    不强制任意 support 边都超过任意 deny 边，内容证据仍可改变排序。
    这只是平滑先验，不表示 deny 不重要或 support 意味着真实。
    """

    def __init__(self, hidden_dim, heads, dropout, bias):
        super().__init__()
        self.heads, self.width = heads, hidden_dim // heads
        self.project = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_source = nn.Parameter(torch.empty(heads, self.width))
        self.attn_target = nn.Parameter(torch.empty(heads, self.width))
        self.direction_bias = nn.Parameter(torch.zeros(3, heads))
        # 0=父→子，1=子→父，2=自环；反向消息保留原边关系标签，
        # 但不把它解释为“父帖对孩子的立场”，方向由不同的参数区分。
        self.direction_value = nn.Parameter(torch.zeros(3, heads, self.width))
        self.register_buffer("stance_bias", torch.tensor(float(bias)))
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn_source)
        nn.init.xavier_uniform_(self.attn_target)

    def forward(self, hidden, edges, stance):
        n, e = hidden.size(0), edges.size(1)
        node_ids = torch.arange(n, device=hidden.device)
        # 加入双向消息，使父节点能够汇聚孩子；自环使单节点事件也有有效归一化。
        source = torch.cat((edges[0], edges[1], node_ids))
        target = torch.cat((edges[1], edges[0], node_ids))
        direction = torch.cat((edges.new_zeros(e), edges.new_ones(e), edges.new_full((n,), 2)))
        relation = torch.cat((stance, stance, stance.new_full((n,), -1)))
        projected = self.project(hidden).reshape(n, self.heads, self.width)
        scores = ((projected[source] * self.attn_source).sum(-1)
                  + (projected[target] * self.attn_target).sum(-1)
                  + self.direction_bias[direction])
        sign = (relation == 0).to(hidden.dtype) - (relation == 1).to(hidden.dtype)
        scores = F.leaky_relu(scores, 0.2) + self.stance_bias * sign[:, None]
        attention = segment_softmax(scores, target, num_nodes=n)
        messages = projected[source] + self.direction_value[direction]
        aggregated = hidden.new_zeros(n, self.heads, self.width).index_add(
            0, target, self.dropout(attention)[..., None] * messages)
        updated = self.norm(hidden + self.dropout(F.gelu(self.output(aggregated.flatten(1)))))
        return updated, dict(edge_index=torch.stack((source, target)),
                             relation=relation, direction=direction, attention=attention)


class ClusterInteraction(nn.Module):
    """仅在一个事件的“源帖锚点 + K 个簇”上做注意力，无跨样本交互。"""

    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * hidden_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        sequence = tokens.unsqueeze(0)
        updated, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        tokens = self.norm1(tokens + self.dropout(updated.squeeze(0)))
        return self.norm2(tokens + self.dropout(self.ffn(tokens)))


class StanceClusterEncoder(nn.Module):
    """文本编码 → 可选文本 GAT → 立场约束软聚簇 → 簇内文本聚合 → 簇间注意力。

    源帖参与分组，让源帖-评论边也受约束；额外保留独立源帖锚点用于读出。
    K 是容量，不是固定主题名称，不强制每个簇一样大，也不强制每簇非空。
    每个事件单独计算，使用 min(K, 节点数) 个槽位，无 N×N 稠密图。
    """

    def __init__(self, in_feats, hidden_dim, dropout, args):
        super().__init__()
        self.clusters = _positive_int(args, "scgat_clusters", 4)
        if self.clusters < 2:
            raise ValueError("scgat_clusters must be >=2 to separate deny-linked nodes")
        self.steps = _positive_int(args, "scgat_cluster_steps", 3)
        self.temperature = _nonnegative(args, "scgat_temperature", 0.5)
        if self.temperature == 0:
            raise ValueError("scgat_temperature must be positive")
        self.strength = _nonnegative(args, "scgat_assignment_strength", 1.0)
        self.margin = _nonnegative(args, "scgat_deny_margin", 1.0)
        if not 0 < self.margin <= 2:
            raise ValueError("scgat_deny_margin must be in (0,2] for cosine distance")
        self.use_stance = bool(getattr(args, "scgat_text_stance", True))
        heads = _positive_int(args, "scgat_heads", 4)
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by scgat_heads")
        self.encoder = nn.Sequential(nn.Linear(in_feats, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.metric = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.slots = nn.Parameter(torch.randn(self.clusters, hidden_dim) * 0.2)
        self.condition = nn.Linear(2 * hidden_dim, hidden_dim)
        self.slot_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.mass_projection = nn.Linear(2, hidden_dim)
        blocks = getattr(args, "scgat_cluster_attention_layers", 1)
        if isinstance(blocks, bool) or int(blocks) != blocks or blocks < 0:
            raise ValueError("scgat_cluster_attention_layers must be a nonnegative integer")
        self.interactions = nn.ModuleList([
            ClusterInteraction(hidden_dim, heads, dropout) for _ in range(int(blocks))])
        self.relevance = nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.readout = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        # 默认关闭以兼容旧配置；关闭或零层时不增加参数、不消耗初始化 RNG。
        enabled = getattr(args, "scgat_text_gat_enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("scgat_text_gat_enabled must be a boolean")
        layers = getattr(args, "scgat_text_gat_layers", 1)
        if isinstance(layers, bool) or int(layers) != layers or layers < 0:
            raise ValueError("scgat_text_gat_layers must be a nonnegative integer")
        self.text_gat_layers = nn.ModuleList([
            StanceBiasedGAT(hidden_dim, heads, dropout, bias=0.0)
            for _ in range(int(layers) if enabled else 0)])

    @staticmethod
    def assignment_messages(assignment, edges, stance):
        """让 support 邻居倾向相同簇，deny 邻居倾向不同簇；未知边不参与。

        双向使用的是同一对节点的相容/排斥约束，不推导根相对正负状态。
        两种关系分别平均，防止大量 support 数量直接淹没少量 deny。
        """

        #假设有两个簇，某个 support 邻居的分布是：[0.9, 0.1]。意味着邻居主要属于簇 0。既然希望当前节点和它同簇，就给当前节点的簇 0 更多正向支持：
        #support_message = [+0.9, +0.1]，当这个消息加到当前节点的分簇得分上时，簇 0 相对于簇 1 的优势就会增大。
        #如果一个 deny 邻居的分布也是：[0.9, 0.1]。既然希望当前节点与它不同簇，就应该主要压低当前节点属于簇 0 的得分：
        #deny_message = [-0.9, -0.1]，也就是说，对方越可能属于哪个簇，就越抑制当前节点选择那个簇。
        #但是如果有三个及以上的簇，这只是在排斥邻居所在的簇，并不能单独决定当前节点应该进入哪个其他簇。
        output = torch.zeros_like(assignment)
        for kind, sign in ((0, 1.0), (1, -1.0)):
            parent, child = edges[:, stance == kind]
            source, target = torch.cat((parent, child)), torch.cat((child, parent))
            summed = torch.zeros_like(assignment).index_add(0, target, assignment[source])
            degree = torch.bincount(target, minlength=assignment.size(0)).to(assignment.dtype)
            output = output + sign * summed / degree.clamp_min(1)[:, None]
        return output

    def pair_losses(self, unit, assignment, edges, stance):
        """两种局部约束：表征距离 + 同簇概率；每种关系先平均，避免数量偏置。

        d=1-cos(z_u,z_v)∈[0,2]。support 最小化 d，deny 只惩罚 d<margin。
        p_same=<S_u,S_v>，support 最小化 -log(p_same)，deny 最小化
        -log(1-p_same)。后者直接约束实际分簇，避免只拉开一个旁路投影空间。
        不使用真假标签，不采跨事件负样本，不推导“deny 的 deny 是 support”。
        """
        #unit：节点的单位化表征，形状通常是 [节点数 N, 表征维度 D]。
        #assignment：每个节点的簇分配概率，形状通常是 [N, 簇数 K]。
        #edges：两个节点索引数组 (parent, child)，对应每条边的起点和终点。
        #stance：每条边的立场标签，形状通常是 [边数 E]；代码中 0 表示 support，1 表示 deny
        
        zero = unit.sum() * 0.0 + assignment.sum() * 0.0
        if not self.use_stance:
            return zero, zero
        parent, child = edges 
        #已经做了正交化，就是计算父子节点之间的余弦距离，范围在 [0, 2] 之间。
        distance = (1 - (unit[parent] * unit[child]).sum(-1)).clamp(0, 2)
        #边连接的两个节点的簇分配概率的点积，表示它们属于同一簇的概率。共E条边。
        same = (assignment[parent] * assignment[child]).sum(-1).clamp(1e-6, 1 - 1e-6)
        #平局距离损失，分簇概率损失
        metric_terms, assignment_terms = [], []
        #依次处理支持和反对关系
        for kind in (0, 1):
            mask = stance == kind
            if bool(mask.any()):
                #kind为支持时拉近，deny时推远；deny的情形下，margin是一个阈值，只有当距离小于margin时才会使用relu产生大于0的惩罚
                metric_terms.append(distance[mask].mean() if kind == 0 else
                                    F.relu(self.margin - distance[mask]).square().mean())
                assignment_terms.append(-same[mask].log().mean() if kind == 0 else
                                        -torch.log1p(-same[mask]).mean())
        return (torch.stack(metric_terms).mean() if metric_terms else zero,
                torch.stack(assignment_terms).mean() if assignment_terms else zero)

    def forward(self, x, edges, stance, batch, roots, sizes, regularize=False):
        hidden = self.encoder(x)
        # 仅用传播邻域更新文本，不加立场偏置；后续度量、分簇和读出共用更新结果。
        for layer in self.text_gat_layers:
            hidden, _ = layer(hidden, edges, stance)
        units = F.normalize(self.metric(hidden), dim=-1, eps=1e-8)
        graphs, assignments, masses, masks, readout_weights, event_losses = [], [], [], [], [], []
        offset = 0
        for event, (size, root_id) in enumerate(zip(sizes.detach().cpu().tolist(), roots.detach().cpu().tolist())):
            h, unit = hidden[offset:offset + size], units[offset:offset + size]
            root, k = root_id - offset, min(self.clusters, size)
            select = batch[edges[0]] == event
            local_edges, local_stance = edges[:, select] - offset, stance[select]
            slots = self.slots[:k] + self.condition(torch.cat((h[root], h.mean(0))))
            assignment = (unit @ F.normalize(slots, dim=-1).t() / self.temperature).softmax(-1)
            # 每轮先用邻居分配修正 logits，再用加权文本更新事件内槽位。
            # 该步骤在推理时也执行，所以新样本的 stance 能直接改变分簇。
            for step in range(self.steps):
                logits = unit @ F.normalize(slots, dim=-1).t() / self.temperature
                if self.use_stance:
                    logits = logits + self.strength * self.assignment_messages(assignment, local_edges, local_stance)
                assignment = logits.softmax(-1)
                mass = assignment.sum(0)
                if step + 1 < self.steps:
                    centroid = assignment.t() @ unit / mass.clamp_min(1e-8)[:, None]
                    slots = self.slot_update(centroid, slots)
            # 聚合的是节点文本 h，不是将 stance 标签作为文本值拼接。
            clusters = assignment.t() @ h / mass.clamp_min(1e-8)[:, None]
            statistics = torch.stack((mass.log1p(), mass / size), dim=-1)
            tokens = torch.cat((h[root:root + 1], clusters + self.mass_projection(statistics)), dim=0)
            for block in self.interactions:
                tokens = block(tokens)
            anchor = tokens[:1].expand(k, -1)
            relation = torch.cat((anchor, tokens[1:], (anchor - tokens[1:]).abs(), anchor * tokens[1:]), dim=-1)
            weights = self.relevance(relation).squeeze(-1).softmax(0)
            pooled = (weights[:, None] * tokens[1:]).sum(0)
            graphs.append(self.readout(torch.cat((tokens[0], pooled))))
            assignments.append(F.pad(assignment, (0, self.clusters - k)))
            masses.append(F.pad(mass, (0, self.clusters - k)))
            masks.append(torch.arange(self.clusters, device=x.device) < k)
            readout_weights.append(F.pad(weights, (0, self.clusters - k)))
            zero = h.sum() * 0.0
            metric_loss, assignment_loss = self.pair_losses(unit, assignment, local_edges, local_stance) if regularize else (zero, zero)
            # 抑制非空槽位的重复分配，不要求簇大小均匀；单节点不加此约束。
            diversity = zero
            if regularize and k > 1:
                profile = F.normalize(assignment, dim=0, eps=1e-8)
                overlap = (profile.t() @ profile).square()
                pair_mass = mass[:, None] * mass[None, :] / (size * size)
                diversity = (overlap * pair_mass).triu(diagonal=1).sum()
            event_losses.append(torch.stack((metric_loss, assignment_loss, diversity)))
            offset += size
        losses = torch.stack(event_losses).mean(0)  # 每个事件等权，避免大图主导辅助目标。
        return dict(text_graph=torch.stack(graphs), text_nodes=hidden, metric_nodes=units,
                    cluster_assignment=torch.cat(assignments), cluster_mass=torch.stack(masses),
                    cluster_mask=torch.stack(masks), cluster_readout_attention=torch.stack(readout_weights),
                    metric_loss=losses[0], assignment_loss=losses[1], diversity_loss=losses[2])


class RootStancePoolSupervisor(nn.Module):
    """把现有软簇映射到根相对阵营；只增加 pooling 辅助损失，不改变分类读出。

    P(node,camp) = S(node,slot) @ P(slot,camp)。监督梯度经过 S 回到实际分簇。
    pooling 值采用固定、L2 归一化的输入文本，避免通过共同缩小可训练表示降低损失。
    node_state 仅在训练计算目标时读取：0=support，1=deny，-1=unknown。
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.camp_head = nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU(),
                                       nn.Linear(hidden_dim, 2))

    @staticmethod
    def pooling_loss(probability, values, labels, valid):
        """同一有效评论集上的软 pooling 与弱标签硬 pooling；只平均存在的阵营。

        values 必须来自固定特征；此处再次 detach，保证两侧都不通过 pooling 值逃避约束。
        """
        values = values.detach()
        terms = []
        for camp in (0, 1):
            selected = valid & (labels == camp)
            if bool(selected.any()):
                weights = probability[valid, camp]
                predicted = (weights[:, None] * values[valid]).sum(0) / weights.sum().clamp_min(1e-8)
                target = values[selected].mean(0)
                # 平方欧氏距离，不按输入维度再除，避免 word2vec/E5 维数改变损失尺度。
                terms.append((predicted - target).square().sum())
        return torch.stack(terms).mean() if terms else probability.sum() * 0.0

    def forward(self, x, views, batch, roots, sizes, labels=None, label_mask=None):
        probabilities, event_losses, coverages = [], [], []
        values = F.normalize(x.detach(), dim=-1, eps=1e-8)
        hidden, assignment = views['text_nodes'], views['cluster_assignment']
        if labels is not None:
            if (labels.dtype != torch.long or labels.shape != (x.size(0),)
                    or labels.device != x.device or not bool(((labels >= -1) & (labels <= 1)).all())):
                raise ValueError('camp pooling requires node_state long [N] in {-1, 0, 1} on x.device')
            if label_mask is not None and (label_mask.dtype != torch.bool
                    or label_mask.shape != labels.shape or label_mask.device != x.device):
                raise ValueError('node_state_mask must be bool [N] on x.device')
        for event, root in enumerate(roots):
            nodes = batch == event
            h, s = hidden[nodes], assignment[nodes][:, views['cluster_mask'][event]]
            clusters = s.t() @ h / s.sum(0).clamp_min(1e-8)[:, None]
            anchor = hidden[root].expand_as(clusters)
            relation = torch.cat((anchor, clusters, (anchor - clusters).abs(), anchor * clusters), dim=-1)
            slot_camps = self.camp_head(relation).softmax(-1)
            probability = s @ slot_camps
            probabilities.append(probability)
            if labels is not None:
                valid = (labels >= 0) & nodes
                valid[roots] = False
                if label_mask is not None:
                    valid = valid & label_mask
                local_valid = valid[nodes]
                coverages.append(local_valid.sum().to(x.dtype) / (sizes[event] - 1).clamp_min(1))
                # 无有效评论的事件不稀释其他事件的监督强度。
                if bool(local_valid.any()):
                    event_losses.append(self.pooling_loss(probability, values[nodes], labels[nodes], local_valid))
        probability = torch.cat(probabilities)
        return dict(camp_assignment=probability,
                    camp_pool_loss=torch.stack(event_losses).mean() if event_losses else probability.sum() * 0.0,
                    camp_label_coverage=torch.stack(coverages).mean() if coverages else x.new_zeros(()))


class StanceClusterGAT(nn.Module):
    """双分支事件分类器；接口与 EINTrainer 相容，可选阵营 pooling 监督，无物理损失。"""

    def __init__(self, in_feats, hidden_dim=64, num_classes=2, args=None):
        super().__init__()
        self.args = args
        self.in_feats, self.hidden_dim = int(in_feats), int(hidden_dim)
        self.max_hop = _positive_int(args, "max_hop", 1)
        heads = _positive_int(args, "scgat_heads", 4)
        layers = _positive_int(args, "scgat_topology_layers", 2)
        dropout = _nonnegative(args, "dropout", 0.3)
        if min(self.in_feats, self.hidden_dim, num_classes) < 1 or self.hidden_dim % heads:
            raise ValueError("Positive dimensions required; hidden_dim must be divisible by scgat_heads")
        if dropout >= 1:
            raise ValueError("dropout must be <1")
        bias = _nonnegative(args, "scgat_stance_bias", 1.0)
        self.fusion = str(getattr(args, "scgat_fusion", "attention")).lower()
        if self.fusion not in {"attention", "mean", "text", "topology"}:
            raise ValueError("scgat_fusion must be attention, mean, text or topology")
        self.log_details = bool(getattr(args, "scgat_log_details", False))
        self.loss_weights = {name: _nonnegative(args, "scgat_" + name + "_weight", default)
                             for name, default in (("metric", 0.1), ("assignment", 0.05), ("diversity", 0.01))}
        self.text_branch = StanceClusterEncoder(self.in_feats, self.hidden_dim, dropout, args)
        self.topology_input = nn.Sequential(nn.Linear(8, self.hidden_dim), nn.GELU(), nn.LayerNorm(self.hidden_dim))
        self.topology_layers = nn.ModuleList([
            StanceBiasedGAT(self.hidden_dim, heads, dropout, bias) for _ in range(layers)])
        self.topology_readout = nn.Sequential(nn.Linear(2 * self.hidden_dim, self.hidden_dim), nn.GELU(), nn.LayerNorm(self.hidden_dim))
        self.view_score = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh(), nn.Linear(self.hidden_dim, 1))
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
        self._auxiliary, self._diagnostics = None, {}
        # 在所有原模块初始化之后创建；关闭时不增加参数、不消耗 RNG、不读取 node_state。
        self.camp_pool_enabled = getattr(args, 'scgat_camp_pool_supervision', False)
        if not isinstance(self.camp_pool_enabled, bool):
            raise ValueError('scgat_camp_pool_supervision must be a boolean')
        if self.camp_pool_enabled:
            self.camp_pool_weight = _nonnegative(args, 'scgat_camp_pool_weight', 0.1)
            self.camp_supervisor = RootStancePoolSupervisor(self.hidden_dim)

    def encode_views(self, data):
        x, edges, stance, batch, roots, sizes, depth = read_event_graph(data, self.in_feats)
        attributes = structural_features(edges, batch, roots, sizes, depth, x.dtype)
        topology = self.topology_input(attributes)
        layer_attention = []
        for layer in self.topology_layers:
            topology, details = layer(topology, edges, stance)
            layer_attention.append(details)
        topology_graph = self.topology_readout(torch.cat((topology[roots], global_mean_pool(topology, batch)), dim=-1))
        regularize = self.training and self.fusion != "topology" and any(self.loss_weights.values())
        text_views = self.text_branch(x, edges, stance, batch, roots, sizes, regularize)
        if self.camp_pool_enabled:
            supervise = self.training and self.fusion != 'topology' and self.camp_pool_weight > 0
            labels = getattr(data, 'node_state', None) if supervise else None
            if supervise and labels is None:
                raise ValueError('scgat_camp_pool_supervision requires data.node_state during training')
            text_views.update(self.camp_supervisor(x, text_views, batch, roots, sizes, labels,
                              getattr(data, 'node_state_mask', None) if supervise else None))
        return dict(topology_graph=topology_graph, topology_nodes=topology,
                    structural_features=attributes, topology_attention=layer_attention,
                    edge_index=edges, edge_stance=stance, batch=batch, roots=roots, **text_views)

    def forward(self, data):
        self._auxiliary, self._diagnostics = None, {}
        views = self.encode_views(data)
        stacked = torch.stack((views["topology_graph"], views["text_graph"]), dim=1)
        if self.fusion == "attention":
            weights = self.view_score(stacked).squeeze(-1).softmax(-1)
        else:
            fixed = {"mean": (0.5, 0.5), "topology": (1.0, 0.0), "text": (0.0, 1.0)}[self.fusion]
            weights = stacked.new_tensor(fixed).expand(stacked.size(0), -1)
        representation = (stacked * weights[..., None]).sum(1)
        output = F.log_softmax(self.classifier(representation), dim=-1)
        if self.training:
            self._auxiliary = sum(self.loss_weights[name] * views[name + "_loss"] for name in self.loss_weights)
            if self.camp_pool_enabled:
                self._auxiliary = self._auxiliary + self.camp_pool_weight * views['camp_pool_loss']
        fraction = views["cluster_mass"] / views["cluster_mass"].sum(-1, keepdim=True).clamp_min(1)
        known = views["edge_stance"] >= 0
        self._diagnostics = {name + "_loss": views[name + "_loss"].detach() for name in self.loss_weights}
        self._diagnostics.update(view_attention=weights.detach(),
                                 cluster_effective_count=torch.exp(-(fraction * fraction.clamp_min(1e-8).log()).sum(-1)).detach(),
                                 stance_coverage=(known.float().mean() if known.numel() else output.new_zeros(())).detach())
        if self.camp_pool_enabled:
            self._diagnostics.update(camp_pool_loss=views['camp_pool_loss'].detach(),
                                     camp_label_coverage=views['camp_label_coverage'].detach())
            if self.log_details:
                self._diagnostics['camp_assignment'] = views['camp_assignment'].detach()
        if self.log_details:
            for key in ("cluster_assignment", "cluster_mass", "cluster_mask", "cluster_readout_attention"):
                self._diagnostics[key] = views[key].detach()
            # 注意力先于 dropout；每个接收节点、每个 head 的权重和均为 1。
            self._diagnostics["topology_attention"] = [
                {key: value.detach() for key, value in details.items()} for details in views["topology_attention"]]
        dummy = output.new_zeros(output.size(0), self.max_hop, 1)
        return output, dummy, dummy, dummy

    def classification_loss(self, output, target):
        return F.nll_loss(output, target.reshape(-1).long())

    def auxiliary_loss(self):
        if not self.training or self._auxiliary is None:
            return self.classifier.weight.new_zeros(())
        return self._auxiliary

    def physics_loss(self, U, S, D, true_state):
        return self.classifier.weight.new_zeros(())

    def compute_loss(self, data):
        return self.classification_loss(self(data)[0], data.y) + self.auxiliary_loss()

    def get_diagnostics(self):
        return dict(self._diagnostics)

    def init_optimizer(self, args=None):
        args = self.args if args is None else args
        return torch.optim.Adam(self.parameters(), lr=float(getattr(args, "lr", 0.0003)),
                                weight_decay=float(getattr(args, "weight_decay", 0.003)))

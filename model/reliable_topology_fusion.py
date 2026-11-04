"""Training-reference reliability gates for asymmetric graph-to-text attention.

This is a supervised adaptation of RADAR's retrieval idea, not test-time
adaptation. Forward never mutates the bank and never reads evaluation labels.
"""
import hashlib
import math

import torch
from torch import nn
import torch.nn.functional as F


def event_fingerprints(views):
    """Label-free, permutation-invariant content IDs for self-match exclusion.

    Raw text is used ONLY for identity, never for similarity or confidence.
    Identical observed events are conservatively treated as the same reference.
    """
    x = views['x'].detach().float().cpu().contiguous().numpy()
    batch = views['batch'].detach().cpu().tolist()
    edges = views['edge_index'].detach().cpu().t().tolist()
    stance = views['edge_stance'].detach().cpu().tolist()
    roots = views['roots'].detach().cpu().tolist()
    nodes = [hashlib.sha256(row.tobytes()).digest() for row in x]
    groups = [[] for _ in roots]
    links = [[] for _ in roots]
    for index, event in enumerate(batch):
        groups[event].append(nodes[index])
    for (parent, child), relation in zip(edges, stance):
        links[batch[parent]].append(nodes[parent] + nodes[child] + bytes([relation + 1]))
    ids = []
    for event, root in enumerate(roots):
        digest = hashlib.sha256()
        digest.update(nodes[root])
        digest.update(len(groups[event]).to_bytes(8, 'little'))
        for node in sorted(groups[event]):
            digest.update(node)
        for link in sorted(links[event]):
            digest.update(link)
        ids.append(int.from_bytes(digest.digest()[:8], 'little') & ((1 << 63) - 1))
    return torch.tensor(ids, dtype=torch.long, device=views['x'].device)


class ReliableTopologyFusion(nn.Module):
    def __init__(self, hidden_dim, num_classes, args):
        super().__init__()
        if num_classes < 2:
            raise ValueError('Reliable topology fusion requires at least two classes')
        self.num_classes = num_classes
        self.gate_mode = str(getattr(args, 'dignn_reliable_gate', 'bank')).lower()
        if self.gate_mode not in {'none', 'entropy', 'bank'}:
            raise ValueError('dignn_reliable_gate must be none, entropy or bank')
        self.capacity = int(getattr(args, 'dignn_bank_capacity', 1024))
        self.topk = int(getattr(args, 'dignn_bank_topk', 8))
        self.min_refs = int(getattr(args, 'dignn_bank_min_refs', 2))
        self.warmup_epochs = int(getattr(args, 'dignn_bank_warmup_epochs', 5))
        self.entropy_threshold = float(getattr(args, 'dignn_topology_entropy_threshold', 0.5))
        self.reference_threshold = float(getattr(args, 'dignn_bank_entropy_threshold', 0.5))
        self.min_similarity = float(getattr(args, 'dignn_bank_min_similarity', 0.5))
        self.temperature = float(getattr(args, 'dignn_bank_temperature', 0.2))
        self.entropy_weight = float(getattr(args, 'dignn_bank_entropy_weight', 1.0))
        self.anchor_mix = float(getattr(args, 'dignn_bank_anchor_mix', 0.0))
        self.weights = {
            'topology_ce': float(getattr(args, 'dignn_topology_ce_weight', 0.5)),
            'text_ce': float(getattr(args, 'dignn_text_ce_weight', 0.5)),
            'bank_ce': float(getattr(args, 'dignn_bank_ce_weight', 0.1)),
        }
        finite = [self.entropy_threshold, self.reference_threshold, self.min_similarity,
                  self.temperature, self.entropy_weight, self.anchor_mix, *self.weights.values()]
        if (not all(math.isfinite(value) for value in finite)
                or not 1 <= self.min_refs <= self.topk <= self.capacity
                or self.warmup_epochs < 0 or self.temperature <= 0
                or not 0 <= self.entropy_threshold <= 1
                or not 0 <= self.reference_threshold <= 1
                or not -1 <= self.min_similarity <= 1
                or not 0 <= self.anchor_mix <= 1
                or self.entropy_weight < 0 or min(self.weights.values()) < 0):
            raise ValueError('Invalid reliable topology/bank configuration')
        if self.gate_mode != 'bank' and self.anchor_mix != 0:
            raise ValueError('Anchor mixing requires the bank gate')
        if getattr(args, 'checkpoint_average_metrics', None):
            raise ValueError('Reliable topology banks cannot be checkpoint-averaged; use one selected checkpoint')

        self.topology_head = nn.Linear(hidden_dim, num_classes)
        self.text_head = nn.Linear(hidden_dim, num_classes)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                    nn.Linear(hidden_dim, hidden_dim))
        self.fuse = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                 nn.LayerNorm(hidden_dim))
        self.register_buffer('bank_vectors', torch.zeros(self.capacity, hidden_dim))
        self.register_buffer('bank_probabilities', torch.zeros(self.capacity, num_classes))
        self.register_buffer('bank_ids', torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer('bank_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('bank_cursor', torch.zeros((), dtype=torch.long))
        self.register_buffer('epoch', torch.zeros((), dtype=torch.long))

    def entropy(self, probability):
        return -(probability * probability.clamp_min(1e-8).log()).sum(-1) / math.log(self.num_classes)

    def set_epoch(self, epoch):
        self.epoch.fill_(max(0, int(epoch)))

    @torch.no_grad()
    def clear_bank(self):
        self.bank_vectors.zero_()
        self.bank_probabilities.zero_()
        self.bank_ids.fill_(-1)
        self.bank_count.zero_()
        self.bank_cursor.zero_()

    @torch.no_grad()
    def enqueue(self, vectors, probabilities, ids, target):
        """Called only by explicit training-set refresh, never by forward."""
        reliable = ((self.entropy(probabilities) < self.entropy_threshold)
                    & (probabilities.argmax(-1) == target.reshape(-1)))
        for index in reliable.nonzero(as_tuple=True)[0].tolist():
            existing = (self.bank_ids == ids[index]).nonzero(as_tuple=True)[0]
            slot = int(existing[0]) if existing.numel() else int(self.bank_cursor)
            self.bank_vectors[slot].copy_(vectors[index])
            self.bank_probabilities[slot].copy_(probabilities[index])
            self.bank_ids[slot].copy_(ids[index])
            if not existing.numel():
                self.bank_cursor.fill_((slot + 1) % self.capacity)
                self.bank_count.fill_(min(self.capacity, int(self.bank_count) + 1))

    @torch.no_grad()
    def retrieve(self, topology, ids):
        count = int(self.bank_count)
        batch = topology.size(0)
        distribution = topology.new_full((batch, self.num_classes), 1 / self.num_classes)
        anchor = torch.zeros_like(topology)
        valid = torch.zeros(batch, dtype=torch.bool, device=topology.device)
        reference_count = torch.zeros(batch, dtype=torch.long, device=topology.device)
        if not count:
            return distribution, anchor, valid, reference_count
        similarities = F.normalize(topology, dim=-1) @ F.normalize(self.bank_vectors[:count], dim=-1).t()
        eligible = (ids[:, None] != self.bank_ids[None, :count]) & (similarities >= self.min_similarity)
        similarities = similarities.masked_fill(~eligible, -torch.inf)
        scores, indices = similarities.topk(min(self.topk, count), dim=-1)
        selected = torch.isfinite(scores)
        reference_count = selected.sum(-1)
        bank_p = self.bank_probabilities[indices]
        logits = scores / self.temperature - self.entropy_weight * self.entropy(bank_p)
        # Empty neighborhoods get exactly zero weights, not NaNs or fake refs.
        logits = logits.masked_fill(~selected, -1e9)
        weight = logits.softmax(-1) * selected.to(logits.dtype)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        retrieved = (weight[..., None] * bank_p).sum(1)
        distribution = torch.where((reference_count > 0)[:, None], retrieved, distribution)
        anchor = (weight[..., None] * self.bank_vectors[indices]).sum(1)
        valid = (reference_count >= self.min_refs) & (self.entropy(distribution) < self.reference_threshold)
        return distribution, anchor, valid, reference_count

    def forward(self, topology, text, tokens, mask, ids, target=None, node_batch=None):
        topology_logits = self.topology_head(topology)
        text_logits = self.text_head(text)
        probability = topology_logits.softmax(-1)
        reference, anchor, reference_valid, reference_count = self.retrieve(topology.detach(), ids)
        with torch.no_grad():
            entropy = self.entropy(probability.detach())
            gate = entropy < self.entropy_threshold
            if self.gate_mode == 'bank':
                gate = gate & reference_valid & (probability.argmax(-1) == reference.argmax(-1))
            elif self.gate_mode == 'none':
                gate = torch.ones_like(gate)
            if int(self.epoch) < self.warmup_epochs:
                gate = torch.zeros_like(gate)
        query_input = topology
        if self.anchor_mix:
            query_input = (1 - self.anchor_mix) * topology + self.anchor_mix * anchor
        query, keys, values = self.query(query_input), self.key(tokens), self.value(tokens)
        if node_batch is None:
            score = torch.einsum('bd,bnd->bn', query, keys) / math.sqrt(text.size(-1))
            attention = score.masked_fill(~mask, -torch.inf).softmax(-1)
            context = torch.einsum('bn,bnd->bd', attention, values)
            effective_attention = gate[:, None] * attention
        else:
            # Segmented softmax over actual nodes: no [B,max_nodes,H] padding
            # and no cross-event attention, even for highly unequal graph sizes.
            score = (query[node_batch] * keys).sum(-1) / math.sqrt(text.size(-1))
            maximum = score.new_full((text.size(0),), -torch.inf).scatter_reduce(
                0, node_batch, score, reduce='amax', include_self=True)
            weight = (score - maximum[node_batch]).exp()
            denominator = score.new_zeros(text.size(0)).index_add(0, node_batch, weight)
            attention = weight / denominator[node_batch].clamp_min(1e-8)
            context = torch.zeros_like(text).index_add(0, node_batch, attention[:, None] * values)
            effective_attention = gate[node_batch] * attention
        strength = gate.to(text.dtype)[:, None]
        updated_text = text + strength * self.update(torch.cat((text, context), dim=-1))
        # No ungated topology bypass to the final classifier.
        fused = self.fuse(torch.cat((updated_text, strength * topology), dim=-1))
        loss = fused.sum() * 0.0
        diagnostics = {
            'topology_entropy': entropy, 'topology_gate': gate.detach(),
            'topology_prediction': probability.detach().argmax(-1),
            'bank_reference_count': reference_count, 'bank_reference_entropy': self.entropy(reference),
            'bank_size': self.bank_count.detach().clone(),
            'topology_text_attention': attention.detach(),
            'topology_text_effective_attention': effective_attention.detach(),
        }
        if node_batch is not None:
            diagnostics['topology_text_attention_batch'] = node_batch.detach()
        if self.training and target is not None:
            target = target.reshape(-1).long()
            terms = {'topology_ce': F.cross_entropy(topology_logits, target),
                     'text_ce': F.cross_entropy(text_logits, target)}
            # Bank can teach an uncertain query even when its guidance gate is closed.
            valid_target = reference_valid & (reference.argmax(-1) == target)
            if int(self.epoch) < self.warmup_epochs:
                valid_target = torch.zeros_like(valid_target)
            bank_ce = -(reference.detach() * topology_logits.log_softmax(-1)).sum(-1)
            terms['bank_ce'] = (bank_ce * valid_target).sum() / valid_target.sum().clamp_min(1)
            loss = sum(self.weights[name] * value for name, value in terms.items())
            diagnostics.update({name: value.detach() for name, value in terms.items()})
            diagnostics['topology_correct'] = (probability.argmax(-1) == target).detach()
            diagnostics['topology_gated_correct'] = diagnostics['topology_correct'][gate]
            diagnostics['bank_supervision_rate'] = valid_target.float().mean()
        return fused, loss, diagnostics

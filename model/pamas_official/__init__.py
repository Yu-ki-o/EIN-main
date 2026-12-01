"""PAMAS 官方拓扑算法摘录；来源和修改范围见 PROVENANCE.txt。

以下六个函数逐字提取自锁定 commit 的 main.py，不执行上游脚本。
本地适配函数位于本文件底部，以避免上游协调员缓存导致拓扑评估失效。
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.cluster import AgglomerativeClustering

def _weighted_sign_votes(decisions, weights):

    if decisions.size == 0:
        return np.zeros((decisions.shape[1] if decisions.ndim == 2 else 0,), dtype=float), np.zeros((decisions.shape[1] if decisions.ndim == 2 else 0,), dtype=int)
    signed = 2 * decisions - 1  # 0->-1, 1->+1
    s = np.dot(weights, signed)  # (n,)
    pred = (s > 0).astype(int)
    return s, pred

def _agreement_matrix(decisions):

    m, n = decisions.shape
    if m <= 1:
        return np.zeros(m)
    agree = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i+1, m):
            agree_ij = np.mean(decisions[i] == decisions[j]) if n > 0 else 1.0
            agree[i, j] = agree_ij
            agree[j, i] = agree_ij
    avg_agree = (agree.sum(axis=1) - np.diag(agree)) / (m - 1)
    return avg_agree

def prune_similar_agents(leader, val_users, val_labels, min_team_size=2, lambda_red=0.3,
                         red_threshold=0.98, score_threshold=-1e-6, max_prune_per_call=3):

    if len(getattr(leader, 'subordinate_agents', [])) <= min_team_size:
        return 0

    f1_before = validate_leader_structure(
        [leader], val_users, val_labels, base_agents=getattr(leader, 'global_base_agents', None)
    )

    removed = 0
    while len(leader.subordinate_agents) > min_team_size and removed < max_prune_per_call:
        decisions, weights = _collect_decision_matrix_and_weights(leader, val_users)
        m = decisions.shape[0]  # —— 使用“当前”团队规模，避免越界 —— #
        if m <= min_team_size or decisions.size == 0:
            break

        y = np.array([val_labels[u] for u in val_users], dtype=int)

        s, pred_with = _weighted_sign_votes(decisions, weights)
        correct_with = (pred_with == y).astype(int)

        signed = 2 * decisions - 1  # (m,n)
        contrib_list = []
        for i in range(m):
            s_wo = s - weights[i] * signed[i]
            pred_wo = (s_wo > 0).astype(int)
            correct_wo = (pred_wo == y).astype(int)
            contrib = float(np.mean(correct_with - correct_wo))
            contrib_list.append(contrib)
        contrib_arr = np.array(contrib_list, dtype=float)

        red_arr = _agreement_matrix(decisions)  

        score = contrib_arr - lambda_red * red_arr

        candidates = [i for i in range(m) if (red_arr[i] >= red_threshold and score[i] <= score_threshold)]
        if not candidates:
            break
        worst = int(sorted(candidates, key=lambda i: score[i])[0])

        old_subs = leader.subordinate_agents[:]
        old_conf = leader.confidence.copy()

        leader.subordinate_agents = [a for idx, a in enumerate(old_subs) if idx != worst]
        new_conf = {}
        new_idx = 0
        for idx in range(len(old_subs)):
            if idx == worst:
                continue
            new_conf[new_idx] = old_conf.get(idx, 1.0)
            new_idx += 1
        leader.confidence = new_conf

        f1_after = validate_leader_structure(
            [leader], val_users, val_labels, base_agents=getattr(leader, 'global_base_agents', None)
        )

        if f1_after + 1e-9 >= f1_before:
            f1_before = f1_after
            removed += 1
        else:
            # 回滚
            leader.subordinate_agents = old_subs
            leader.confidence = old_conf
            break

    return removed

def widen_leader_agent(leader, all_leaders, val_users, val_labels, init_conf=1.0, max_add_per_call=3, margin_eps=0.05, gamma_div=0.2):

    # 基础检查
    existing = getattr(leader, 'subordinate_agents', [])
    if leader is None or len(val_users) == 0:
        return 0

    # 当前团队的验证表现与样本难度
    dec_mat, w = _collect_decision_matrix_and_weights(leader, val_users)
    y = np.array([val_labels[u] for u in val_users], dtype=int)
    s, pred_with = _weighted_sign_votes(dec_mat, w)
    correct_mask = (pred_with == y)
    hard_mask = (~correct_mask) | (np.abs(s) <= margin_eps)
    if hard_mask.sum() == 0:
        return 0  # 没有难样本就不增员

    # 候选：全局 BaseAgents 中不在当前团队的
    global_pool = getattr(leader, 'global_base_agents', []) or []
    team_set = set(id(a) for a in existing)
    candidates = [a for a in global_pool if id(a) not in team_set]

    if not candidates:
        return 0

    # 预取候选的决策行
    def _candidate_row(agent):
        udm = getattr(agent, 'user_decision_map', {})
        return np.array([udm[u]["Decision"] if u in udm else 1 for u in val_users], dtype=int)

    cand_rows = []
    for ag in candidates:
        try:
            cand_rows.append(_candidate_row(ag))
        except Exception:
            cand_rows.append(np.ones(len(val_users), dtype=int))
    cand_rows = np.array(cand_rows, dtype=int)  # (k, n)

    def _max_similarity_to_team(row):
        if dec_mat.size == 0:
            return 0.0
        sims = [np.mean(row == dec_mat[i]) for i in range(dec_mat.shape[0])]
        return max(sims) if sims else 0.0

    signed_team = 2 * dec_mat - 1  # (m,n)
    s_base = s  # (n,)
    gains = []
    div_pen = []
    for k_idx in range(cand_rows.shape[0]):
        row = cand_rows[k_idx]
        s_new = s_base + init_conf * (2 * row - 1)
        pred_new = (s_new > 0).astype(int)
        new_correct = (pred_new == y).astype(int)
        old_correct = (pred_with == y).astype(int)
        gain = float(np.mean((new_correct - old_correct)[hard_mask]))
        gains.append(gain)
        div_pen.append(_max_similarity_to_team(row))
    gains = np.array(gains)
    div_pen = np.array(div_pen)

    added = 0
    old_subs = leader.subordinate_agents[:]
    old_conf = leader.confidence.copy()
    f1_ref = validate_leader_structure([leader], val_users, val_labels, base_agents=getattr(leader, 'global_base_agents', None))

    selected = set()
    for _ in range(max_add_per_call):
        scores = gains - gamma_div * div_pen

        valid_idx = [i for i in range(len(scores)) if i not in selected and scores[i] > 0]
        if not valid_idx:
            break
        best_i = max(valid_idx, key=lambda i: scores[i])

        new_agent = candidates[best_i]
        leader.subordinate_agents.append(new_agent)

        next_idx = len(leader.subordinate_agents) - 1
        leader.confidence[next_idx] = float(init_conf)

        f1_new = validate_leader_structure([leader], val_users, val_labels, base_agents=getattr(leader, 'global_base_agents', None))
        if f1_new + 1e-9 >= f1_ref:

            f1_ref = f1_new
            added += 1
            selected.add(best_i)

            new_row = cand_rows[best_i:best_i+1, :]
            if dec_mat.size == 0:
                dec_mat = new_row.copy()
            else:
                dec_mat = np.vstack([dec_mat, new_row])
        else:
            leader.subordinate_agents.pop()
            leader.confidence.pop(next_idx, None)

            selected.add(best_i)

    if added == 0:
        leader.subordinate_agents = old_subs
        leader.confidence = old_conf

    return added

def construct_adaptive_teams_with_reuse(
    base_agents, users, labels, n_groups, all_metrics, client=None, min_group_size=2, max_group_size=None,
    layer_idx=1, team_prefix="", tree_records=None, previous_leader_agents=None, global_base_agents=None
):

    from sklearn.cluster import AgglomerativeClustering
    import numpy as np
    if previous_leader_agents is None:
        previous_leader_agents = []

    def match_old_leader(new_members, old_leader_list):
        # 用 agent_id (= name) 复用
        new_set = set(a.agent_id for a in new_members)
        for old_leader in old_leader_list:
            old_set = set(a.agent_id for a in getattr(old_leader, "subordinate_agents", []))
            if new_set == old_set:
                return old_leader
        return None

    def make_team_name(layer_idx, g, parent_name=None):
        if parent_name:
            return f"{parent_name}-L{layer_idx}-G{g}"
        else:
            return f"L{layer_idx}-G{g}"

    n_agents = len(base_agents)
    dec_mat = get_baseagent_decision_matrix(base_agents, users)  # shape = (n_agents, n_users)
    clustering = AgglomerativeClustering(n_clusters=n_groups, linkage='ward')
    group_labels = clustering.fit_predict(dec_mat)
    group_indices = [[] for _ in range(n_groups)]
    for idx, g in enumerate(group_labels):
        group_indices[g].append(idx)

    leader_agents = []
    for g, idx_list in enumerate(group_indices):
        # 选择分组内F1最优的BaseAgent作为“种子”
        best_f1, leader_idx = -1, idx_list[0]
        for i in idx_list:
            y_true = [labels[u] for u in users if u in base_agents[i].memory]
            y_pred = [base_agents[i].memory[u]['decision'] for u in users if u in base_agents[i].memory]
            if y_true:
                f1 = f1_score(y_true, y_pred, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    leader_idx = i
        # 构造团队成员，按顺序可复现
        team_indices = sorted(idx_list)
        agents_in_team = [base_agents[i] for i in team_indices]
        # 扩团队以保证 min_group_size
        candidates = [i for i in range(n_agents) if i not in team_indices]
        while len(agents_in_team) < max(len(idx_list), min_group_size):
            best_cand, max_div = None, -1
            for c in candidates:
                div = np.mean([np.sum(dec_mat[c] != dec_mat[member]) for member in team_indices])
                if div > max_div:
                    max_div = div
                    best_cand = c
            if best_cand is not None:
                agents_in_team.append(base_agents[best_cand])
                team_indices.append(best_cand)
                candidates.remove(best_cand)
            else:
                break
        if max_group_size is not None:
            agents_in_team = agents_in_team[:max_group_size]
            team_indices = team_indices[:max_group_size]
        # 构造唯一 team_name
        parent_name = team_prefix if team_prefix else None
        team_name = make_team_name(layer_idx, g, parent_name)
        # 复用老leader
        old_leader = match_old_leader(agents_in_team, previous_leader_agents)
        if old_leader is not None:
            leader_agents.append(old_leader)
        else:
            leader_agent = LeaderAgent(
                metrics=all_metrics,
                client=client,
                subordinate_agents=agents_in_team,
                agent_name=team_name,
                global_base_agents=global_base_agents    # 不要再加 "Leader-" 前缀！
            )
            # 只用名字，不要任何 uuid/随机 id
            leader_agents.append(leader_agent)
    return leader_agents

def get_baseagent_decision_matrix(base_agents, users):

    decision_matrix = []
    for agent in base_agents:
        row = []
        for u in users:
            if u in agent.memory:
                row.append(agent.memory[u]['decision'])
            else:
                row.append(1)
        decision_matrix.append(row)
    return np.array(decision_matrix)


# 本地适配：协调员始终沿当前拓扑重新投票，不能读取过期的动作缓存。
class LeaderAgent:
    def __init__(self, metrics, client=None, subordinate_agents=None,
                 agent_name=None, global_base_agents=None):
        self.profile = metrics
        self.agent_id = self.agent_name = agent_name
        self.subordinate_agents = list(subordinate_agents or [])
        self.global_base_agents = global_base_agents or []
        self.confidence = {i: 1.0 for i in range(len(self.subordinate_agents))}
        self.memory = {}


def get_agent_decision(agent, user):
    if hasattr(agent, 'subordinate_agents'):
        weights = [agent.confidence[i] for i in range(len(agent.subordinate_agents))]
        if not weights or sum(weights) <= 0:
            raise ValueError('Coordinator has no positive voting weight')
        votes = [get_agent_decision(sub, user) for sub in agent.subordinate_agents]
        return int(np.average(votes, weights=weights) > 0.5)
    # 缺失输出视为错误，不能像上游一样静默填充类别 1。
    return agent.user_decision_map[user]['Decision']


def _collect_decision_matrix_and_weights(leader, users):
    decisions = np.array([[get_agent_decision(sub, u) for u in users]
                          for sub in leader.subordinate_agents], dtype=int)
    weights = np.array([leader.confidence[i]
                        for i in range(len(leader.subordinate_agents))], dtype=float)
    return decisions, weights


def validate_leader_structure(leaders, users, labels, base_agents=None):
    return f1_score([labels[u] for _ in leaders for u in users],
                    [get_agent_decision(a, u) for a in leaders for u in users],
                    zero_division=0)

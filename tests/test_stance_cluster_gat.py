"""行为验证：事件隔离、立场约束方向、GAT 先验、梯度和训练入口。"""

import ast
from collections import defaultdict
import io
import math
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
import yaml

from model.StanceClusterGAT import (StanceClusterGAT, StanceBiasedGAT, read_event_graph,
                                  RootStancePoolSupervisor)


ROOT = Path(__file__).resolve().parents[1]


def graph(n=5, label=0):
    edges = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    return Data(x=torch.randn(n, 4), edge_index=edges.clone(), directed_edge_index=edges,
                directed_edge_stance=(torch.arange(n - 1) % 3) - 1,
                root_index=torch.tensor([0]), y=torch.tensor([label]), user_state=torch.zeros(1, 2, 3))


def model(**options):
    args = dict(dropout=0.0, max_hop=2, scgat_heads=2, base_model='StanceClusterGAT')
    args.update(options)
    return StanceClusterGAT(4, 8, 2, SimpleNamespace(**args))


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class StanceClusterGATTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)

    def test_text_gat_disabled_and_zero_layers_preserve_original_model(self):
        data = graph()
        torch.manual_seed(42)
        original = model().eval()
        for options in ({'scgat_text_gat_enabled': False, 'scgat_text_gat_layers': 2},
                        {'scgat_text_gat_enabled': True, 'scgat_text_gat_layers': 0}):
            torch.manual_seed(42)
            disabled = model(**options).eval()
            self.assertEqual(original.state_dict().keys(), disabled.state_dict().keys())
            for name, value in original.state_dict().items():
                torch.testing.assert_close(value, disabled.state_dict()[name], rtol=0, atol=0)
            torch.testing.assert_close(original(data)[0], disabled(data)[0], rtol=0, atol=0)

    def test_text_gat_uses_edges_without_stance_bias_and_receives_metric_gradient(self):
        network = model(scgat_text_gat_enabled=True, scgat_text_gat_layers=2).train()
        data = graph()
        views = network.encode_views(data)
        changed = data.clone()
        changed.directed_edge_stance.fill_(1)
        torch.testing.assert_close(views['text_nodes'], network.encode_views(changed)['text_nodes'])
        changed.directed_edge_index = torch.empty(2, 0, dtype=torch.long)
        changed.directed_edge_stance = torch.empty(0, dtype=torch.long)
        self.assertFalse(torch.allclose(views['text_nodes'], network.encode_views(changed)['text_nodes']))
        views['metric_loss'].backward()
        for layer in network.text_branch.text_gat_layers:
            grad = layer.project.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(float(grad.abs().sum()), 0)
        network.eval()
        graphs = [data, graph(1), changed]
        expected = torch.cat([network(g)[0] for g in graphs])
        torch.testing.assert_close(network(Batch.from_data_list(graphs))[0], expected)

    def test_text_gat_configuration_validation(self):
        with self.assertRaisesRegex(ValueError, 'scgat_text_gat_enabled'):
            model(scgat_text_gat_enabled='false')
        for layers in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, 'scgat_text_gat_layers'):
                model(scgat_text_gat_layers=layers)

    def test_batch_matches_single_events_with_isolates_and_singletons(self):
        network = model().eval()
        isolated = graph(3)
        isolated.edge_index = isolated.directed_edge_index = torch.empty(2, 0, dtype=torch.long)
        isolated.directed_edge_stance = torch.empty(0, dtype=torch.long)
        graphs = [graph(), graph(1), isolated, graph(2)]
        expected = torch.cat([network(g)[0] for g in graphs])
        result = network(Batch.from_data_list(graphs))
        torch.testing.assert_close(result[0], expected)
        torch.testing.assert_close(result[0].exp().sum(-1), torch.ones(4))
        self.assertEqual(result[1].shape, (4, 2, 1))
        torch.testing.assert_close(network(Batch.from_data_list(graphs[::-1]))[0], expected.flip(0))

    def test_node_and_edge_permutation_preserves_predictions_and_assignments(self):
        network, original = model().eval(), graph(5)
        order = torch.tensor([3, 2, 0, 4, 1])
        inverse = torch.argsort(order)
        permuted = original.clone()
        permuted.x = original.x[order]
        permuted.root_index = inverse[original.root_index]
        permuted.edge_index = inverse[original.edge_index].flip(1)
        permuted.directed_edge_index = inverse[original.directed_edge_index].flip(1)
        permuted.directed_edge_stance = original.directed_edge_stance.flip(0)
        torch.testing.assert_close(network(original)[0], network(permuted)[0])
        a, b = network.encode_views(original), network.encode_views(permuted)
        torch.testing.assert_close(a['cluster_assignment'][order], b['cluster_assignment'])
        torch.testing.assert_close(a['structural_features'][order], b['structural_features'])

    def test_topology_never_reads_text_or_class_labels(self):
        network, data = model().eval(), graph()
        data.x.requires_grad_(True)
        a = network.encode_views(data)
        self.assertIsNone(torch.autograd.grad(a['topology_graph'].sum(), data.x, allow_unused=True)[0])
        changed = data.clone()
        changed.x = data.x * -4
        changed.y = 1 - data.y
        changed.user_state.fill_(999)
        b = network.encode_views(changed)
        torch.testing.assert_close(a['topology_graph'], b['topology_graph'])
        self.assertFalse(torch.allclose(a['text_graph'], b['text_graph']))
        expected = network(data)[0]
        del data.y
        del data.user_state
        torch.testing.assert_close(network(data)[0], expected)

    def test_stance_affects_clustering_at_inference_and_can_be_ablated(self):
        data = graph(4)
        data.directed_edge_stance.fill_(0)
        deny = data.clone()
        deny.directed_edge_stance.fill_(1)
        network = model().eval()
        a, b = network.encode_views(data), network.encode_views(deny)
        self.assertFalse(torch.allclose(a['cluster_assignment'], b['cluster_assignment']))
        self.assertFalse(torch.allclose(a['text_graph'], b['text_graph']))
        self.assertFalse(torch.allclose(a['topology_graph'], b['topology_graph']))
        ablated = model(scgat_text_stance=False).eval()
        a, b = ablated.encode_views(data), ablated.encode_views(deny)
        torch.testing.assert_close(a['cluster_assignment'], b['cluster_assignment'])
        torch.testing.assert_close(a['text_graph'], b['text_graph'])
        ablated.train()
        ablated(data)
        self.assertEqual(float(ablated.get_diagnostics()['metric_loss']), 0)
        self.assertEqual(float(ablated.get_diagnostics()['assignment_loss']), 0)

    def test_assignment_messages_pull_support_and_repel_deny(self):
        branch = model().text_branch
        s = torch.tensor([[0.8, 0.2], [0.9, 0.1], [0.9, 0.1]])
        edges = torch.tensor([[0, 0], [1, 2]])
        message = branch.assignment_messages(s, edges, torch.tensor([0, 1]))
        updated = (s.log() + message).softmax(-1)
        self.assertGreater(float(updated[1, 0]), float(s[1, 0]))
        self.assertLess(float(updated[2, 0]), float(s[2, 0]))
        torch.testing.assert_close(branch.assignment_messages(s, edges, torch.tensor([-1, -1])), torch.zeros_like(s))

    def test_metric_gradient_moves_support_closer_and_deny_apart(self):
        branch = model().text_branch
        edges = torch.tensor([[0], [1]])
        for label in (0, 1):
            raw = torch.tensor([[1.0, 0.0], [0.8, 0.6]], requires_grad=True)
            distance_before = 1 - F.cosine_similarity(raw[:1], raw[1:])
            loss, _ = branch.pair_losses(F.normalize(raw, dim=-1), torch.tensor([[0.7, 0.3], [0.6, 0.4]]), edges, torch.tensor([label]))
            gradient, = torch.autograd.grad(loss, raw)
            updated = raw.detach() - 0.05 * gradient
            distance_after = 1 - F.cosine_similarity(updated[:1], updated[1:])
            if label == 0:
                self.assertLess(float(distance_after), float(distance_before))
            else:
                self.assertGreater(float(distance_after), float(distance_before))
        opposite = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        metric_loss, _ = branch.pair_losses(opposite, torch.eye(2), edges, torch.tensor([1]))
        self.assertEqual(float(metric_loss), 0)  # 达到间隔后停止排斥。

    def test_assignment_loss_prefers_correct_partition_including_root_edges(self):
        branch = model().text_branch
        edges, labels = torch.tensor([[0, 0], [1, 2]]), torch.tensor([0, 1])
        good = torch.tensor([[0.99, 0.01], [0.98, 0.02], [0.01, 0.99]])
        bad = good[[0, 2, 1]]
        unit = F.normalize(torch.randn(3, 8), dim=-1)
        self.assertLess(float(branch.pair_losses(unit, good, edges, labels)[1]),
                        float(branch.pair_losses(unit, bad, edges, labels)[1]))

    def test_gat_prior_orders_matched_neighbors_and_normalizes_by_receiver(self):
        layer = StanceBiasedGAT(8, 2, 0.0, 1.0).eval()
        hidden = torch.ones(4, 8)
        edges, labels = torch.tensor([[0, 0, 0], [1, 2, 3]]), torch.tensor([0, 1, -1])
        _, result = layer(hidden, edges, labels)
        a = result['attention']
        # 3:6 是三个孩子→根的同方向消息，内容分数完全相同。
        self.assertTrue(bool((a[3] > a[5]).all() and (a[5] > a[4]).all()))
        torch.testing.assert_close(a[3] / a[4], torch.full((2,), torch.exp(torch.tensor(2.)).item()))
        summed = torch.zeros(4, 2).index_add(0, result['edge_index'][1], a)
        torch.testing.assert_close(summed, torch.ones(4, 2))
        layer.stance_bias.zero_()
        _, unbiased = layer(hidden, edges, labels)
        torch.testing.assert_close(unbiased['attention'][3], unbiased['attention'][4])

    def test_clusters_conserve_mass_and_include_root_and_handle_small_events(self):
        network = model().eval()
        data = Batch.from_data_list([graph(5), graph(2), graph(1)])
        v = network.encode_views(data)
        torch.testing.assert_close(v['cluster_assignment'].sum(-1), torch.ones(8))
        torch.testing.assert_close(v['cluster_mass'].sum(-1), torch.tensor([5., 2., 1.]))
        torch.testing.assert_close(v['cluster_mask'].sum(-1), torch.tensor([4, 2, 1]))
        self.assertEqual(float(v['cluster_assignment'][-1, 1:].abs().sum()), 0)

    def test_training_gradients_optimizer_and_checkpoint_roundtrip(self):
        network = model(scgat_log_details=True).train()
        data = Batch.from_data_list([graph(6), graph(4, 1), graph(1)])
        optimizer = network.init_optimizer()
        before = network.classifier.weight.detach().clone()
        loss = network.compute_loss(data)
        loss.backward()
        for name, parameter in network.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        for module in (network.text_branch.encoder, network.text_branch.metric,
                       network.text_branch.slot_update, network.text_branch.interactions,
                       network.topology_input, network.topology_layers, network.view_score):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, network.classifier.weight))
        self.assertGreater(float(network.auxiliary_loss().detach()), 0)
        network.eval()
        expected = network(data)[0]
        self.assertEqual(float(network.auxiliary_loss()), 0)
        stream = io.BytesIO()
        torch.save(network.state_dict(), stream)
        stream.seek(0)
        restored = model(scgat_log_details=True).eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(restored(data)[0], expected)
        self.assertFalse(network.get_diagnostics()['cluster_assignment'].requires_grad)

    def test_topology_only_disables_text_auxiliary_losses(self):
        network = model(scgat_fusion='topology').train()
        network(graph())
        self.assertEqual(float(network.auxiliary_loss().detach()), 0)

    def test_legacy_cache_alignment_and_duplicate_conflicts(self):
        network, original = model().eval(), graph()
        legacy = original.clone()
        legacy.edge_index = torch.cat((original.edge_index, original.edge_index.flip(0)), dim=1).flip(1)
        legacy.edge_stance = original.directed_edge_stance.repeat(2).flip(0)
        del legacy.directed_edge_stance
        torch.testing.assert_close(network(original)[0], network(legacy)[0])
        known_index = int((legacy.edge_stance == 0).nonzero()[0])
        legacy.edge_stance[known_index] = 1
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            network(legacy)

    def test_invalid_graphs_fail_and_unknown_stance_has_no_pair_loss(self):
        network, original = model().train(), graph()
        unknown = original.clone()
        unknown.directed_edge_stance.fill_(-1)
        network(unknown)
        for name in ('metric_loss', 'assignment_loss'):
            self.assertEqual(float(network.get_diagnostics()[name]), 0)
        bad = original.clone()
        bad.directed_edge_stance[0] = 3
        with self.assertRaisesRegex(ValueError, 'stances'):
            network(bad)
        cross = Batch.from_data_list([graph(3), graph(3)])
        cross.directed_edge_index[1, 0] = 4
        with self.assertRaisesRegex(ValueError, 'different events'):
            network(cross)
        cycle = graph(3)
        cycle.directed_edge_index = torch.tensor([[1, 2], [2, 1]])
        with self.assertRaisesRegex(ValueError, 'cycles'):
            network(cycle)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable in test environment')
    def test_cuda_forward_backward(self):
        network, data = model().cuda(), Batch.from_data_list([graph(), graph(1)]).cuda()
        loss = network.compute_loss(data)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))


class CampPoolingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(27)

    @staticmethod
    def labeled(n=5):
        data = graph(n)
        data.node_state = torch.arange(n) % 2
        return data

    def test_disabled_preserves_parameters_rng_predictions_losses_and_gradients(self):
        data = self.labeled()
        data.node_state.fill_(999)  # 关闭时完全不访问标签。
        torch.manual_seed(13)
        original = model(dropout=0.3).train()
        original_rng = torch.get_rng_state()
        torch.manual_seed(13)
        disabled = model(dropout=0.3, scgat_camp_pool_supervision=False,
                         scgat_camp_pool_weight=100).train()
        self.assertTrue(torch.equal(original_rng, torch.get_rng_state()))
        self.assertEqual(original.state_dict().keys(), disabled.state_dict().keys())
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, disabled.state_dict()[key]), key)
        torch.manual_seed(31)
        expected = original(data)[0]
        expected_loss = original.classification_loss(expected, data.y) + original.auxiliary_loss()
        expected_loss.backward()
        rng = torch.get_rng_state()
        torch.manual_seed(31)
        actual = disabled(data)[0]
        actual_loss = disabled.classification_loss(actual, data.y) + disabled.auxiliary_loss()
        actual_loss.backward()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(expected_loss, actual_loss))
        for (name, p), (_, q) in zip(original.named_parameters(), disabled.named_parameters()):
            self.assertTrue(torch.equal(p.grad, q.grad), name)
        self.assertNotIn('camp_pool_loss', disabled.get_diagnostics())

    def test_pooling_loss_prefers_correct_groups_and_updates_probabilities_only(self):
        values = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]], requires_grad=True)
        labels, valid = torch.tensor([0, 1, -1]), torch.tensor([True, True, False])
        good = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])
        loss_fn = RootStancePoolSupervisor.pooling_loss
        self.assertEqual(float(loss_fn(good, values, labels, valid)), 0)
        self.assertGreater(float(loss_fn(good.flip(1), values, labels, valid)), 0)
        logits = torch.zeros(3, 2, requires_grad=True)
        loss = loss_fn(logits.softmax(-1), values, labels, valid)
        loss.backward()
        self.assertIsNone(values.grad)
        self.assertTrue(torch.equal(logits.grad[2], torch.zeros(2)))
        improved = loss_fn((logits.detach() - logits.grad).softmax(-1), values, labels, valid)
        self.assertLess(float(improved), float(loss))

    def test_auxiliary_reaches_actual_assignment_metric_slots_and_camp_head(self):
        network = model(scgat_camp_pool_supervision=True, scgat_metric_weight=0,
                        scgat_assignment_weight=0, scgat_diversity_weight=0).train()
        data = self.labeled(6)
        views = network.encode_views(data)
        gradient, = torch.autograd.grad(views['camp_pool_loss'], views['cluster_assignment'], retain_graph=True)
        self.assertGreater(float(gradient.abs().sum()), 0)
        views['camp_pool_loss'].backward()
        for module in (network.text_branch.encoder, network.text_branch.metric,
                       network.text_branch.slot_update, network.camp_supervisor):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0)
        self.assertGreater(float(network.text_branch.slots.grad.abs().sum()), 0)
        # 额外项确实进入训练损失，即使原三项全部关闭。
        network(data)
        torch.testing.assert_close(network.auxiliary_loss(),
                                   0.1 * network.get_diagnostics()['camp_pool_loss'])

    def test_labels_change_loss_but_never_predictions_and_eval_needs_no_labels(self):
        network = model(scgat_camp_pool_supervision=True, scgat_log_details=True).train()
        data = self.labeled()
        expected = network(data)[0]
        loss = network.get_diagnostics()['camp_pool_loss']
        changed = data.clone()
        changed.node_state[1:] = 0
        self.assertTrue(torch.equal(expected, network(changed)[0]))
        self.assertFalse(torch.isclose(loss, network.get_diagnostics()['camp_pool_loss']))
        network.eval()
        expected = network(data)[0]
        del data.node_state
        self.assertTrue(torch.equal(expected, network(data)[0]))
        self.assertEqual(float(network.auxiliary_loss()), 0)
        p = network.get_diagnostics()['camp_assignment']
        torch.testing.assert_close(p.sum(-1), torch.ones(data.num_nodes))
        self.assertFalse(p.requires_grad)
        restored = model(scgat_camp_pool_supervision=True).eval()
        restored.load_state_dict(network.state_dict())
        self.assertTrue(torch.equal(expected, restored(data)[0]))

    def test_roots_unknown_masks_empty_and_single_camp(self):
        network = model(scgat_camp_pool_supervision=True).train()
        data = self.labeled()
        data.node_state[2] = -1
        data.node_state_mask = torch.tensor([True, True, True, False, True])
        views = network.encode_views(data)
        changed = data.clone()
        changed.node_state[0] = 1  # 根标签不参与。
        changed.node_state[3] = 0  # masked 标签不参与。
        torch.testing.assert_close(views['camp_pool_loss'], network.encode_views(changed)['camp_pool_loss'])
        self.assertEqual(float(views['camp_label_coverage']), 0.5)
        for empty in (self.labeled(1), self.labeled(4)):
            empty.node_state.fill_(-1)
            network(empty)
            self.assertEqual(float(network.get_diagnostics()['camp_pool_loss']), 0)
        data.node_state.fill_(0)
        result = network.encode_views(data)
        self.assertTrue(bool(torch.isfinite(result['camp_pool_loss'])))

    def test_event_equal_average_and_no_label_events_do_not_dilute(self):
        network = model(scgat_camp_pool_supervision=True).train()
        a, b, empty = self.labeled(4), self.labeled(8), self.labeled(1)
        expected = (network.encode_views(a)['camp_pool_loss'] + network.encode_views(b)['camp_pool_loss']) / 2
        views = network.encode_views(Batch.from_data_list([a, b, empty]))
        torch.testing.assert_close(views['camp_pool_loss'], expected)
        reverse = network.encode_views(Batch.from_data_list([empty, b, a]))
        torch.testing.assert_close(reverse['camp_pool_loss'], expected)

    def test_camp_predictions_and_loss_are_node_permutation_equivariant(self):
        network, data = model(scgat_camp_pool_supervision=True).train(), self.labeled()
        order = torch.tensor([3, 2, 0, 4, 1])
        inverse = torch.argsort(order)
        changed = data.clone()
        changed.x, changed.node_state = data.x[order], data.node_state[order]
        changed.root_index = inverse[data.root_index]
        changed.directed_edge_index = inverse[data.directed_edge_index]
        a, b = network.encode_views(data), network.encode_views(changed)
        torch.testing.assert_close(a['camp_assignment'][order], b['camp_assignment'])
        torch.testing.assert_close(a['camp_pool_loss'], b['camp_pool_loss'])

    def test_missing_invalid_labels_and_topology_or_zero_weight_ablation(self):
        network = model(scgat_camp_pool_supervision=True).train()
        with self.assertRaisesRegex(ValueError, 'requires data.node_state'):
            network(graph())
        for labels in (torch.zeros(5), torch.zeros(4, dtype=torch.long), torch.full((5,), 2)):
            data = graph()
            data.node_state = labels
            with self.assertRaisesRegex(ValueError, 'node_state long'):
                network(data)
        data = self.labeled()
        data.node_state_mask = torch.ones(5)
        with self.assertRaisesRegex(ValueError, 'node_state_mask'):
            network(data)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            model(scgat_camp_pool_supervision='false')
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            model(scgat_camp_pool_supervision=True, scgat_camp_pool_weight=-1)
        for options in ({'scgat_fusion': 'topology'}, {'scgat_camp_pool_weight': 0}):
            ablated = model(scgat_camp_pool_supervision=True, **options).train()
            ablated(graph())
            self.assertEqual(float(ablated.get_diagnostics()['camp_pool_loss']), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable in test environment')
    def test_cuda_camp_supervision(self):
        network = model(scgat_camp_pool_supervision=True).cuda().train()
        data = Batch.from_data_list([self.labeled(), self.labeled(1)]).cuda()
        loss = network.compute_loss(data)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))


class StanceClusterGATIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_three_cuda_configs_main_dispatch_and_cache_compatibility(self):
        tree = ast.parse((ROOT / 'main.py').read_text())
        self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == 'supervisor'
                            and any(alias.name == 'EIN_StanceClusterGAT_supervisor' for alias in node.names)
                            for node in tree.body))
        namespace = load_functions(ROOT / 'supervisor.py',
            ['_as_bool', '_safe_cache_part', '_graph_dataset_cache_part', '_requires_ragcl_centrality',
             'get_dataset_cache_name', 'load_graph_dataset'], {'re': re, 'ResGCNTreeDataset': Mock()})
        summary = load_functions(ROOT / 'main.py', ['_safe_filename_part', '_selection_metric_part',
            '_summary_model_parts', 'build_summary_filename'], {'re': re})
        for dataset in ('DRWeibo', 'Weibo', 'Pheme'):
            args = SimpleNamespace(**yaml.safe_load((ROOT / f'configs/EIN/{dataset}_StanceClusterGAT_word2vec.yaml').read_text()))
            old = SimpleNamespace(**vars(args))
            old.base_model = 'DIGNN'
            self.assertEqual(args.device, 'cuda')
            self.assertEqual(args.base_model, 'StanceClusterGAT')
            self.assertIsInstance(args.scgat_camp_pool_supervision, bool)
            self.assertTrue(args.scgat_text_gat_enabled)
            self.assertEqual(args.scgat_text_gat_layers, 1)
            self.assertEqual(namespace['get_dataset_cache_name'](args), namespace['get_dataset_cache_name'](old))
            namespace['ResGCNTreeDataset'].reset_mock()
            namespace['load_graph_dataset'](args, 'mock/train', 'encoder')
            namespace['ResGCNTreeDataset'].assert_called_once_with('mock/train', 'word2vec', 'encoder', True, args=args)
            self.assertEqual(summary['build_summary_filename'](args), 'summary_StanceClusterGAT_undirected_val_loss_word2vec.txt')

    def test_supervisor_and_real_trainer_epoch_for_all_three_configs(self):
        tree = ast.parse((ROOT / 'trainer/EIN_trainer.py').read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'EINTrainer')
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                   and node.name in {'train_epoch', '_model_diagnostics', '_tensor_mean'}]
        namespace = {'torch': torch, 'F': F, 'defaultdict': defaultdict}
        exec(compile(ast.Module(body=methods, type_ignores=[]), 'EIN_trainer.py', 'exec'), namespace)
        for dataset, camp_enabled in [(d, enabled) for d in ('DRWeibo', 'Weibo', 'Pheme')
                                      for enabled in (False, True)]:
            args = SimpleNamespace(**yaml.safe_load((ROOT / f'configs/EIN/{dataset}_StanceClusterGAT_word2vec.yaml').read_text()))
            args.device = 'cpu'  # 仅测试覆盖为 CPU，磁盘配置保持 CUDA。
            args.scgat_camp_pool_supervision = camp_enabled
            graphs = [graph(6), graph(4, 1), graph(1)]
            for g in graphs:
                g.x = torch.randn(g.num_nodes, args.in_feats)
                g.node_state = torch.arange(g.num_nodes) % 2
            factory = Mock()
            factory.return_value.train_process.return_value = {'acc': 0.5}
            entry = load_functions(ROOT / 'supervisor.py', ['EIN_StanceClusterGAT_supervisor'],
                {'init_seed': Mock(), 'resolve_device': lambda a: torch.device(a.device),
                 'dataset_paths': lambda a, d: ('unused', 'unused'), 'build_text_encoder': Mock(),
                 'build_experiment_datasets': Mock(return_value=(graphs, graphs, graphs)),
                 'StanceClusterGAT': StanceClusterGAT, 'EINTrainer': factory})
            self.assertEqual(entry['EIN_StanceClusterGAT_supervisor'](args), {'acc': 0.5})
            _, network, optimizer, _, _ = factory.call_args.args
            trainer = SimpleNamespace(model=network, optimizer=optimizer, args=args,
                train_loader=[Batch.from_data_list(graphs)], train_per_epoch=1, _move_to_device=lambda d: d,
                _accumulate_diagnostics=Mock(), _average_diagnostics=Mock(return_value={}),
                _write_train_tensorboard=Mock(), logger=Mock())
            trainer._tensor_mean = lambda value: namespace['_tensor_mean'](trainer, value)
            before = network.classifier.weight.detach().clone()
            loss = namespace['train_epoch'](trainer, 0)
            self.assertTrue(math.isfinite(loss))
            self.assertFalse(torch.equal(before, network.classifier.weight))
            diagnostics = namespace['_model_diagnostics'](trainer)
            self.assertIn('scgat_metric_loss', diagnostics)
            self.assertIn('scgat_topology_weight', diagnostics)
            self.assertEqual('scgat_camp_pool_loss' in diagnostics, camp_enabled)


if __name__ == '__main__':
    unittest.main()

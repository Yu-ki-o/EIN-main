"""Reliability boundaries, bank lifecycle and actual trainer integration."""
import ast
import io
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

from model.DIGNN import DIGNN
from model.reliable_topology_fusion import ReliableTopologyFusion, event_fingerprints


ROOT = Path(__file__).resolve().parents[1]


def options(**changes):
    result = dict(dignn_bank_capacity=8, dignn_bank_topk=2, dignn_bank_min_refs=1,
                  dignn_bank_warmup_epochs=0, dignn_bank_min_similarity=0.5,
                  dignn_topology_features='probe', dignn_fusion='reliable_attention',
                  dignn_topic_clusters=3, dropout=0.0, max_hop=2)
    result.update(changes)
    return SimpleNamespace(**result)


def event(n=4, label=0):
    edges = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    return Data(x=torch.randn(n, 4), directed_edge_index=edges, edge_index=edges,
                directed_edge_stance=torch.arange(n - 1) % 2,
                root_index=torch.tensor([0]), y=torch.tensor([label]),
                user_state=torch.zeros(1, 2, 3))


def module(**changes):
    result = ReliableTopologyFusion(4, 2, options(**changes))
    with torch.no_grad():
        result.topology_head.weight.zero_()
        result.topology_head.weight[:, 0] = torch.tensor([8., -8.])
        result.topology_head.bias.zero_()
    return result


def seed_bank(network, probabilities=None, ids=None, vectors=None):
    vectors = torch.tensor([[1., 0., 0., 0.]]) if vectors is None else vectors
    probabilities = torch.tensor([[.99, .01]]) if probabilities is None else probabilities
    ids = torch.tensor([7]) if ids is None else ids
    network.enqueue(vectors, probabilities, ids, probabilities.argmax(-1))


class ReliableTopologyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(85)
        self.z = torch.tensor([[1., 0., 0., 0.]])
        self.text = torch.randn(1, 4)
        self.tokens = torch.randn(1, 3, 4)
        self.mask = torch.tensor([[True, True, False]])

    def call(self, network, z=None, ids=None, target=None, tokens=None):
        return network(self.z if z is None else z, self.text,
                       self.tokens if tokens is None else tokens, self.mask,
                       torch.tensor([1]) if ids is None else ids, target)

    def test_empty_bank_is_finite_exact_text_fallback_and_no_topology_gradient(self):
        network = module().eval()
        z = self.z.clone().requires_grad_()
        result, _, diagnostics = self.call(network, z=z)
        other = self.call(network, z=-10 * z)[0]
        torch.testing.assert_close(result, other, rtol=0, atol=0)
        self.assertFalse(bool(diagnostics['topology_gate'].any()))
        self.assertTrue(bool(torch.isfinite(result).all()))
        result.square().sum().backward()
        torch.testing.assert_close(z.grad, torch.zeros_like(z))

    def test_gate_requires_self_confidence_reference_confidence_agreement_and_similarity(self):
        network = module().eval()
        seed_bank(network)
        self.assertTrue(bool(self.call(network)[2]['topology_gate']))
        # Same event is excluded even across different batches/epochs.
        self.assertFalse(bool(self.call(network, ids=torch.tensor([7]))[2]['topology_gate']))
        self.assertFalse(bool(self.call(network, z=-self.z)[2]['topology_gate']))
        with torch.no_grad():
            network.topology_head.weight.zero_()
        self.assertFalse(bool(self.call(network)[2]['topology_gate']))
        network = module().eval()
        seed_bank(network, probabilities=torch.tensor([[.01, .99]]))
        self.assertFalse(bool(self.call(network)[2]['topology_gate']))
        seed_bank(network, ids=torch.tensor([8]))
        self.assertFalse(bool(self.call(network)[2]['topology_gate']))
        self.assertGreater(float(self.call(network)[2]['bank_reference_entropy']), .99)

    def test_minimum_reference_count_and_warmup_apply_in_train_and_eval(self):
        network = module(dignn_bank_min_refs=2, dignn_bank_warmup_epochs=3)
        seed_bank(network)
        network.set_epoch(3)
        self.assertFalse(bool(self.call(network)[2]['topology_gate']))
        seed_bank(network, ids=torch.tensor([8]))
        self.assertTrue(bool(self.call(network)[2]['topology_gate']))
        network.set_epoch(2)
        for mode in (True, False):
            network.train(mode)
            self.assertFalse(bool(self.call(network)[2]['topology_gate']))

    def test_masking_and_open_gate_have_real_text_and_topology_gradients(self):
        network = module().train()
        seed_bank(network)
        z = self.z.clone().requires_grad_()
        tokens = self.tokens.clone().requires_grad_()
        out, _, diagnostics = self.call(network, z=z, tokens=tokens)
        modified = tokens.detach().clone()
        modified[:, 2] = 1e5
        torch.testing.assert_close(out, self.call(network, tokens=modified)[0])
        self.assertEqual(float(diagnostics['topology_text_attention'][0, 2]), 0)
        out[0, 0].backward()
        self.assertGreater(float(z.grad.abs().sum()), 0)
        self.assertGreater(float(tokens.grad[:, :2].abs().sum()), 0)
        self.assertEqual(float(tokens.grad[:, 2].abs().sum()), 0)
        self.assertIsNone(network.bank_vectors.grad)

    def test_node_attention_matches_dense_reference_without_cross_event_mixing(self):
        network = module(dignn_reliable_gate='none').eval()
        topology = torch.cat((self.z, -self.z))
        text = torch.randn(2, 4)
        tokens = torch.randn(5, 4, requires_grad=True)
        batch = torch.tensor([0, 0, 0, 0, 1])
        ids = torch.tensor([1, 2])
        output, _, diagnostics = network(topology, text, tokens, None, ids, node_batch=batch)
        padded = torch.stack((tokens[:4], F.pad(tokens[4:], (0, 0, 0, 3))))
        mask = torch.tensor([[True, True, True, True], [True, False, False, False]])
        reference = network(topology, text, padded, mask, ids)[0]
        torch.testing.assert_close(output, reference)
        sums = torch.zeros(2).index_add(0, batch, diagnostics['topology_text_attention'])
        torch.testing.assert_close(sums, torch.ones(2))
        output[0, 0].backward()
        self.assertGreater(float(tokens.grad[:4].abs().sum()), 0)
        self.assertEqual(float(tokens.grad[4].abs().sum()), 0)

    def test_bank_teaches_uncertain_topology_without_opening_gate(self):
        network = module(dignn_topology_ce_weight=0, dignn_text_ce_weight=0,
                         dignn_bank_ce_weight=1).train()
        seed_bank(network)
        with torch.no_grad():
            network.topology_head.weight.zero_()
        _, loss, diagnostics = self.call(network, target=torch.tensor([0]))
        self.assertFalse(bool(diagnostics['topology_gate']))
        self.assertGreater(float(loss.detach()), 0)
        loss.backward()
        self.assertGreater(float(network.topology_head.weight.grad.abs().sum()), 0)
        # Trusted labels override contradictory retrieved targets.
        _, wrong_loss, _ = self.call(network, target=torch.tensor([1]))
        self.assertEqual(float(wrong_loss.detach()), 0)

    def test_fifo_dedup_and_reject_wrong_or_uncertain_training_entries(self):
        network = module(dignn_bank_capacity=2)
        for index in (1, 2, 3):
            seed_bank(network, ids=torch.tensor([index]))
        self.assertEqual(int(network.bank_count), 2)
        self.assertEqual(set(network.bank_ids.tolist()), {2, 3})
        seed_bank(network, ids=torch.tensor([3]), vectors=2 * self.z)
        self.assertEqual(int(network.bank_count), 2)
        network.enqueue(self.z, torch.tensor([[.5, .5]]), torch.tensor([4]), torch.tensor([0]))
        network.enqueue(self.z, torch.tensor([[.99, .01]]), torch.tensor([5]), torch.tensor([1]))
        self.assertEqual(set(network.bank_ids.tolist()), {2, 3})

    def test_ablation_modes_and_invalid_options(self):
        for mode in ('none', 'entropy'):
            network = module(dignn_reliable_gate=mode).eval()
            self.assertTrue(bool(self.call(network)[2]['topology_gate']))
        for change in ({'dignn_bank_capacity': 0}, {'dignn_bank_topk': 9},
                       {'dignn_bank_min_refs': 3}, {'dignn_bank_temperature': 0},
                       {'dignn_topology_entropy_threshold': float('nan')},
                       {'dignn_bank_anchor_mix': 1.1}, {'dignn_reliable_gate': 'bad'},
                       {'dignn_bank_ce_weight': -1},
                       {'checkpoint_average_metrics': ['loss', 'acc']},
                       {'dignn_reliable_gate': 'entropy', 'dignn_bank_anchor_mix': .5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                module(**change)

    def test_refresh_checkpoint_and_eval_label_independence(self):
        network = DIGNN(4, 8, 2, options()).train()
        batch = Batch.from_data_list([event(4), event(3), event(1)])
        with torch.no_grad():
            network.reliable_fusion.topology_head.weight.zero_()
            network.reliable_fusion.topology_head.bias.copy_(torch.tensor([8., -8.]))
        state = torch.get_rng_state().clone()
        network.refresh_training_bank([batch])
        self.assertTrue(network.training)
        torch.testing.assert_close(state, torch.get_rng_state())
        self.assertEqual(int(network.reliable_fusion.bank_count), 3)
        network.eval()
        before = {k: v.clone() for k, v in network.state_dict().items()}
        output = network(batch)[0]
        batch.y = 1 - batch.y
        torch.testing.assert_close(output, network(batch)[0])
        del batch.y
        torch.testing.assert_close(output, network(batch)[0])
        for key, value in network.state_dict().items():
            torch.testing.assert_close(value, before[key])
        with self.assertRaises(RuntimeError):
            network.refresh_training_bank([batch])
        stream = io.BytesIO()
        torch.save(network.state_dict(), stream)
        stream.seek(0)
        restored = DIGNN(4, 8, 2, options()).eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(output, restored(batch)[0])

    def test_fingerprint_and_prediction_are_batch_and_permutation_invariant(self):
        network = DIGNN(4, 8, 2, options()).eval()
        a, b = event(4), event(1)
        order = torch.tensor([2, 0, 3, 1])
        inverse = torch.argsort(order)
        permuted = a.clone()
        permuted.x = a.x[order]
        permuted.root_index = inverse[a.root_index]
        permuted.directed_edge_index = inverse[a.directed_edge_index].flip(1)
        permuted.edge_index = permuted.directed_edge_index
        permuted.directed_edge_stance = a.directed_edge_stance.flip(0)
        torch.testing.assert_close(event_fingerprints(network.encode_views(a)),
                                   event_fingerprints(network.encode_views(permuted)))
        torch.testing.assert_close(network(a)[0], network(permuted)[0])
        expected = torch.cat((network(a)[0], network(b)[0]))
        torch.testing.assert_close(network(Batch.from_data_list([a, b]))[0], expected)

    def test_topic_and_mean_single_node_modes_backward(self):
        for mode in ('topics', 'mean'):
            network = DIGNN(4, 8, 2, options(dignn_text_mode=mode,
                                            dignn_reliable_gate='none')).train()
            batch = Batch.from_data_list([event(4), event(1, 1)])
            views = network.encode_views(batch)
            if mode == 'topics':
                self.assertEqual(views['topic_token_mask'][1].sum().item(), 1)
            loss = network.compute_loss(batch)
            loss.backward()
            for name in ('topology_head.weight', 'text_head.weight', 'query.weight', 'value.weight'):
                grad = dict(network.reliable_fusion.named_parameters())[name].grad
                self.assertIsNotNone(grad, name)
                self.assertGreater(float(grad.abs().sum()), 0, name)
            self.assertTrue(torch.isfinite(loss))

    def test_new_configs_with_real_trainer_update_and_training_bank_hook(self):
        tree = ast.parse((ROOT / 'trainer/EIN_trainer.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'EINTrainer')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'train_epoch')
        namespace = {'defaultdict': defaultdict, 'F': F}
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'trainer', 'exec'), namespace)
        for dataset in ('Pheme', 'Weibo', 'DRWeibo'):
            args = yaml.safe_load((ROOT / f'configs/EIN/{dataset}_DIGNN_ReliableTopology_word2vec.yaml').read_text(encoding='utf-8'))
            self.assertIn('reliable_topology', args['result_name'])
            self.assertEqual(args['dignn_text_mode'], 'mean')
            args.update(in_feats=4, hidden_dim=8, max_hop=2, device='cpu',
                        dignn_bank_warmup_epochs=0, dignn_topology_entropy_threshold=1.0)
            network = DIGNN(4, 8, 2, SimpleNamespace(**args))
            self.assertIsNone(network.topic_encoder)
            batch = Batch.from_data_list([event(3), event(4)])
            with torch.no_grad():
                network.reliable_fusion.topology_head.bias.copy_(torch.tensor([8., -8.]))
            trainer = SimpleNamespace(model=network, optimizer=network.init_optimizer(),
                                      train_loader=[batch], train_per_epoch=1, _move_to_device=lambda d: d,
                                      _accumulate_diagnostics=Mock(), _average_diagnostics=Mock(return_value={}),
                                      _write_train_tensorboard=Mock(), logger=Mock())
            before = network.reliable_fusion.text_head.weight.detach().clone()
            loss = namespace['train_epoch'](trainer, 0)
            self.assertTrue(math_isfinite(loss))
            self.assertFalse(torch.equal(before, network.reliable_fusion.text_head.weight))
            self.assertEqual(int(network.reliable_fusion.bank_count), 2)

    def test_evaluation_reports_fallback_gain_without_mutating_bank(self):
        tree = ast.parse((ROOT / 'trainer/EIN_trainer.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'EINTrainer')
        names = {'test', '_accumulate_diagnostics', '_average_diagnostics'}
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = dict(torch=torch, np=np, defaultdict=defaultdict, accuracy_score=accuracy_score,
                         roc_auc_score=roc_auc_score, f1_score=f1_score)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), 'trainer', 'exec'), namespace)
        trainer = namespace['EINTrainer']()
        trainer.model = DIGNN(4, 8, 2, options())
        trainer.test_loader = [Batch.from_data_list([event(3, 0), event(1, 1)])]
        trainer._move_to_device = lambda data: data
        trainer._model_diagnostics = lambda: {}
        trainer.logger, trainer._write_test_tensorboard = Mock(), Mock()
        metrics = trainer.test()
        self.assertEqual(metrics['dignn_gate_rate'], 0)
        self.assertEqual(metrics['dignn_guidance_accuracy_gain'], 0)
        self.assertNotIn('dignn_topology_gated_accuracy', metrics)
        self.assertEqual(int(trainer.model.reliable_fusion.bank_count), 0)
        # Conditional accuracy is event-weighted over unequal batch selections.
        values = {'topology_gated_correct': torch.tensor([True])}
        trainer.model.get_diagnostics = lambda: values
        sums, counts = defaultdict(float), defaultdict(int)
        trainer._accumulate_diagnostics(sums, counts)
        values['topology_gated_correct'] = torch.tensor([False, False, False])
        trainer._accumulate_diagnostics(sums, counts)
        self.assertEqual(trainer._average_diagnostics(sums, counts)['dignn_topology_gated_accuracy'], .25)


def math_isfinite(value):
    return bool(torch.isfinite(torch.tensor(value)))


if __name__ == '__main__':
    unittest.main()

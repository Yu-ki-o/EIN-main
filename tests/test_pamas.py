import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from model.PAMAS import Auditor, ChatCompletionBackend, DeepSeekBackend, PAMAS, validate_response
from model import pamas_official as official
from scripts.run_pamas import validate_config
from scripts.run_pamas_qwen3_local import check_model
from utils.pamas_data import SEMANTIC_KEYS, event_from_post, load_events, write_json


ROOT = Path(__file__).resolve().parents[1]


def event(index, label=0):
    return event_from_post(f'{index}.json', {
        'source': {'content': f'event-{index}', 'label': label, 'state': 'SECRET'},
        'comment': [{'content': f'reply-{index}', 'stance_label': 'SECRET',
                     'state': 'SECRET', 'label': 'SECRET'}]})


class FakeBackend:
    """仅用于离线控制流验证，绝不用于报告模型指标。"""
    def __init__(self):
        self.requests = []

    def request(self, kind, prompt, payload):
        self.requests.append((kind, copy.deepcopy(payload)))
        if kind == 'semantic':
            return {k: 'insufficient evidence' for k in SEMANTIC_KEYS}
        if kind == 'decision':
            return {'Decision': 0, 'Reason': 'offline test fixture'}
        if kind == 'experience':
            return {'experience': 'Compare evidence carefully.'}
        if kind == 'weights':
            return {'new_weights': {str(k): max(.001, w - .005)
                                    for k, w in payload['weights'].items()}}
        raise AssertionError(kind)


class PAMASTest(unittest.TestCase):
    def config(self):
        return yaml.safe_load((ROOT / 'configs/EIN/Pheme_PAMAS_deepseek.yaml').read_text())

    def test_configs_and_hierarchy(self):
        for name in ('Pheme', 'Weibo', 'DRWeibo'):
            config = yaml.safe_load((ROOT / f'configs/EIN/{name}_PAMAS_deepseek.yaml').read_text())
            validate_config(config)
            self.assertEqual(config['dataset'], name)
            self.assertEqual(config['llm']['api_key_env'], 'DEEPSEEK_API_KEY')
            self.assertEqual(config['pamas']['num_auditors'] + sum(config['pamas']['group_counts']) + 1, 32)

    def test_features_do_not_expose_labels_or_stance_and_obey_budget(self):
        item = event(0, 1)
        self.assertNotIn('SECRET', json.dumps(item.evidence))
        self.assertNotIn('label', json.dumps(item.statistics))
        post = {'source': {'content': 'abc', 'label': 1},
                'comment': [{'content': 'defghi'}, {'content': 'jkl'}]}
        item = event_from_post('a', post, max_replies=1, max_text_chars=5)
        self.assertEqual(item.evidence['reply_texts'], ['de'])
        self.assertTrue(item.evidence['text_truncated'])
        self.assertEqual(item.statistics['reply_count'], 2)

    def test_local_qwen_configs_and_request_do_not_require_deepseek(self):
        for name in ('Pheme', 'Weibo', 'DRWeibo'):
            config = yaml.safe_load((ROOT / f'configs/EIN/{name}_PAMAS_qwen3_8b.yaml').read_text())
            validate_config(config)
            self.assertEqual(config['llm']['provider'], 'vllm')
            self.assertEqual(config['dataset'], name)
            self.assertIn('qwen3_8b', config['output_dir'])
        import io
        llm = dict(config['llm'], seed=3)
        response = {'choices': [{'finish_reason': 'stop', 'message': {'content':
                    '{"Decision":0,"Reason":"fixture"}'}}], 'model': 'Qwen3-8B'}
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {}, clear=True):
            backend = ChatCompletionBackend(llm, folder)
            with patch('model.PAMAS.build_opener') as opener, patch('model.PAMAS.urlopen') as remote:
                opener.return_value.open.return_value = io.StringIO(json.dumps(response))
                backend.request('decision', 'test', {})
                backend.request('decision', 'test', {})
                remote.assert_not_called()
                self.assertEqual(opener.return_value.open.call_count, 1)
                request = opener.return_value.open.call_args.args[0]
                body = json.loads(request.data)
                self.assertNotIn('Authorization', request.headers)
                self.assertNotIn('thinking', body)
                self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
                self.assertEqual(body['seed'], 3)
                self.assertEqual(body['response_format'], {'type': 'json_object'})

    def test_local_model_preflight_rejects_missing_shards_and_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                check_model(root)
            config = {'model_type': 'qwen3', 'hidden_size': 4096, 'num_hidden_layers': 36}
            write_json(root / 'config.json', config)
            write_json(root / 'tokenizer.json', {})
            write_json(root / 'tokenizer_config.json', {})
            write_json(root / 'model.safetensors.index.json', {'weight_map': {'w': 'model-1.safetensors'}})
            with self.assertRaises(FileNotFoundError):
                check_model(root)
            (root / 'model-1.safetensors').write_bytes(b'test fixture')
            check_model(root)
            write_json(root / 'config.json', dict(config, num_hidden_layers=32))
            with self.assertRaises(ValueError):
                check_model(root)

    def test_manifest_is_reused_and_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'source').mkdir()
            for i in range(5):
                write_json(root / 'source' / f'{i}.json', {
                    'source': {'content': str(i), 'label': i % 2}, 'comment': []})
            manifest = {'seed': 0, 'split': '622', 'k_shot': 10000,
                        'train_files': ['1.json', '0.json', '2.json'],
                        'val_files': ['3.json'], 'test_files': ['4.json']}
            write_json(root / 'split_0.json', manifest)
            config = dict(self.config(), source_dir='source', split_manifest='split_{seed}.json')
            splits, metadata = load_events(config, root, 0)
            self.assertEqual([e.key for e in splits['train']], manifest['train_files'])
            self.assertIsNotNone(metadata['source_manifest'])
            manifest['test_files'] = ['0.json']
            write_json(root / 'split_0.json', manifest)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                load_events(config, root, 0)

    def test_fallback_split_matches_ein_shuffle_and_k(self):
        import random
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'source').mkdir()
            for i in range(10):
                write_json(root / 'source' / f'{i}.json', {
                    'source': {'content': str(i), 'label': i % 2}, 'comment': []})
            config = dict(self.config(), source_dir='source', split_manifest='missing_{seed}.json', k=1)
            splits, metadata = load_events(config, root, 4)
            names = sorted(f'{i}.json' for i in range(10))
            random.Random(4).shuffle(names)
            self.assertEqual([e.key for e in splits['test']], names[8:])
            self.assertEqual(len(splits['train']), 2)
            self.assertIsNone(metadata['source_manifest'])

    def test_routing_stops_after_irreversible_weighted_majority(self):
        backend = FakeBackend()
        model = PAMAS(self.config()['pamas'], backend)
        agents = [Auditor(f'Auditor-{i}', ['source_length']) for i in range(4)]
        result, votes = model._aggregate(agents, {0: .9, 1: .1, 2: .1, 3: .1}, event(0), True, {})
        self.assertEqual(result['Decision'], 0)
        self.assertEqual(len(votes), 1)
        self.assertEqual(sum(k == 'decision' for k, _ in backend.requests), 1)

    def test_topology_evaluation_ignores_stale_leader_memory(self):
        a, b = Auditor('a', []), Auditor('b', [])
        a.user_decision_map['x'] = {'Decision': 0}
        b.user_decision_map['x'] = {'Decision': 1}
        leader = official.LeaderAgent([], subordinate_agents=[a, b], agent_name='L')
        leader.memory['x'] = {'decision': 1}
        self.assertEqual(official.get_agent_decision(leader, 'x'), 0)
        leader.confidence[0] = .1
        self.assertEqual(official.get_agent_decision(leader, 'x'), 1)

    def test_fit_checkpoint_roundtrip_and_test_is_frozen(self):
        backend = FakeBackend()
        config = self.config()['pamas']
        model = PAMAS(config, backend, seed=3)
        train, val, test = [event(i, i % 2) for i in range(4)], [event(4), event(5, 1)], [event(6, 1)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'state.json'
            history = model.fit(train, val, path)
            self.assertEqual(len(history), 2)
            self.assertTrue(any(k == 'weights' for k, _ in backend.requests))
            # fit 尚未访问 test 的文本。
            self.assertNotIn('event-6', json.dumps(backend.requests))
            state = model.state_dict()
            n_requests = len(backend.requests)
            _, predictions = model.evaluate(test)
            self.assertEqual(state, model.state_dict())
            self.assertFalse(any(k in ('experience', 'weights')
                                 for k, _ in backend.requests[n_requests:]))
            fresh = PAMAS(config, backend, seed=99)
            fresh.load_state_dict(json.loads(path.read_text()))
            self.assertEqual(fresh.evaluate(test)[1], predictions)
            for layer in fresh.layers:
                for leader in layer:
                    self.assertIs(leader.global_base_agents, fresh.auditors)

    def test_backend_schema_and_cache_without_network(self):
        config = self.config()['llm']
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'test-only'}):
            backend = DeepSeekBackend(config, folder)
            import io
            response = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(
                {'Decision': 1, 'Reason': 'fixture'})}}], 'model': 'test-server-version',
                'usage': {'prompt_tokens': 7, 'completion_tokens': 3}}
            with patch('model.PAMAS.urlopen', return_value=io.StringIO(json.dumps(response))) as http:
                first = backend.request('decision', 'prompt', {'features': {}})
                second = backend.request('decision', 'prompt', {'features': {}})
                self.assertEqual(first, second)
                self.assertEqual(http.call_count, 1)
                self.assertEqual(backend.usage()['prompt_tokens'], 7)
            self.assertNotIn('test-only', ''.join(p.read_text() for p in Path(folder).glob('*.json')))
        with self.assertRaises(ValueError):
            validate_response('decision', {'Decision': 3, 'Reason': 'bad'})
        with self.assertRaises(ValueError):
            validate_response('weights', {'new_weights': {'0': float('nan')}})

    def test_concurrent_identical_requests_share_one_cache_write(self):
        import io
        from concurrent.futures import ThreadPoolExecutor
        config = self.config()['llm']
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'test-only'}):
            backend = ChatCompletionBackend(config, folder)
            response = {'choices': [{'finish_reason': 'stop', 'message': {
                'content': '{"Decision":1,"Reason":"fixture"}'}}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 3}}
            with patch('model.PAMAS.urlopen', return_value=io.StringIO(json.dumps(response))) as http:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(lambda _: backend.request('decision', 'same', {}), range(8)))
                self.assertEqual(http.call_count, 1)
                self.assertEqual(backend.usage()['requests'], 1)
                self.assertEqual(backend.usage()['cache_hits'], 7)
                self.assertTrue(all(result == results[0] for result in results))


if __name__ == '__main__':
    unittest.main()

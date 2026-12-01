import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from model.PAMAS import ChatCompletionBackend, parse_binary_label, validate_response
from scripts.eval_qwen3_source import (
    compute_metrics, evaluate, load_reference_test, main, select_prompt,
    summarize_runs, validate_source_config,
)
from utils.pamas_data import write_json


class SourceOnlyTest(unittest.TestCase):
    def test_plain_label_transport_cache_and_invalid_output_retry(self):
        config = {'provider': 'vllm', 'base_url': 'http://127.0.0.1:8000/v1',
                  'model': 'Qwen3-8B', 'temperature': .7, 'max_tokens': 8,
                  'timeout_seconds': 10, 'max_retries': 1}
        def response(content, finish='stop'):
            return io.StringIO(json.dumps({'choices': [{'finish_reason': finish,
                                'message': {'content': content}}], 'model': 'Qwen3-8B'}))
        with tempfile.TemporaryDirectory() as folder, \
             patch('model.PAMAS.build_opener') as opener, patch('model.PAMAS.time.sleep'):
            backend = ChatCompletionBackend(config, folder)
            http = opener.return_value.open
            # JSON 和解释不能被偷偷当作有效标签；成功后可直接命中整数缓存。
            http.side_effect = [response('{"Decision":1}'), response(' 1\n')]
            user_message = 'Post: a claim with {braces}\nAnswer:'
            self.assertEqual(backend.request('binary_label', 'only 0 or 1', user_message), 1)
            self.assertEqual(backend.request('binary_label', 'only 0 or 1', user_message), 1)
            self.assertEqual(http.call_count, 2)
            self.assertEqual(backend.usage()['cache_hits'], 1)
            body = json.loads(http.call_args.args[0].data)
            self.assertNotIn('response_format', body)
            self.assertEqual(body['messages'][0]['content'], 'only 0 or 1')
            self.assertEqual(body['messages'][1]['content'], user_message)
            self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
            self.assertEqual(body['max_tokens'], 8)
            cached = json.loads(next(Path(folder).glob('*.json')).read_text())
            self.assertEqual(cached['raw_content'], ' 1\n')
            http.side_effect = [response('1', finish='length'), response('probably 1')]
            with self.assertRaisesRegex(RuntimeError, 'bounded retries'):
                backend.request('binary_label', 'only 0 or 1', {'source_text': 'different'})
            self.assertEqual(len(list(Path(folder).glob('*.json'))), 1)

    def test_binary_label_parser_rejects_nonlabels(self):
        for text, expected in [('0', 0), ('1', 1), (' 0\n', 0)]:
            self.assertEqual(parse_binary_label(text), expected)
        for text in ('', '2', '01', '1.0', 'true', '答案是1', '0 or 1',
                     '```1```', '{"Decision":1}', '"1"', None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_binary_label(text)
        for value in (True, 1.0, '1', {'Decision': 1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_response('binary_label', value)

    def test_seed_selection_preserves_single_seed_default(self):
        config = {'seeds': [0, 1, 2, 3, 4], 'max_source_chars': 100,
                  'llm': {'provider': 'vllm'}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            for flags, expected in [([], [None]), (['--seed', '3'], [3]),
                                    (['--all-seeds'], [0, 1, 2, 3, 4])]:
                with self.subTest(flags=flags), \
                     patch('sys.argv', ['eval', '--config_filename', str(path), '--dry-run', *flags]), \
                     patch('scripts.eval_qwen3_source.run') as run:
                    main()
                    self.assertEqual([call.args[1] for call in run.call_args_list], expected)
                    self.assertTrue(all(call.args[2] for call in run.call_args_list))
        for seeds in ([], [0, 0], [False], [-1], '01234'):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_source_config(dict(config, seeds=seeds))

    def test_aggregate_uses_per_seed_metrics_and_population_std(self):
        summary = summarize_runs([
            {'seed': 0, 'n_test': 100, 'acc': .5, 'auc': .5, 'f1': .5},
            {'seed': 1, 'n_test': 200, 'acc': 1., 'auc': 1., 'f1': 1.},
        ])
        self.assertEqual(summary['seeds'], [0, 1])
        self.assertEqual(summary['mean'], dict.fromkeys(('acc', 'auc', 'f1'), .75))
        self.assertEqual(summary['std'], dict.fromkeys(('acc', 'auc', 'f1'), .25))
        self.assertEqual(summary['std_ddof'], 0)

    def test_language_specific_prompt_is_sent_and_recorded(self):
        class Backend:
            def request(self, kind, prompt, payload):
                self.prompt = prompt
                self.kind = kind
                self.payload = payload
                return 1
        backend = Backend()
        with tempfile.TemporaryDirectory() as folder:
            evaluate({'prompt_language': 'en'}, backend,
                     [{'source_text': 'a claim with {braces}', 'label': 1}],
                     {'dataset': 'Pheme', 'seed': 0, 'label_counts': {1: 1}}, folder)
            version, prompt = select_prompt({'prompt_language': 'en'})
            self.assertEqual(backend.prompt, prompt)
            self.assertEqual(backend.kind, 'binary_label')
            self.assertEqual(backend.payload, 'Post: a claim with {braces}\nAnswer:')
            self.assertEqual((Path(folder) / 'prompt.txt').read_text(),
                             f'[system]\n{prompt}\n\n[user]\nPost: {{source_text}}\nAnswer:\n')
            run_info = json.loads((Path(folder) / 'run.json').read_text())
            self.assertEqual(run_info['prompt_version'], version)
            self.assertEqual(run_info['user_prompt_template'], 'Post: {source_text}\nAnswer:')
            self.assertNotEqual(prompt, select_prompt({})[1])

    def test_three_metrics_match_ein_hard_label_definition(self):
        metrics = compute_metrics([{'label': y, 'Decision': p}
                                   for y, p in zip([0, 0, 1, 1], [0, 1, 1, 1])])
        self.assertEqual(set(metrics), {'acc', 'auc', 'f1'})
        self.assertEqual(metrics['acc'], .75)
        self.assertEqual(metrics['auc'], .75)
        self.assertEqual(metrics['f1'], .8)
        self.assertIsNone(compute_metrics([{'label': 0, 'Decision': 0}])['auc'])

    def test_only_source_enters_llm_and_results_are_complete(self):
        class Backend:
            def __init__(self):
                self.payloads = []

            def request(self, kind, prompt, payload):
                self.payloads.append(copy.deepcopy(payload))
                return int(payload == '原帖：text1\n答案：')
        records = [{'key': str(i), 'source_text': f'text{i}', 'label': i,
                    'source_id': 'SECRET_ID', 'source_full_sha256': str(i),
                    'original_chars': 5, 'truncated': False} for i in (0, 1)]
        metadata = {'dataset': 'fixture', 'seed': 0, 'label_counts': {0: 1, 1: 1}}
        backend = Backend()
        with tempfile.TemporaryDirectory() as folder:
            result = evaluate({}, backend, records, metadata, folder)
            self.assertEqual(result, {'acc': 1., 'auc': 1., 'f1': 1.})
            self.assertEqual(backend.payloads, ['原帖：text0\n答案：', '原帖：text1\n答案：'])
            root = Path(folder)
            self.assertTrue(json.loads((root / 'status.json').read_text())['complete'])
            self.assertEqual(len((root / 'predictions.jsonl').read_text().splitlines()), 2)
            self.assertTrue((root / 'predictions.csv').exists())
            self.assertNotIn('Reason', (root / 'predictions.csv').read_text())
            self.assertIn('roc_auc_score', json.loads((root / 'metrics.json').read_text())['auc_definition'])
            with self.assertRaisesRegex(ValueError, 'different'):
                evaluate({'changed': 1}, backend, records, metadata, folder)

    def test_cache_and_manifest_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = {'experiment_mode': 'id', 'num_classes': 2, 'seed': 0,
                   'dataset': 'D', 'split': '622', 'k': 10000}
            (root / 'ref.yaml').write_text(yaml.safe_dump(ref))
            config = {'reference_config': 'ref.yaml', 'max_source_chars': 100,
                      'test_cache_root': 'cache/seed_{seed}/test'}
            manifest = {'seed': 0, 'split': '622', 'k_shot': 10000,
                        'test_files': ['a.json'], 'train_files': [], 'val_files': []}
            write_json(root / 'dataset/D/splits/split_622_k10000_seed0.json', manifest)
            post = {'source': {'tweet id': 'a', 'content': 'source', 'label': 1},
                    'comment': [{'content': 'DO NOT EXPOSE THIS REPLY'}]}
            write_json(root / 'dataset/D/source/a.json', post)
            write_json(root / 'cache/seed_0/test/raw/a.json', post)
            (root / 'cache/seed_0/test/processed').mkdir()
            (root / 'cache/seed_0/test/processed/data.pt').write_bytes(b'fixture')
            records, metadata = load_reference_test(config, root)
            self.assertEqual(len(records), 1)
            self.assertNotIn('DO NOT EXPOSE', json.dumps(records))
            self.assertTrue(metadata['cache_root_audit_passed'])
            post['source']['label'] = 0
            write_json(root / 'cache/seed_0/test/raw/a.json', post)
            with self.assertRaisesRegex(ValueError, 'differ'):
                load_reference_test(config, root)

    def test_failure_does_not_emit_final_metrics_or_fabricate_predictions(self):
        class BrokenBackend:
            def request(self, *args):
                raise RuntimeError('fixture failure')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                evaluate({}, BrokenBackend(), [{'source_text': 'sample', 'label': 0}],
                         {'dataset': 'fixture', 'seed': 0, 'label_counts': {0: 1}}, folder)
            root = Path(folder)
            self.assertFalse((root / 'metrics.json').exists())
            self.assertFalse(json.loads((root / 'status.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()

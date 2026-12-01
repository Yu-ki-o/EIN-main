"""PAMAS 独立实验入口：--dry-run 只检查数据/配置，不调用 API。"""
import argparse
import copy
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from model.PAMAS import ChatCompletionBackend, PAMAS
from utils.pamas_data import fingerprint, load_events, write_json


def validate_config(config):
    if config['llm'].get('provider', 'deepseek') not in ('deepseek', 'vllm'):
        raise ValueError('Unsupported LLM provider')
    if config['base_model'] != 'PAMAS' or config['split'] != '622':
        raise ValueError('This runner supports PAMAS with the existing 622 protocol')
    model = config['pamas']
    for name in ('num_auditors', 'profile_size', 'min_group_size', 'max_group_size',
                 'experience_k', 'memory_size'):
        if type(model[name]) is not int or model[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if model['epochs'] < 0 or model['min_group_size'] > model['max_group_size']:
        raise ValueError('Invalid training/group sizes')
    if model['initialization_samples'] is not None and model['initialization_samples'] < 1:
        raise ValueError('initialization_samples must be null or positive')
    if config['llm']['max_retries'] < 0 or config['llm']['max_tokens'] < 1:
        raise ValueError('Invalid LLM retry/token limits')
    # 构造模型只验证结构，不创建 API 客户端或调用服务。
    PAMAS(model, backend=None, seed=config['seed'])


def run(config, seed, dry_run=False, eval_only=False):
    config = copy.deepcopy(config)
    if config['llm'].get('provider') == 'vllm':
        config['llm']['seed'] = seed
    validate_config(config)
    splits, metadata = load_events(config, ROOT, seed)
    counts = {part: len(events) for part, events in splits.items()}
    print(json.dumps({'dataset': config['dataset'], 'seed': seed, 'counts': counts,
                      'manifest': metadata['source_manifest'],
                      'llm': config['llm']['model'], 'dry_run': dry_run}, ensure_ascii=False), flush=True)
    if dry_run:
        return counts
    output = ROOT / config['output_dir'] / f'seed_{seed}'
    run_id = fingerprint({'config': config, 'seed': seed,
                          'data_fingerprint': metadata['data_fingerprint']})
    manifest_path = output / 'run.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        if saved['run_id'] != run_id:
            raise ValueError('Output directory belongs to different data/config; change output_dir')
    elif eval_only:
        raise FileNotFoundError('No existing run manifest for --eval-only')
    checkpoint_path = output / 'best_state.json'
    if eval_only and not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    backend = ChatCompletionBackend(config['llm'], output / 'api_cache')
    write_json(manifest_path, {'run_id': run_id, 'config': config, 'seed': seed,
                               'split_metadata': metadata})
    model = PAMAS(config['pamas'], backend, seed)
    try:
        if eval_only:
            model.load_state_dict(json.loads(checkpoint_path.read_text(encoding='utf-8')))
        else:
            history = model.fit(splits['train'], splits['val'], checkpoint_path)
            write_json(output / 'history.json', history)
        # test 只在选定验证集最佳状态后评估，不参与经验、置信度或拓扑更新。
        metrics, predictions = model.evaluate(splits['test'])
        write_json(output / 'test_predictions.json', [dict(p, label=e.label)
                   for p, e in zip(predictions, splits['test'])])
        write_json(output / 'test_metrics.json', metrics)
        print(json.dumps({'seed': seed, 'test': metrics}, ensure_ascii=False), flush=True)
        return metrics
    finally:
        write_json(output / 'api_usage_latest.json', backend.usage())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_filename', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    path = Path(args.config_filename)
    if not path.is_absolute():
        path = ROOT / path
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    seeds = [args.seed] if args.seed is not None else config['seeds']
    results = [run(config, seed, args.dry_run, args.eval_only) for seed in seeds]
    if not args.dry_run:
        summary = {'seeds': seeds, 'runs': results,
                   'mean': {k: statistics.mean(r[k] for r in results) for k in results[0]},
                   'std': {k: statistics.pstdev(r[k] for r in results) for k in results[0]}}
        suffix = '_'.join(map(str, seeds))
        write_json(ROOT / config['output_dir'] / f'summary_seeds_{suffix}.json', summary)


if __name__ == '__main__':
    main()

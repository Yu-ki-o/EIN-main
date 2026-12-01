"""仅原帖输入的 Qwen3 零样本分类；严格复用参考配置测试集及 EIN 指标。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import json
from pathlib import Path
import statistics
import sys

import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.PAMAS import ChatCompletionBackend
from utils.pamas_data import fingerprint, write_json


# 在查看测试预测前固定提示词；不检索、不使用标注示例或跨样本经验。
PROMPT_VERSION = 'source_only_zh_v3_vanilla'
SYSTEM_PROMPT = '''请判断以下原帖是否为谣言。
标签：0=非谣言，1=谣言。
必须选择一个标签，只输出0或1，不要输出解释或其他文字。'''

ENGLISH_SYSTEM_PROMPT = '''Classify the following original post as rumor or non-rumor.
Labels: 0 = non-rumor, 1 = rumor.
Choose one label. Output only 0 or 1, without explanation or additional text.'''

# 任务适配的 Vanilla 提示词，并非论文提示词的逐字复刻。
USER_PROMPT_TEMPLATES = {
    'ch': '原帖：{source_text}\n答案：',
    'en': 'Post: {source_text}\nAnswer:',
}


def select_prompt(config):
    language = config.get('prompt_language', 'ch')
    if language == 'ch':
        return PROMPT_VERSION, SYSTEM_PROMPT
    if language == 'en':
        return 'source_only_en_v3_vanilla', ENGLISH_SYSTEM_PROMPT
    raise ValueError('prompt_language must be ch or en')


def validate_source_config(config):
    if config['llm'].get('provider') != 'vllm':
        raise ValueError('Source-only experiment requires the requested local vLLM backend')
    if int(config['max_source_chars']) < 1:
        raise ValueError('max_source_chars must be positive')
    if type(config.get('workers', 1)) is not int or config.get('workers', 1) < 1:
        raise ValueError('workers must be a positive integer')
    select_prompt(config)
    if 'seeds' in config:
        seeds = config['seeds']
        if (not isinstance(seeds, list) or not seeds
                or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(seeds) != len(set(seeds))):
            raise ValueError('seeds must be a nonempty list of unique nonnegative integers')


def root_record(path, key, max_chars):
    source = json.loads(Path(path).read_text(encoding='utf-8'))['source']
    if type(source['label']) is not int or source['label'] not in (0, 1):
        raise ValueError(f'Expected binary integer label in {path}')
    if not isinstance(source['content'], str):
        raise ValueError(f'Expected source content string in {path}')
    text = source['content']
    return {'key': key, 'source_id': str(source['tweet id']), 'source_text': text[:max_chars],
            'source_full_sha256': fingerprint(text), 'label': source['label'],
            'original_chars': len(text), 'truncated': len(text) > max_chars}


def load_reference_test(config, root=ROOT, seed=None):
    root = Path(root)
    reference_path = root / config['reference_config']
    reference = yaml.safe_load(reference_path.read_text(encoding='utf-8'))
    if reference.get('experiment_mode', 'id') != 'id' or reference['num_classes'] != 2:
        raise ValueError('This baseline supports binary in-distribution evaluation only')
    if reference.get('eval_only') or reference.get('early_test_root'):
        raise ValueError('Explicit early-detection config requires a separate test manifest')
    seed = reference['seed'] if seed is None else seed
    dataset = reference['dataset']
    manifest_path = root / 'dataset' / dataset / 'splits' / (
        f"split_{reference['split']}_k{reference['k']}_seed{seed}.json")
    # 仅接受已生成的 manifest，禁止重新随机切分测试集。
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest['seed'], manifest['split'], manifest['k_shot']) != (
            seed, reference['split'], reference['k']):
        raise ValueError('Reference config and split manifest disagree')
    names = manifest['test_files']
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate test files')
    if set(names) & (set(manifest['train_files']) | set(manifest['val_files'])):
        raise ValueError('Test split overlaps train/validation')
    source_dir = root / 'dataset' / dataset / 'source'
    if any(Path(name).name != name for name in names):
        raise ValueError('Invalid test filename')
    records = [root_record(source_dir / name, name, config['max_source_chars']) for name in names]
    # 当前参考模型会优先复用 processed cache；必须核对实际缓存中的测试原帖。
    cache_root = root / config['test_cache_root'].format(seed=seed)
    raw_dir = cache_root / 'raw'
    cache_files = sorted(raw_dir.glob('*.json'))
    if not cache_files or not (cache_root / 'processed' / 'data.pt').is_file():
        raise FileNotFoundError(f'Reference test cache is incomplete: {cache_root}')
    cached = [root_record(path, path.name, config['max_source_chars']) for path in cache_files]
    def identities(items):
        return Counter((r['source_id'], r['source_full_sha256'], r['label']) for r in items)
    if identities(records) != identities(cached):
        raise ValueError('Cached test roots/labels differ from manifest; cannot claim matched test evaluation')
    metadata = {'reference_config': str(reference_path), 'reference_config_snapshot': reference,
                'seed': seed, 'dataset': dataset, 'split_manifest': str(manifest_path),
                'test_cache_root': str(cache_root), 'cache_root_audit_passed': True,
                'test_files': names, 'test_fingerprint': fingerprint(records),
                'n_test': len(records), 'label_counts': dict(Counter(r['label'] for r in records)),
                'truncated_count': sum(r['truncated'] for r in records)}
    return records, metadata


def compute_metrics(records):
    truth = [r['label'] for r in records]
    prediction = [r['Decision'] for r in records]
    return {'acc': float(accuracy_score(truth, prediction)),
            'auc': float(roc_auc_score(truth, prediction)) if len(set(truth)) == 2 else None,
            'f1': float(f1_score(truth, prediction, pos_label=1, zero_division=0))}


def evaluate(config, backend, records, metadata, output):
    output = Path(output)
    prompt_version, system_prompt = select_prompt(config)
    user_template = USER_PROMPT_TEMPLATES[config.get('prompt_language', 'ch')]
    run_info = {'config': config, 'test': metadata, 'prompt_version': prompt_version,
                'system_prompt': system_prompt, 'input_fields': ['source_text'],
                'user_prompt_template': user_template,
                'response_format': 'plain text: 0 or 1',
                'auc_definition': 'roc_auc_score(y_true, predicted_class); matches EIN_trainer.test',
                'positive_class': '1=rumor', 'training': 'zero-shot; no demonstrations or experience'}
    run_id = fingerprint(run_info)
    run_path = output / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text())['run_id'] != run_id:
        raise ValueError('Existing output has different data/config/prompt; use a new output_dir')
    write_json(run_path, dict(run_info, run_id=run_id))
    write_json(output / 'status.json', {'complete': False, 'completed': 0, 'expected': len(records)})
    output.joinpath('prompt.txt').write_text(
        f'[system]\n{system_prompt}\n\n[user]\n{user_template}\n', encoding='utf-8')
    results = []
    def classify(record):
        label = backend.request('binary_label', system_prompt,
                                user_template.format(source_text=record['source_text']))
        return dict(record, Decision=label)
    # 断点通过内容寻址响应缓存恢复，不将错误/缺失输出默认为某一类别。
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as handle, \
            ThreadPoolExecutor(max_workers=config.get('workers', 1)) as executor:
        try:
            workers = config.get('workers', 1)
            for start in range(0, len(records), workers):
                # 有界提交；失败时最多等待当前批次，不继续请求整份测试集。
                for i, result in enumerate(executor.map(classify, records[start:start + workers]), start=start):
                    handle.write(json.dumps(result, ensure_ascii=False) + '\n')
                    handle.flush()
                    results.append(result)
                    if (i + 1) % 25 == 0 or i + 1 == len(records):
                        print(f'Source-only Qwen3: {i + 1}/{len(records)}', flush=True)
        except Exception:
            write_json(output / 'status.json', {'complete': False, 'completed': len(results),
                                               'expected': len(records)})
            raise
    metrics = compute_metrics(results)
    counts = {'n_test': len(records), 'n_predictions': len(results),
              'prediction_counts': dict(Counter(r['Decision'] for r in results)),
              'label_counts': metadata['label_counts'],
              'confusion_matrix_labels_0_1': confusion_matrix(
                  [r['label'] for r in results], [r['Decision'] for r in results], labels=[0, 1]).tolist()}
    write_json(output / 'metrics.json', dict(metrics, **counts,
                                            auc_definition=run_info['auc_definition']))
    with (output / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    text = (f"Dataset: {metadata['dataset']} | seed: {metadata['seed']} | n: {len(records)}\n"
            f"Accuracy: {metrics['acc']:.6f}\nAUC (hard labels, EIN-compatible): {metrics['auc']}\n"
            f"F1 (rumor=1): {metrics['f1']:.6f}\n")
    (output / 'summary.txt').write_text(text, encoding='utf-8')
    write_json(output / 'status.json', {'complete': True, 'completed': len(results), 'expected': len(records)})
    print(text, flush=True)
    return metrics


def run(config, seed=None, dry_run=False):
    records, metadata = load_reference_test(config, seed=seed)
    config = copy.deepcopy(config)
    # seeds 只控制调度，单次运行身份与是否批量运行无关。
    config.pop('seeds', None)
    config['llm']['seed'] = metadata['seed']
    print(json.dumps({k: metadata[k] for k in ('dataset', 'seed', 'n_test', 'label_counts',
                      'truncated_count', 'cache_root_audit_passed')}, ensure_ascii=False), flush=True)
    if dry_run:
        return metadata
    output = ROOT / config['output_dir'] / f"seed_{metadata['seed']}"
    backend = ChatCompletionBackend(config['llm'], output / 'api_cache')
    try:
        metrics = evaluate(config, backend, records, metadata, output)
        return {'seed': metadata['seed'], 'n_test': metadata['n_test'], **metrics}
    finally:
        write_json(output / 'api_usage_latest.json', backend.usage())


def summarize_runs(results):
    # 按种子统计均值和总体标准差，不混合重叠测试集中的逐条预测。
    summary = {'seeds': [r['seed'] for r in results], 'runs': results,
               'std_ddof': 0, 'mean': {}, 'std': {}}
    for metric in ('acc', 'auc', 'f1'):
        values = [r[metric] for r in results]
        summary['mean'][metric] = statistics.mean(values) if None not in values else None
        summary['std'][metric] = statistics.pstdev(values) if None not in values else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_filename', default='configs/EIN/DRWeibo_Qwen3_SourceOnly.yaml')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--seed', type=int, help='默认使用 reference_config 中的 seed')
    group.add_argument('--all-seeds', action='store_true', help='顺序运行配置中的全部 seeds')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config_filename).read_text(encoding='utf-8'))
    validate_source_config(config)
    if args.all_seeds and not config.get('seeds'):
        parser.error('--all-seeds requires seeds in the config')
    seeds = config['seeds'] if args.all_seeds else [args.seed]
    results = [run(config, seed, args.dry_run) for seed in seeds]
    if not args.dry_run:
        summary = summarize_runs(results)
        suffix = '_'.join(map(str, summary['seeds']))
        write_json(ROOT / config['output_dir'] / f'summary_seeds_{suffix}.json', summary)


if __name__ == '__main__':
    main()

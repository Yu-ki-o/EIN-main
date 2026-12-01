"""PAMAS 原始文本适配；不读取图缓存、立场标签或根帖类别作为特征。"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import statistics


STAT_KEYS = (
    'source_length', 'reply_count', 'mean_reply_length', 'std_reply_length',
    'max_reply_length', 'min_reply_length', 'unique_reply_ratio',
    'url_count', 'question_count', 'exclamation_count',
)
SEMANTIC_KEYS = (
    'sentiment_polarity', 'sentiment_intensity', 'subjectivity',
    'source_reply_stance_consistency', 'argument_coherence', 'lexical_diversity',
    'hedging_language', 'extreme_language', 'clickbait_patterns', 'claim_verifiability',
)
FEATURE_KEYS = STAT_KEYS + SEMANTIC_KEYS


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')
    temporary.replace(path)


@dataclass(frozen=True)
class Event:
    key: str
    label: int
    evidence: dict
    statistics: dict


def event_from_post(key, post, max_replies=64, max_text_chars=12000):
    if max_replies < 0 or max_text_chars < 1:
        raise ValueError('Invalid text truncation limits')
    source = post['source']
    if source['label'] not in (0, 1):
        raise ValueError(f'{key}: expected binary label')
    text = str(source['content'])
    replies = [str(c.get('content', '')) for c in post.get('comment', [])]
    lengths = list(map(len, replies))
    combined = '\n'.join([text] + replies)
    stats = dict(zip(STAT_KEYS, [
        len(text), len(replies), statistics.mean(lengths) if lengths else 0,
        statistics.pstdev(lengths) if lengths else 0, max(lengths, default=0),
        min(lengths, default=0), len(set(replies)) / max(1, len(replies)),
        len(re.findall(r'https?://', combined)),
        combined.count('?') + combined.count('？'),
        combined.count('!') + combined.count('！'),
    ]))
    # 只允许 content 进入语义分析。label/state/stance_label/theme 均不传给 LLM。
    excerpt = text[:max_text_chars]
    budget = max_text_chars - len(excerpt)
    selected = []
    for reply in replies[:max_replies]:
        if budget <= 0:
            break
        selected.append(reply[:budget])
        budget -= len(selected[-1])
    evidence = {'source_text': excerpt, 'reply_texts': selected,
                'text_truncated': len(excerpt) < len(text)
                or selected != replies}
    return Event(key, int(source['label']), evidence, stats)


def load_events(config, root, seed):
    """优先按已有 manifest 文件顺序读取；没有时复用 EIN 622 的排序/打乱规则。"""
    root = Path(root)
    source_dir = root / config['source_dir']
    manifest_path = root / config['split_manifest'].format(seed=seed)
    files = sorted(p.name for p in source_dir.iterdir() if p.is_file())
    if not files:
        raise ValueError(f'No source data in {source_dir}')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('seed') != seed or manifest.get('split') != '622':
            raise ValueError('Split manifest seed/split does not match config')
        if manifest.get('k_shot') != config['k']:
            raise ValueError('Split manifest k_shot does not match config')
        if not all(f'{part}_files' in manifest for part in ('train', 'val', 'test')):
            raise ValueError('Manifest requires filename lists to disambiguate duplicate post IDs')
        split_files = {part: manifest[f'{part}_files'] for part in ('train', 'val', 'test')}
    else:
        random.Random(seed).shuffle(files)
        n = len(files)
        split_files = {'train': files[:int(n * .6)],
                       'val': files[int(n * .6):int(n * .8)],
                       'test': files[int(n * .8):]}
        counts = {0: 0, 1: 0}
        kept = []
        for name in split_files['train']:
            label = json.loads((source_dir / name).read_text(encoding='utf-8'))['source']['label']
            if label not in counts:
                raise ValueError('Expected binary labels')
            if counts[label] < config['k']:
                kept.append(name)
                counts[label] += 1
        split_files['train'] = kept
    flat = [name for names in split_files.values() for name in names]
    if len(flat) != len(set(flat)):
        raise ValueError('Duplicate files or overlap between data splits')
    if any(Path(name).name != name or name not in files for name in flat):
        raise ValueError('Missing or invalid source filename in manifest')
    splits = {}
    for part, names in split_files.items():
        if not names:
            raise ValueError(f'{part} split is empty')
        splits[part] = [event_from_post(
            name, json.loads((source_dir / name).read_text(encoding='utf-8')),
            config['max_replies'], config['max_text_chars']) for name in names]
    metadata = {'dataset': config['dataset'], 'seed': seed, 'split': '622',
                'source_manifest': str(manifest_path) if manifest_path.exists() else None,
                'files': split_files,
                'data_fingerprint': fingerprint({part: [e.__dict__ for e in events]
                                                 for part, events in splits.items()})}
    return splits, metadata

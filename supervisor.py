import torch
from utils.tools import get_obj_from_str
import copy
import hashlib
import os
import re
from utils.word2vec import *
from utils.dataloader import *
from utils.ood_runtime import (
    prepare_ood, ood_cache_token, ood_word2vec_path,
    ood_training_sentences, write_ood_provenance,
)
from utils.ood_splits import materialize_ood_posts
from model.EIN_ResGCN import ResGCN
from model.EIN_ResGCN_Uncertainty import ResGCN_Uncertainty
from model.EIN_BiGCN import BiGCN
from model.EIN_BiGCN_Uncertainty import BiGCN_Uncertainty
from model.ResGCN_StateAuxSameDiff import ResGCN_StateAuxSameDiff
from model.BiGCN_StateAuxSameDiff import BiGCN_StateAuxSameDiff
from model.EIN_ResGCN_SameDiffFusion import EINResGCNSameDiffFusion
from model.EIN_BiGCN_SameDiffFusion import EINBiGCNSameDiffFusion
from model.BiGCN_UncertaintySemanticChange import BiGCN_UncertaintySemanticChange
from model.BiGCN_RevisionAwareSemanticChange import (
    BiGCN_RevisionAwareSemanticChange,
)
from model.ResGCN_UncertaintySemanticChange import ResGCN_UncertaintySemanticChange
from model.ResGCN_RevisionAwareSemanticChange import (
    ResGCN_RevisionAwareSemanticChange,
)
from model.DualBackboneOnly import BiGCN_BackboneOnly, ResGCN_BackboneOnly
from model.EIN_StanceGuidedGAT import StanceGuidedGAT
from model.GCN_UncertaintySemanticChange import GCN_UncertaintySemanticChange
from model.GIN_UncertaintySemanticChange import GIN_UncertaintySemanticChange
from model.KAGNN_UncertaintySemanticChange import KAGNN_UncertaintySemanticChange
from model.DepthAwareGraphTransformer import DepthAwareGraphTransformer
from model.P2T3 import P2T3
from model.SEEGraphMAE import SEEGraphMAE
from model.KAGNN import KAGNN
from model.SHPA import SHPA
from model.LIRS import LIRSGIN
from model.NEGT import NEGT
from model.EBGCN import EBGCN, EBGCNResGCN
from model.kpg import KPG, KPGTrainer
from model.LIRS_EBGCN import LIRSEBGCN
from model.EBGCN_ResGCN_StateAuxSameDiff import (
    EBGCNResGCNStateAuxSameDiff,
)
from model.EBGCN_BiGCN_StateAuxSameDiff import (
    EBGCNBiGCNStateAuxSameDiff,
)
from model.RAGCL_baselines import RAGCLBiGCN, RAGCLResGCN
from model.GCN import GCN
from model.DIGNN import DIGNN
from model.StanceClusterGAT import StanceClusterGAT
from model.NodeIGM import NodeIGM
from model.GroupGain import GroupGain
from trainer.GroupGain_trainer import GroupGainTrainer
from model.StancePath import StancePath
from trainer.StancePath_trainer import StancePathTrainer
from trainer.EIN_trainer import EINTrainer
from trainer.LIRS_trainer import LIRSTrainer
from trainer.NEGT_trainer import NEGTTrainer
from trainer.EBGCN_trainer import EBGCNTrainer
from trainer.LIRS_EBGCN_trainer import LIRSEBGCNTrainer
from trainer.EBGCN_StateAuxSameDiff_trainer import (
    EBGCNStateAuxSameDiffTrainer,
)
from trainer.RAGCL_trainer import RAGCLTrainer
from trainer.SEEGraphMAE_trainer import SEEGraphMAETrainer
from train_tcsr import run_seed as run_tcsr_seed




def resolve_device(args):
    requested = str(getattr(args, 'device', 'cpu')).strip().lower()
    if requested.isdigit():
        requested = 'cuda:{}'.format(requested)
    elif requested.startswith('gpu') and requested[3:].isdigit():
        requested = 'cuda:{}'.format(requested[3:])
    elif requested.startswith('cuda') and requested[4:].isdigit():
        requested = 'cuda:{}'.format(requested[4:])

    if requested.startswith('cuda'):
        if not torch.cuda.is_available():
            device_nodes = [
                path
                for path in (
                    '/dev/nvidia0',
                    '/dev/nvidiactl',
                    '/dev/nvidia-uvm',
                )
                if os.path.exists(path)
            ]
            raise RuntimeError(
                'CUDA was requested ({}) but PyTorch cannot access a GPU. '
                'torch={} was built with CUDA {}, visible device count={}, '
                'mapped NVIDIA device nodes={}. This usually means the job or '
                'container was started without GPU device passthrough. Refusing '
                'to silently fall back to CPU.'.format(
                    requested,
                    torch.__version__,
                    torch.version.cuda,
                    torch.cuda.device_count(),
                    device_nodes,
                )
            )
        # torch.cuda.set_device() requires an explicit device index. A bare
        # "cuda" means the first device visible to this process.
        device = torch.device(
            'cuda:0' if requested == 'cuda' else requested
        )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                'Requested {}, but only {} CUDA device(s) are visible.'.format(
                    requested,
                    torch.cuda.device_count(),
                )
            )
        torch.cuda.set_device(device)
        allow_tf32 = bool(getattr(args, 'allow_tf32', True))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        if allow_tf32:
            torch.set_float32_matmul_precision('high')
        return device

    if requested != 'cpu':
        raise ValueError('Unsupported device: {}'.format(requested))
    return torch.device('cpu')


def build_text_encoder(args, device, label_source_path):
    is_ood = getattr(args, 'experiment_mode', 'id') == 'ood'
    if is_ood:
        prepare_ood(args)
    if args.word_embedding == 'word2vec':
        configured_model_path = getattr(args, 'word2vec_model_path', None)
        if is_ood:
            model_path = str(ood_word2vec_path(args))
        elif configured_model_path is not None and str(configured_model_path).strip():
            model_path = os.path.expanduser(str(configured_model_path).strip())
        else:
            model_path = os.path.join(
                'word2vec',
                f'w2v_{args.dataset}_{args.tokenize_mode}_{args.vector_size}.model',
            )

        if not os.path.exists(model_path):
            model_dir = os.path.dirname(model_path)
            if model_dir:
                os.makedirs(model_dir, exist_ok=True)
            sentences = (ood_training_sentences(args, word_tokenizer) if is_ood else
                         collect_sentences(label_source_path, args.language, args.tokenize_mode))
            w2v_model = train_word2vec(sentences, args.vector_size, args.seed)
            w2v_model.save(model_path)

        encoder = Embedding(model_path, args.language, args.tokenize_mode)
    elif args.word_embedding == 'multilingual-e5-base':
        encoder = MultilingualE5Embedding(
            model_name=getattr(args, 'e5_model_name', 'intfloat/multilingual-e5-base'),
            device=device,
            max_length=getattr(args, 'e5_max_length', 128),
            batch_size=getattr(args, 'e5_batch_size', 64),
            local_files_only=getattr(args, 'e5_local_files_only', False)
        )
        args.in_feats = encoder.embedding_dim
        if is_ood:
            args._ood_embedding_dim = encoder.embedding_dim
    else:
        raise ValueError('Unsupported word_embedding: {}'.format(args.word_embedding))

    return encoder


def parse_ood_source_datasets(args):
    source_datasets = getattr(args, 'ood_source_datasets', [])
    if source_datasets is None:
        source_datasets = []
    if isinstance(source_datasets, str):
        source_datasets = [dataset.strip() for dataset in source_datasets.split(',') if dataset.strip()]
    return source_datasets


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {'1', 'true', 'yes', 'y', 'on'}:
            return True
        if value in {'0', 'false', 'no', 'n', 'off'}:
            return False
    return bool(value)


def _safe_cache_part(value):
    value = str(value).strip()
    value = re.sub(r'[^A-Za-z0-9_.-]+', '-', value)
    value = value.strip('.-_')
    return value or 'none'


def _graph_dataset_cache_part(args):
    base_model = str(getattr(args, 'base_model', '')).strip()
    if base_model == 'SHPA':
        # Same serialized features, edges and stance labels as previous GCN runs.
        return 'resgcn-tree'
    if base_model == 'P2T3':
        return 'p2t3-tree'
    if base_model == 'StanceGuidedGAT':
        backbone = str(
            getattr(args, 'stance_gat_backbone', 'bigcn')
        ).strip().lower()
        if backbone == 'bigcn':
            return 'stance-guided-gat-tree-v1'
        if backbone == 'resgcn':
            return 'stance-guided-gat-resgcn-tree-v1'
        raise ValueError(
            'stance_gat_backbone must be "bigcn" or "resgcn", got {!r}.'.format(
                backbone
            )
        )
    if base_model == 'LIRS_EBGCN':
        backbone = str(
            getattr(args, 'lirs_ebgcn_backbone', 'bigcn')
        ).strip().lower()
        if backbone == 'bigcn':
            return 'tree'
        if backbone == 'resgcn':
            return 'resgcn-tree'
        raise ValueError(
            'lirs_ebgcn_backbone must be "bigcn" or "resgcn", got {!r}.'.format(
                backbone
            )
        )
    if base_model in {
        'BiGCN',
        'BiGCN_Uncertainty',
        'BiGCN_StateAuxSameDiff',
        'BiGCN_SameDiffFusion',
        'BiGCN_UncertaintySemanticChange',
        'BiGCN_RevisionAwareSemanticChange',
        'BiGCN_StaticDynamicSemanticChange',
        'BiGCN_BackboneOnly',
        'DepthAwareGraphTransformer',
        'P2T3',
        'LIRS',
        'EBGCN',
        'KPG',
        'EBGCN_BiGCN_StateAuxSameDiff',
    }:
        return 'tree'
    if base_model in {
        'ResGCN',
        'ResGCN_Uncertainty',
        'ResGCN_StateAuxSameDiff',
        'ResGCN_SameDiffFusion',
        'ResGCN_UncertaintySemanticChange',
        'ResGCN_RevisionAwareSemanticChange',
        'ResGCN_StaticDynamicSemanticChange',
        'ResGCN_BackboneOnly',
        'GCN_UncertaintySemanticChange',
        'GIN_UncertaintySemanticChange',
        'KAGNN_UncertaintySemanticChange',
        'SEEGraphMAE',
        'KAGNN',
        'NEGT',
        'TCSR',
        'EBGCN_ResGCN',
        'EBGCN_ResGCN_StateAuxSameDiff',
        'RAGCL_ResGCN',
        'RAGCL_BiGCN',
        'Plain_ResGCN',
        'Plain_BiGCN',
        'Plain_GCN',
        'DIGNN',
        'StanceClusterGAT',
        'NodeIGM',
        'GroupGain',
        'StancePath',
    }:
        return 'resgcn-tree'
    return base_model or 'unknown'


def _requires_ragcl_centrality(args):
    """Return whether processed graphs must include RAGCL centrality values."""
    return (
        str(getattr(args, 'base_model', '')).strip()
        in {'RAGCL_ResGCN', 'RAGCL_BiGCN'}
        and _as_bool(getattr(args, 'use_unsup_loss', False))
    )


def get_dataset_cache_name(args):
    if getattr(args, 'experiment_mode', 'id') == 'ood':
        prepare_ood(args)
    word_embedding = str(getattr(args, 'word_embedding', 'unknown')).strip()
    parts = [
        'mode-{}'.format(getattr(args, 'experiment_mode', 'id')),
        'graph-{}'.format(_graph_dataset_cache_part(args)),
        'emb-{}'.format(word_embedding),
        'lang-{}'.format(getattr(args, 'language', 'unknown')),
        'hop-{}'.format(getattr(args, 'max_hop', 'na')),
        'centrality-{}'.format(getattr(args, 'centrality', 'PageRank')),
    ]

    # Plain and RAGCL baselines share the same ResGCN tree format, but only
    # RAGCL can serialize per-node centrality. Keep RAGCL caches separate
    # without changing the long-established cache keys of other models.
    if str(getattr(args, 'base_model', '')).strip() in {
        'RAGCL_ResGCN',
        'RAGCL_BiGCN',
    }:
        parts.append(
            'ragcl-centrality-{}'.format(_requires_ragcl_centrality(args))
        )

    if _graph_dataset_cache_part(args) in {
        'resgcn-tree',
        'stance-guided-gat-resgcn-tree-v1',
    }:
        parts.append(
            'undir-{}'.format(_as_bool(getattr(args, 'undirected', False)))
        )

    if word_embedding == 'word2vec':
        parts.extend(
            [
                'tok-{}'.format(getattr(args, 'tokenize_mode', 'unknown')),
                'vec-{}'.format(getattr(args, 'vector_size', 'unknown')),
            ]
        )
    elif word_embedding == 'multilingual-e5-base':
        parts.extend(
            [
                'e5-{}'.format(
                    getattr(
                        args,
                        'e5_model_name',
                        'intfloat/multilingual-e5-base',
                    )
                ),
                'maxlen-{}'.format(getattr(args, 'e5_max_length', 128)),
            ]
        )

    if str(getattr(args, 'experiment_mode', 'id')).strip() == 'strict_ood':
        parts.extend(
            [
                'sources-{}'.format('-'.join(parse_ood_source_datasets(args))),
                'val-{}'.format(getattr(args, 'ood_val_domain', 'source')),
            ]
        )

    if getattr(args, 'experiment_mode', 'id') == 'ood':
        parts.append('manifest-{}'.format(ood_cache_token(args)))

    return '__'.join(_safe_cache_part(part) for part in parts)


def dataset_paths(args, dataset):
    label_source_path = os.path.join('dataset', dataset, 'source')
    label_dataset_path = os.path.join(
        'dataset',
        dataset,
        'dataset_cache',
        get_dataset_cache_name(args),
        'split_{}_k{}'.format(
            _safe_cache_part(getattr(args, 'split', 'unknown')),
            _safe_cache_part(getattr(args, 'k', 'unknown')),
        ),
        'seed_{}'.format(args.seed)
    )
    return label_source_path, label_dataset_path


def _split_dataset_paths(label_dataset_path):
    return (
        os.path.join(label_dataset_path, 'train'),
        os.path.join(label_dataset_path, 'val'),
        os.path.join(label_dataset_path, 'test'),
    )


def _processed_split_ready(path):
    return (
        os.path.isdir(os.path.join(path, 'raw'))
        and os.path.isfile(os.path.join(path, 'processed', 'data.pt'))
    )


def _reuse_dataset_cache_enabled(args):
    if _as_bool(getattr(args, 'rebuild_dataset_cache', False)):
        return False
    if _as_bool(getattr(args, 'force_rebuild_dataset_cache', False)):
        return False
    return _as_bool(getattr(args, 'reuse_dataset_cache', True), default=True)


def load_cached_experiment_datasets(args, text_encoder, label_dataset_path):
    if not _reuse_dataset_cache_enabled(args):
        return None

    train_path, val_path, test_path = _split_dataset_paths(label_dataset_path)
    paths = (train_path, val_path, test_path)
    if not all(_processed_split_ready(path) for path in paths):
        return None

    print(
        'Seed {} | Reusing processed dataset cache: {}'.format(
            args.seed,
            label_dataset_path,
        ),
        flush=True,
    )
    return tuple(load_graph_dataset(args, path, text_encoder) for path in paths)


def split_manifest_path(args, dataset):
    filename = 'split_{}_k{}_seed{}.json'.format(
        args.split,
        args.k,
        args.seed,
    )
    return os.path.join('dataset', dataset, 'splits', filename)


def split_and_get_paths(args, dataset):
    label_source_path, label_dataset_path = dataset_paths(args, dataset)
    split_dataset(
        label_source_path,
        label_dataset_path,
        k_shot=args.k,
        split=args.split,
        seed=args.seed,
        split_manifest_path=split_manifest_path(args, dataset),
    )
    train_path = os.path.join(label_dataset_path, 'train')
    val_path = os.path.join(label_dataset_path, 'val')
    test_path = os.path.join(label_dataset_path, 'test')
    return train_path, val_path, test_path


def build_id_paths(args):
    label_source_path, label_dataset_path = dataset_paths(args, args.dataset)
    train_post, val_post, test_post = build_split_posts(
        label_source_path,
        args.k,
        args.split,
        seed=args.seed,
        split_manifest_path=split_manifest_path(args, args.dataset),
    )
    return write_split_posts(label_dataset_path, train_post, val_post, test_post)


def build_strict_ood_paths(args):
    target_source_path, target_dataset_path = dataset_paths(args, args.dataset)
    target_train_post, target_val_post, target_test_post = build_split_posts(
        target_source_path,
        args.k,
        args.split,
        seed=args.seed,
        split_manifest_path=split_manifest_path(args, args.dataset),
    )

    source_datasets = parse_ood_source_datasets(args)
    if len(source_datasets) < 2:
        raise ValueError('Strict OOD expects at least two source datasets in ood_source_datasets.')
    if args.dataset in source_datasets:
        raise ValueError('Strict OOD source datasets must not include target dataset {}.'.format(args.dataset))

    source_train_post = []
    source_val_post = []
    for domain_id, source_dataset in enumerate(source_datasets):
        source_path = os.path.join('dataset', source_dataset, 'source')
        train_post, val_post, _ = build_split_posts(
            source_path,
            args.k,
            args.split,
            seed=args.seed,
            split_manifest_path=split_manifest_path(args, source_dataset),
        )
        source_train_post.extend(assign_domain_id(train_post, domain_id))
        source_val_post.extend(assign_domain_id(val_post, domain_id))

    train_post = strict_balanced_sample_posts(source_train_post, target_train_post)
    val_domain = getattr(args, 'ood_val_domain', 'source')
    if val_domain == 'source':
        val_post = strict_balanced_sample_posts(source_val_post, target_val_post)
    elif val_domain == 'target':
        val_post = target_val_post
    else:
        raise ValueError('Unsupported ood_val_domain: {}'.format(val_domain))

    print('Strict OOD target train counts: {}'.format(post_class_counts(target_train_post)))
    print('Strict OOD sampled train counts: {}'.format(post_class_counts(train_post)))
    print('Strict OOD target val counts: {}'.format(post_class_counts(target_val_post)))
    print('Strict OOD selected val counts: {}'.format(post_class_counts(val_post)))
    print('Strict OOD target test counts: {}'.format(post_class_counts(target_test_post)))

    return write_split_posts(target_dataset_path, train_post, val_post, target_test_post)


def load_graph_dataset(args, path, text_encoder):
    if args.base_model == 'SHPA':
        return ResGCNTreeDataset(
            path, args.word_embedding, text_encoder, args.undirected, args=args,
        )
    if args.base_model == 'StanceGuidedGAT':
        backbone = str(
            getattr(args, 'stance_gat_backbone', 'bigcn')
        ).strip().lower()
        if backbone == 'resgcn':
            return ResGCNTreeDataset(
                path,
                args.word_embedding,
                text_encoder,
                args.undirected,
                args=args,
            )
        if backbone == 'bigcn':
            return TreeDataset(
                path,
                args.word_embedding,
                text_encoder,
                args=args,
            )
        raise ValueError(
            'stance_gat_backbone must be "bigcn" or "resgcn", got {!r}.'.format(
                backbone
            )
        )
    if args.base_model == 'LIRS_EBGCN':
        backbone = str(
            getattr(args, 'lirs_ebgcn_backbone', 'bigcn')
        ).strip().lower()
        if backbone == 'resgcn':
            return ResGCNTreeDataset(
                path,
                args.word_embedding,
                text_encoder,
                args.undirected,
                args=args,
            )
        if backbone == 'bigcn':
            return TreeDataset(
                path, args.word_embedding, text_encoder, args=args
            )
        raise ValueError(
            'lirs_ebgcn_backbone must be "bigcn" or "resgcn", got {!r}.'.format(
                backbone
            )
        )
    if args.base_model in [
        'ResGCN',
        'ResGCN_Uncertainty',
        'ResGCN_StateAuxSameDiff',
        'ResGCN_SameDiffFusion',
        'ResGCN_UncertaintySemanticChange',
        'ResGCN_RevisionAwareSemanticChange',
        'ResGCN_StaticDynamicSemanticChange',
        'ResGCN_BackboneOnly',
        'GCN_UncertaintySemanticChange',
        'GIN_UncertaintySemanticChange',
        'KAGNN_UncertaintySemanticChange',
        'SEEGraphMAE',
        'KAGNN',
        'NEGT',
        'TCSR',
        'EBGCN_ResGCN',
        'EBGCN_ResGCN_StateAuxSameDiff',
        'NodeIGM',
        'GroupGain',
        'StancePath',
        'DIGNN',
        'StanceClusterGAT',
    ]:
        return ResGCNTreeDataset(path, args.word_embedding, text_encoder, args.undirected, args=args)
    if args.base_model in [
        'BiGCN',
        'BiGCN_Uncertainty',
        'BiGCN_StateAuxSameDiff',
        'BiGCN_SameDiffFusion',
        'BiGCN_UncertaintySemanticChange',
        'BiGCN_RevisionAwareSemanticChange',
        'BiGCN_StaticDynamicSemanticChange',
        'BiGCN_BackboneOnly',
        'DepthAwareGraphTransformer',
        'P2T3',
        'LIRS',
        'EBGCN',
        'KPG',
        'EBGCN_BiGCN_StateAuxSameDiff',
    ]:
        return TreeDataset(path, args.word_embedding, text_encoder, args=args)
    if args.base_model in ['RAGCL_ResGCN', 'RAGCL_BiGCN', 'Plain_ResGCN', 'Plain_BiGCN', 'Plain_GCN']:
        return ResGCNTreeDataset(path, args.word_embedding, text_encoder, args.undirected, args=args)
    raise ValueError('Unsupported base_model: {}'.format(args.base_model))


def replace_early_test_dataset(args, text_encoder, datasets):
    early_test_root = getattr(args, 'early_test_root', None)
    if early_test_root is None or not str(early_test_root).strip():
        return datasets

    early_test_root = os.path.abspath(os.path.expanduser(str(early_test_root).strip()))
    raw_dir = os.path.join(early_test_root, 'raw')
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            'Early-detection test root must contain a raw directory: {}'.format(
                early_test_root
            )
        )
    if not any(name.endswith('.json') for name in os.listdir(raw_dir)):
        raise FileNotFoundError(
            'No JSON test samples found in {}'.format(raw_dir)
        )

    train_dataset, val_dataset, _ = datasets
    early_args = copy.copy(args)
    cache_signature = hashlib.sha1(
        get_dataset_cache_name(args).encode('utf-8')
    ).hexdigest()[:16]
    early_args.processed_file_name = 'data_early_{}.pt'.format(cache_signature)
    print(
        'Seed {} | Replacing full test set with early test set: {} | cache {}'.format(
            args.seed,
            early_test_root,
            early_args.processed_file_name,
        ),
        flush=True,
    )
    return (
        train_dataset,
        val_dataset,
        load_graph_dataset(early_args, early_test_root, text_encoder),
    )


def build_experiment_datasets(args, text_encoder):
    experiment_mode = getattr(args, 'experiment_mode', 'id')
    if experiment_mode == 'ood':
        manifest = prepare_ood(args)
        _, label_dataset_path = dataset_paths(args, args.dataset)
        cached_datasets = load_cached_experiment_datasets(args, text_encoder, label_dataset_path)
        if cached_datasets is not None:
            return cached_datasets
        paths = write_split_posts(
            label_dataset_path,
            *(materialize_ood_posts(manifest, split) for split in ('train', 'val', 'test'))
        )
        write_ood_provenance(args, label_dataset_path)
        return tuple(load_graph_dataset(args, path, text_encoder) for path in paths)
    if experiment_mode == 'id':
        _, label_dataset_path = dataset_paths(args, args.dataset)
        cached_datasets = load_cached_experiment_datasets(
            args,
            text_encoder,
            label_dataset_path,
        )
        if cached_datasets is not None:
            return replace_early_test_dataset(
                args,
                text_encoder,
                cached_datasets,
            )

        train_path, val_path, test_path = build_id_paths(args)
        datasets = (
            load_graph_dataset(args, train_path, text_encoder),
            load_graph_dataset(args, val_path, text_encoder),
            load_graph_dataset(args, test_path, text_encoder)
        )
        return replace_early_test_dataset(args, text_encoder, datasets)

    if experiment_mode != 'strict_ood':
        raise ValueError('Unsupported experiment_mode: {}'.format(experiment_mode))

    if args.word_embedding == 'word2vec':
        raise ValueError('Strict OOD requires a shared encoder. Use multilingual-e5-base for now.')

    _, target_dataset_path = dataset_paths(args, args.dataset)
    cached_datasets = load_cached_experiment_datasets(
        args,
        text_encoder,
        target_dataset_path,
    )
    if cached_datasets is not None:
        return replace_early_test_dataset(
            args,
            text_encoder,
            cached_datasets,
        )

    train_path, val_path, test_path = build_strict_ood_paths(args)
    datasets = (
        load_graph_dataset(args, train_path, text_encoder),
        load_graph_dataset(args, val_path, text_encoder),
        load_graph_dataset(args, test_path, text_encoder)
    )
    return replace_early_test_dataset(args, text_encoder, datasets)


def EIN_ResGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)
    
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)
    
    print('Seed {} | Initializing ResGCN'.format(args.seed), flush=True)
    base_model =  ResGCN(dataset=train_dataset, num_classes=args.num_classes, hidden=args.hidden_dim,
                            num_feat_layers=args.n_layers_feat, num_conv_layers=args.n_layers_conv,
                            num_fc_layers=args.n_layers_fc, gfn=False, collapse=False,
                            residual=args.skip_connection,
                            res_branch=args.res_branch, global_pool=args.global_pool, dropout=args.dropout,
                            edge_norm=args.edge_norm, args=args, device=device).to(device)

    optimizer = base_model.init_optimizer(args)

    datasets = [train_dataset, val_dataset, test_dataset]

    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_ResGCN_Uncertainty_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing ResGCN_Uncertainty'.format(args.seed), flush=True)
    base_model = ResGCN_Uncertainty(
        dataset=train_dataset,
        num_classes=args.num_classes,
        hidden=args.hidden_dim,
        num_feat_layers=args.n_layers_feat,
        num_conv_layers=args.n_layers_conv,
        num_fc_layers=args.n_layers_fc,
        gfn=False,
        collapse=False,
        residual=args.skip_connection,
        res_branch=args.res_branch,
        global_pool=args.global_pool,
        dropout=args.dropout,
        edge_norm=args.edge_norm,
        args=args,
        device=device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()



def EIN_BiGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)
    
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing BiGCN'.format(args.seed), flush=True)
    base_model = BiGCN(args.in_feats, args.hidden_dim, args.hidden_dim, args.num_classes, args, device).to(device)


    optimizer = base_model.init_optimizer(args)

    datasets = [train_dataset, val_dataset, test_dataset]

    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_Uncertainty_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing BiGCN_Uncertainty'.format(args.seed), flush=True)
    base_model = BiGCN_Uncertainty(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_RAGCL_ResGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing RAGCL ResGCN'.format(args.seed), flush=True)
    base_model = RAGCLResGCN(
        dataset=train_dataset,
        num_classes=args.num_classes,
        hidden=args.hidden_dim,
        num_feat_layers=args.n_layers_feat,
        num_conv_layers=args.n_layers_conv,
        num_fc_layers=args.n_layers_fc,
        gfn=False,
        collapse=False,
        residual=args.skip_connection,
        res_branch=args.res_branch,
        global_pool=args.global_pool,
        dropout=args.dropout,
        edge_norm=args.edge_norm,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = RAGCLTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_RAGCL_BiGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing RAGCL BiGCN'.format(args.seed), flush=True)
    base_model = RAGCLBiGCN(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        getattr(args, 'TDdroprate', 0.0),
        getattr(args, 'BUdroprate', 0.0),
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = RAGCLTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_Plain_GCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)
    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    datasets = build_experiment_datasets(args, text_encoder)
    print('Seed {} | Initializing plain GCN'.format(args.seed), flush=True)
    base_model = GCN(
        args.in_feats, args.hidden_dim, args.num_classes, args,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)
    return trainer.train_process()


def EIN_DIGNN_supervisor(args):
    """Train the disentangled topology/text event classifier with EINTrainer."""
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)
    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    datasets = build_experiment_datasets(args, text_encoder)
    print('Seed {} | Initializing DIGNN rumor classifier'.format(args.seed), flush=True)
    base_model = DIGNN(
        args.in_feats, args.hidden_dim, args.num_classes, args,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)
    return trainer.train_process()


def EIN_StanceClusterGAT_supervisor(args):
    """复用现有划分和图缓存，训练立场聚簇/结构 GAT 双分支分类器。"""
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    text_encoder = build_text_encoder(args, device, label_source_path)
    datasets = build_experiment_datasets(args, text_encoder)
    model = StanceClusterGAT(args.in_feats, args.hidden_dim, args.num_classes, args).to(device)
    trainer = EINTrainer(datasets, model, model.init_optimizer(args), args, device)
    return trainer.train_process()


def EIN_NodeIGM_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)
    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    datasets = build_experiment_datasets(args, text_encoder)
    print('Seed {} | Initializing NodeIGM graph classifier'.format(args.seed), flush=True)
    base_model = NodeIGM(
        args.in_feats, args.hidden_dim, args.num_classes, args,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)
    return trainer.train_process()


def EIN_StancePath_supervisor(args):
    """Reuse fixed text features and train a full teacher then a sparse student."""
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    source_path, cache_path = dataset_paths(args, args.dataset)
    datasets = load_cached_experiment_datasets(args, None, cache_path)
    if datasets is None:
        text_encoder = build_text_encoder(args, device, source_path)
        datasets = build_experiment_datasets(args, text_encoder)
    elif str(getattr(args, 'early_test_root', '')).strip():
        text_encoder = build_text_encoder(args, device, source_path)
        datasets = replace_early_test_dataset(args, text_encoder, datasets)
    if getattr(args, 'experiment_mode', 'id') == 'ood':
        args.in_feats = datasets[0].num_features
    model = StancePath(args.in_feats, args.hidden_dim, args.num_classes, args).to(device)
    trainer = StancePathTrainer(datasets, model, args, device)
    return trainer.train_process()


def EIN_GroupGain_supervisor(args):
    """Reuse fixed features/splits and run the teacher/head/student stages."""
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)
    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    datasets = build_experiment_datasets(args, text_encoder)
    print('Seed {} | Initializing GroupGain staged classifier'.format(args.seed), flush=True)
    base_model = GroupGain(
        args.in_feats, args.hidden_dim, args.num_classes, args,
    ).to(device)
    trainer = GroupGainTrainer(datasets, base_model, args, device)
    return trainer.train_process()


def EIN_Plain_ResGCN_supervisor(args):
    args.use_unsup_loss = False
    return EIN_RAGCL_ResGCN_supervisor(args)


def EIN_Plain_BiGCN_supervisor(args):
    args.use_unsup_loss = False
    return EIN_RAGCL_BiGCN_supervisor(args)


def EIN_NEGT_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing NEGT'.format(args.seed), flush=True)
    base_model = NEGT(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = NEGTTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_KPG_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    text_encoder = build_text_encoder(args, device, label_source_path)
    datasets = build_experiment_datasets(args, text_encoder)
    model = KPG(args.in_feats, args.hidden_dim, args.num_classes, args, device).to(device)
    trainer = KPGTrainer(datasets, model, model.init_optimizer(args), args, device)
    return trainer.train_process()


def EIN_EBGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing EBGCN'.format(args.seed), flush=True)
    base_model = EBGCN(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EBGCNTrainer(
        [train_dataset, val_dataset, test_dataset], base_model, optimizer, args, device
    )

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_EBGCN_ResGCN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing EBGCN-ResGCN'.format(args.seed), flush=True)
    base_model = EBGCNResGCN(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EBGCNTrainer(
        [train_dataset, val_dataset, test_dataset], base_model, optimizer, args, device
    )

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_LIRS_EBGCN_supervisor(args):
    """Train the LIRS-inspired EBGCN with a config-selected backbone."""
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    backbone = str(
        getattr(args, 'lirs_ebgcn_backbone', 'bigcn')
    ).strip().lower()
    print(
        'Seed {} | Building {} experiment datasets'.format(args.seed, backbone),
        flush=True,
    )
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(
        args, text_encoder
    )

    print(
        'Seed {} | Initializing LIRS-EBGCN ({})'.format(args.seed, backbone),
        flush=True,
    )
    base_model = LIRSEBGCN(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = LIRSEBGCNTrainer(
        [train_dataset, val_dataset, test_dataset],
        base_model,
        optimizer,
        args,
        device,
    )
    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_EBGCN_ResGCN_StateAuxSameDiff_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(
        args, text_encoder
    )

    print(
        'Seed {} | Initializing EBGCN-ResGCN dual-subgraph model'.format(args.seed),
        flush=True,
    )
    base_model = EBGCNResGCNStateAuxSameDiff(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EBGCNStateAuxSameDiffTrainer(
        [train_dataset, val_dataset, test_dataset],
        base_model,
        optimizer,
        args,
        device,
    )

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_EBGCN_BiGCN_StateAuxSameDiff_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)
    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(
        args, text_encoder
    )

    print(
        'Seed {} | Initializing EBGCN-BiGCN dual-subgraph model'.format(args.seed),
        flush=True,
    )
    base_model = EBGCNBiGCNStateAuxSameDiff(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EBGCNStateAuxSameDiffTrainer(
        [train_dataset, val_dataset, test_dataset],
        base_model,
        optimizer,
        args,
        device,
    )
    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_StateAuxSameDiff_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing BiGCN_StateAuxSameDiff'.format(args.seed), flush=True)
    base_model = BiGCN_StateAuxSameDiff(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_ResGCN_StateAuxSameDiff_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing ResGCN_StateAuxSameDiff'.format(args.seed), flush=True)
    base_model = ResGCN_StateAuxSameDiff(
        dataset=train_dataset,
        num_classes=args.num_classes,
        hidden=args.hidden_dim,
        num_feat_layers=args.n_layers_feat,
        num_conv_layers=args.n_layers_conv,
        num_fc_layers=args.n_layers_fc,
        gfn=False,
        collapse=False,
        residual=args.skip_connection,
        res_branch=args.res_branch,
        global_pool=args.global_pool,
        dropout=args.dropout,
        edge_norm=args.edge_norm,
        args=args,
        device=device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_ResGCN_SameDiffFusion_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing ResGCN_SameDiffFusion'.format(args.seed), flush=True)
    
    #这里的base_model是模型的实例化对象，里面包含了模型的forward方法和loss计算方法的定义以及各个模型的具体实现
    base_model = EINResGCNSameDiffFusion(
        dataset=train_dataset,
        num_classes=args.num_classes,
        hidden=args.hidden_dim,
        num_feat_layers=args.n_layers_feat,
        num_conv_layers=args.n_layers_conv,
        num_fc_layers=args.n_layers_fc,
        gfn=False,
        collapse=False,
        residual=args.skip_connection,
        res_branch=args.res_branch,
        global_pool=args.global_pool,
        dropout=args.dropout,
        edge_norm=args.edge_norm,
        args=args,
        device=device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]

    #这里的Trainer类是整个训练验证测试的总控制器，里面会调用base_model参数的forward方法和loss计算方法
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_SameDiffFusion_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing BiGCN_SameDiffFusion'.format(args.seed), flush=True)
    base_model = EINBiGCNSameDiffFusion(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_UncertaintySemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing BiGCN_UncertaintySemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = BiGCN_UncertaintySemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def _EIN_BackboneOnly_supervisor(args, model_cls, label):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing {}'.format(args.seed, label),
        flush=True,
    )
    base_model = model_cls(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_BackboneOnly_supervisor(args):
    return _EIN_BackboneOnly_supervisor(
        args,
        BiGCN_BackboneOnly,
        'BiGCN_BackboneOnly',
    )


def EIN_ResGCN_BackboneOnly_supervisor(args):
    return _EIN_BackboneOnly_supervisor(
        args,
        ResGCN_BackboneOnly,
        'ResGCN_BackboneOnly',
    )


def EIN_StanceGuidedGAT_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)
    label_source_path, _ = dataset_paths(args, args.dataset)
    print(
        'Seed {} | Building text encoder on {}'.format(args.seed, device),
        flush=True,
    )
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(
        args,
        text_encoder,
    )

    backbone = str(
        getattr(args, 'stance_gat_backbone', 'bigcn')
    ).strip().lower()
    print(
        'Seed {} | Initializing StanceGuidedGAT ({})'.format(
            args.seed,
            backbone,
        ),
        flush=True,
    )
    base_model = StanceGuidedGAT(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_BiGCN_RevisionAwareSemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing BiGCN_RevisionAwareSemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = BiGCN_RevisionAwareSemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_ResGCN_UncertaintySemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing ResGCN_UncertaintySemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = ResGCN_UncertaintySemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_ResGCN_RevisionAwareSemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing ResGCN_RevisionAwareSemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = ResGCN_RevisionAwareSemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_GCN_UncertaintySemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing GCN_UncertaintySemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = GCN_UncertaintySemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_GIN_UncertaintySemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing GIN_UncertaintySemanticChange'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = GIN_UncertaintySemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_KAGNN_UncertaintySemanticChange_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing KAGNN_UncertaintySemanticChange ({})'.format(
            args.seed,
            getattr(args, 'kagnn_variant', 'KAGCN'),
        ),
        flush=True,
    )
    base_model = KAGNN_UncertaintySemanticChange(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_DepthAwareGraphTransformer_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing DepthAwareGraphTransformer'.format(
            args.seed
        ),
        flush=True,
    )
    base_model = DepthAwareGraphTransformer(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_P2T3_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(
        args,
        text_encoder,
    )

    print('Seed {} | Initializing P2T3'.format(args.seed), flush=True)
    base_model = P2T3(
        args.in_feats,
        args.hidden_dim,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    pretrained_path = getattr(args, 'p2t3_pretrained_path', None)
    if pretrained_path is not None and str(pretrained_path).strip():
        pretrained_path = os.path.expanduser(str(pretrained_path).strip())
        if not os.path.isfile(pretrained_path):
            raise FileNotFoundError(
                'P2T3 pre-trained checkpoint not found: {}'.format(
                    pretrained_path
                )
            )
        incompatible = base_model.load_pretrained(
            pretrained_path,
            map_location=device,
        )
        print(
            'Seed {} | Loaded P2T3 checkpoint {} | missing={} unexpected={}'.format(
                args.seed,
                pretrained_path,
                list(incompatible.missing_keys),
                list(incompatible.unexpected_keys),
            ),
            flush=True,
        )

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_SEEGraphMAE_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing SEEGraphMAE'.format(args.seed),
        flush=True,
    )
    base_model = SEEGraphMAE(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = SEEGraphMAETrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_SHPA_supervisor(args):
    init_seed(args.seed, need_deepfix=True)
    device = resolve_device(args)
    source_path, cache_path = dataset_paths(args, args.dataset)
    # A ready graph cache already contains Word2Vec features. Do not even load
    # the text encoder (or the LLM) on this path.
    datasets = load_cached_experiment_datasets(args, None, cache_path)
    if datasets is None:
        text_encoder = build_text_encoder(args, device, source_path)
        datasets = build_experiment_datasets(args, text_encoder)
    elif str(getattr(args, 'early_test_root', '')).strip():
        text_encoder = build_text_encoder(args, device, source_path)
        datasets = replace_early_test_dataset(args, text_encoder, datasets)
    if getattr(args, 'experiment_mode', 'id') == 'ood':
        args.in_feats = datasets[0].num_features
    base_model = SHPA(
        args.in_feats, args.hidden_dim, args.num_classes, args, device,
    ).to(device)
    optimizer = base_model.init_optimizer(args)
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)
    return trainer.train_process()


def EIN_KAGNN_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print(
        'Seed {} | Initializing KAGNN ({})'.format(
            args.seed,
            getattr(args, 'kagnn_variant', 'KAGCN'),
        ),
        flush=True,
    )
    base_model = KAGNN(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device,
    ).to(device)

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = EINTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_LIRS_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    train_dataset, val_dataset, test_dataset = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing LIRS'.format(args.seed), flush=True)
    base_model = LIRSGIN(
        args.in_feats,
        args.hidden_dim,
        args.num_classes,
        args,
        device
    ).to(device)
    if getattr(args, 'experiment_mode', 'id') == 'ood':
        base_model.num_domains = len(prepare_ood(args)['source_domains'])

    optimizer = base_model.init_optimizer(args)
    datasets = [train_dataset, val_dataset, test_dataset]
    trainer = LIRSTrainer(datasets, base_model, optimizer, args, device)

    print('Seed {} | Start training'.format(args.seed), flush=True)
    return trainer.train_process()


def EIN_TCSR_supervisor(args):
    init_seed(args.seed, need_deepfix=True)

    if not hasattr(args, 'epochs'):
        args.epochs = getattr(args, 'n_epochs', 100)
    if not hasattr(args, 'gnn_layers'):
        args.gnn_layers = getattr(args, 'n_layers_conv', 2)
    if not hasattr(args, 'conv_type'):
        args.conv_type = 'gcn'
    if not hasattr(args, 'gat_heads'):
        args.gat_heads = 2
    if not hasattr(args, 'resgcn_residual'):
        args.resgcn_residual = True
    if not hasattr(args, 'edge_norm'):
        args.edge_norm = True
    if not hasattr(args, 'window_k'):
        args.window_k = 2
    if not hasattr(args, 'min_future_nodes'):
        args.min_future_nodes = 1
    if not hasattr(args, 'stance_loss_weight'):
        args.stance_loss_weight = 1.0
    if not hasattr(args, 'revision_loss_weight'):
        args.revision_loss_weight = 0.1
    if not hasattr(args, 'use_revision_expectation'):
        args.use_revision_expectation = True
    if not hasattr(args, 'use_correction_semantics'):
        args.use_correction_semantics = True
    if not hasattr(args, 'grad_clip'):
        args.grad_clip = 5.0
    if not hasattr(args, 'num_workers'):
        args.num_workers = 0
    if not hasattr(args, 'checkpoint_dir'):
        args.checkpoint_dir = os.path.join(
            'checkpoints',
            'tcsr',
            args.dataset,
        )

    device = resolve_device(args)

    label_source_path, _ = dataset_paths(args, args.dataset)
    print('Seed {} | Building text encoder on {}'.format(args.seed, device), flush=True)
    text_encoder = build_text_encoder(args, device, label_source_path)

    print('Seed {} | Building experiment datasets'.format(args.seed), flush=True)
    datasets = build_experiment_datasets(args, text_encoder)

    print('Seed {} | Initializing TCSR'.format(args.seed), flush=True)
    if getattr(args, 'experiment_mode', 'id') == 'ood':
        args.checkpoint_dir = os.path.join(
            'checkpoints', 'tcsr', args.dataset,
            '{}_{}'.format(getattr(args, 'result_name', 'ood'), ood_cache_token(args)),
        )
    result = run_tcsr_seed(args.seed, args, datasets, device)
    return {
        'acc': result['test_acc'],
        'auc': result['test_auc'],
        'f1': result['test_f1'],
    }

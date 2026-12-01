"""下载官方 Qwen3-8B 到项目内；使用 vLLM 环境中的 huggingface_hub。"""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default='main', help='可传入 Hugging Face commit 锁定权重版本')
    parser.add_argument('--http', action='store_true', help='Xet 网络异常时改用普通 HTTPS 下载')
    parser.add_argument('--local-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'models' / 'Qwen3-8B')
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    args.local_dir.mkdir(parents=True, exist_ok=True)
    transport = args.local_dir / '.cache' / 'pamas_download_transport.txt'
    previous = transport.read_text().strip() if transport.exists() else 'xet'
    current = 'http' if args.http else 'xet'
    if previous != current:
        # Xet 可乱序写稀疏文件，不能当作 HTTP 的连续前缀续传。
        for partial in (args.local_dir / '.cache' / 'huggingface' / 'download').glob('*.incomplete'):
            partial.replace(partial.with_suffix(f'.{previous}-partial'))
    transport.parent.mkdir(parents=True, exist_ok=True)
    transport.write_text(current, encoding='utf-8')
    # 先解析具体 commit，再下载；断点文件保存在 local_dir/.cache 下。
    revision = HfApi().model_info('Qwen/Qwen3-8B', revision=args.revision).sha
    # 本机 huggingface_hub 0.30.2 尚无 HF_HUB_DISABLE_XET；仅在当前进程
    # 选择其现成 HTTP 分支，不修改共享环境内的库文件。
    context = patch('huggingface_hub.file_download.is_xet_available', return_value=False) if args.http else nullcontext()
    with context:
        snapshot_download('Qwen/Qwen3-8B', revision=revision, local_dir=args.local_dir,
                          allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja',
                                          'README.md', 'LICENSE', '*.model', '*.tiktoken'],
                          max_workers=2)
    (args.local_dir / 'PAMAS_MODEL_REVISION.txt').write_text(revision + '\n', encoding='utf-8')
    print(f'Qwen/Qwen3-8B revision={revision} downloaded to {args.local_dir}')


if __name__ == '__main__':
    main()

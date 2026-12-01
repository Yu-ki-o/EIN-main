"""在一个 GPU 作业内启动 vLLM、运行 PAMAS，并在结束时回收服务。"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.PAMAS import ChatCompletionBackend
from scripts.run_pamas import validate_config
from utils.pamas_data import fingerprint


def check_model(path):
    path = Path(path)
    required = ['config.json', 'tokenizer_config.json', 'tokenizer.json',
                'model.safetensors.index.json']
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing Qwen3-8B files in {path}: {missing}. '
                                'Run scripts/download_qwen3_8b.py first.')
    config = json.loads((path / 'config.json').read_text())
    if (config.get('model_type'), config.get('hidden_size'), config.get('num_hidden_layers')) != ('qwen3', 4096, 36):
        # 官方 Qwen3-8B 有 36 层；禁止误把 Qwen2/14B/32B 当成 8B 实验。
        raise ValueError('Expected official Qwen3-8B architecture (qwen3, hidden_size=4096, 36 layers)')
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    for shard in set(index['weight_map'].values()):
        if Path(shard).name != shard or not (path / shard).is_file() or (path / shard).stat().st_size == 0:
            raise FileNotFoundError(f'Missing/invalid model shard: {shard}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_filename', required=True)
    parser.add_argument('--model-path', type=Path, default=ROOT / 'models' / 'Qwen3-8B')
    parser.add_argument('--vllm-python', default='/home/fzu/miniconda3/envs/vllm/bin/python')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--seed', type=int)
    group.add_argument('--all-seeds', action='store_true', help='原帖基线：运行配置中的全部 seeds')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--source-only', action='store_true',
                        help='运行原帖零样本基线，配置为 *_Qwen3_SourceOnly.yaml')
    parser.add_argument('--smoke-test', action='store_true', help='仅启动服务并验证一次 JSON 推理')
    parser.add_argument('--check-only', action='store_true', help='仅检查配置和权重文件，不加载模型')
    parser.add_argument('--gpu-memory-utilization', type=float, default=.4,
                        help='占整张 GPU 显存的比例；默认对应 A800 80GB 上约 32GB')
    parser.add_argument('--max-model-len', type=int, default=16384)
    parser.add_argument('--startup-timeout', type=int, default=600)
    args = parser.parse_args()
    if args.all_seeds and not args.source_only:
        parser.error('--all-seeds is for --source-only; PAMAS already defaults to all configured seeds')
    config_path = (ROOT / args.config_filename).resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if args.source_only:
        from scripts.eval_qwen3_source import validate_source_config
        validate_source_config(config)
        if args.all_seeds and not config.get('seeds'):
            parser.error('--all-seeds requires seeds in the config')
        if args.eval_only:
            parser.error('--source-only is already test-only; do not combine with --eval-only')
    else:
        validate_config(config)
    if config['llm'].get('provider') != 'vllm' or config['llm'].get('api_key_env'):
        raise ValueError('This launcher requires a local, unauthenticated vLLM config')
    url = urlparse(config['llm']['base_url'])
    if url.scheme != 'http' or url.hostname != '127.0.0.1' or url.path != '/v1':
        raise ValueError('Local launcher expects http://127.0.0.1:<port>/v1')
    port = url.port or 80
    check_model(args.model_path)
    if not Path(args.vllm_python).is_file():
        raise FileNotFoundError(args.vllm_python)
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError('gpu-memory-utilization must be in (0, 1]')
    if args.check_only:
        print('Config, model files and inference interpreter are present; GPU loading not tested.')
        return
    # 不覆盖 Slurm 设置的 CUDA_VISIBLE_DEVICES；不连接碰巧占用该端口的其他模型。
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', port))
    log_dir = ROOT / 'experiments' / 'PAMAS' / '_local_server_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'qwen3_{os.getpid()}_{time.time_ns()}.log'
    revision_path = args.model_path / 'PAMAS_MODEL_REVISION.txt'
    if revision_path.exists():
        config['llm']['model_revision'] = revision_path.read_text().strip()
    else:
        # 自备权重没有 Hub commit 时，至少用配置和分片文件元数据隔离缓存。
        config['llm']['model_revision'] = fingerprint({
            'config': (args.model_path / 'config.json').read_text(),
            'shards': [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                       for p in sorted(args.model_path.glob('*.safetensors'))]})
    config['llm']['local_model_path'] = str(args.model_path.resolve())
    resolved_config_path = log_path.with_suffix('.yaml')
    resolved_config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    command = [args.vllm_python, '-m', 'vllm.entrypoints.openai.api_server',
               '--model', str(args.model_path.resolve()), '--served-model-name', config['llm']['model'],
               '--host', '127.0.0.1', '--port', str(port), '--dtype', 'auto',
               '--max-model-len', str(args.max_model_len), '--max-num-seqs', '4',
               '--gpu-memory-utilization', str(args.gpu_memory_utilization),
               '--generation-config', 'vllm']
    environment = dict(os.environ)
    # vLLM 编译/下载缓存也写入项目目录；不修改共享推理环境。
    for key, name in [('HF_HOME', 'huggingface'), ('VLLM_CACHE_ROOT', 'vllm'),
                      ('TORCHINDUCTOR_CACHE_DIR', 'torchinductor'), ('TRITON_CACHE_DIR', 'triton')]:
        environment.setdefault(key, str(log_dir / 'cache' / name))
    print(f'Starting local Qwen3-8B; server log: {log_path}', flush=True)
    opener = build_opener(ProxyHandler({}))
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'vLLM exited with {process.returncode}; inspect {log_path}')
                try:
                    with opener.open(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'vLLM startup timed out; inspect {log_path}')
                time.sleep(2)
            if args.smoke_test:
                with tempfile.TemporaryDirectory(prefix='pamas-qwen-smoke-') as cache:
                    backend = ChatCompletionBackend(config['llm'], cache)
                    if args.source_only:
                        result = backend.request('binary_label',
                            'This is a transport test. Output only the digit 0.', {})
                    else:
                        result = backend.request('decision',
                            'This is a transport test, not a detection task. Return exactly a JSON object '
                            'with Decision=0 and Reason="local Qwen3 smoke test".', {})
                    print(json.dumps({'response': result, 'usage': backend.usage()}, ensure_ascii=False))
            else:
                runner = 'eval_qwen3_source.py' if args.source_only else 'run_pamas.py'
                command = [sys.executable, '-u', str(ROOT / 'scripts' / runner),
                           '--config_filename', str(resolved_config_path)]
                if args.seed is not None:
                    command += ['--seed', str(args.seed)]
                if args.all_seeds:
                    command.append('--all-seeds')
                if args.eval_only:
                    command.append('--eval-only')
                subprocess.run(command, cwd=ROOT, check=True)
        finally:
            # 回收整个服务进程组，包括 vLLM worker。
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == '__main__':
    main()

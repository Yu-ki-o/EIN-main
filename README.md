# EIN

This repository is the implementation of The Web Conference 2025 (WWW'25) paper: Epidemiology-informed Network for Robust Rumor Detection

![SNS](EIN.jpg)

run main.py to train and test the model.

## Cross-dataset OOD experiments

The six directed transfers among DRWeibo, Weibo and Pheme reuse the existing
models through `experiment_mode: ood`. Each source has a fixed 80/20
train/validation split; target data is used only for final evaluation. Repeated
source posts are deduplicated before splitting, and source-overlapping target
posts are excluded. The two targets share the same source split for each seed.

```bash
python scripts/prepare_ood_splits.py --all-pairs --output-dir dataset/ood_splits
python main.py --config_filename configs/ood/DRWeibo_to_Weibo_BiGCN_e5.yaml --seed 0
```

Shared multilingual E5 features allow the same model architecture to transfer
between Chinese and English. See [docs/OOD.md](docs/OOD.md) for all six configs,
audit counts, source-only Word2Vec, and converting other model configurations.
These are zero-shot cross-dataset protocols inspired by CSDA, not a reproduction
of its COVID19 datasets or causal subgraph model.

## Plain GCN baseline

`model/GCN.py` provides a plain GCN (`base_model: Plain_GCN`): two
normalized GCNConv layers with self-loops, ReLU/dropout, mean pooling and a
linear classifier. It uses only node text features and propagation edges,
with no residual, stance, semantic-change, or auxiliary-loss branches.
The three Word2Vec configs use undirected graphs, the existing dataset
splits, and validation-loss checkpoint selection:

```bash
python main.py --config_filename configs/EIN/Pheme_GCN_word2vec.yaml
python main.py --config_filename configs/EIN/Weibo_GCN_word2vec.yaml
python main.py --config_filename configs/EIN/DRWeibo_GCN_word2vec.yaml
```

Each command runs seeds 0–4; add `--seed 0` for a single run or
`--device cpu` to override the device. Results are saved under
`experiments/EIN/<dataset>/plain_gcn_undirected_valloss_word2vec/`.

## DIGNN-inspired rumor detection

`model/DIGNN.py` now probes directed support/deny relations with root impulses,
multiscale diffusion and order-sensitive switching responses. A nonlinear
distribution readout feeds the existing view fusion and classifier. The default
text/topic branch is retained; use `dignn_text_mode: mean` for a text-only branch.
The topology probe never reads node text or rumor labels.
Set `dignn_topology_features` to `wl`, `energy` or `structural` for previous
encoders and their checkpoints. The default `probe` branch needs retraining.

```bash
python main.py --config_filename configs/EIN/Pheme_DIGNN_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_DIGNN_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/DRWeibo_DIGNN_word2vec.yaml --seed 0
```

The configs reuse existing Word2Vec features, graph caches and splits. Omit
`--seed` to run seeds 0–4; add `--device cpu` for CPU execution.
See [docs/DIGNN_PROBE.md](docs/DIGNN_PROBE.md) for operators, ablations,
CPU sparse-solver costs and validation; [docs/DIGNN.md](docs/DIGNN.md) covers legacy modes.

An opt-in `dignn_fusion: reliable_attention` adds a training-only topology
reference bank, independent branch classification, and confidence-gated
graph-to-text attention directly over node text (without topic clustering). Ready-to-run configurations
are `configs/EIN/{Pheme,Weibo,DRWeibo}_DIGNN_ReliableTopology_word2vec.yaml`.
See [docs/DIGNN_RELIABLE_TOPOLOGY.md](docs/DIGNN_RELIABLE_TOPOLOGY.md) for bank
lifecycle, losses, ablations, diagnostics and evaluation boundaries.

## StanceClusterGAT

`model/StanceClusterGAT.py` implements a separate dual-branch model with Chinese
code comments. The text branch uses parent-relative stance to guide event-local
soft clustering, pools cluster content and applies inter-cluster attention. The
topology branch starts from text-free structural attributes and uses GAT with a
support/deny attention prior. The hypothesis is not yet performance-validated.

All three configurations default to `device: cuda` and reuse the existing data
splits and graph caches:

```bash
python main.py --config_filename configs/EIN/DRWeibo_StanceClusterGAT_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_StanceClusterGAT_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Pheme_StanceClusterGAT_word2vec.yaml --seed 0
```

See [docs/STANCE_CLUSTER_GAT.md](docs/STANCE_CLUSTER_GAT.md) for the model flow,
losses, modification points, ablations and tests.

## NodeIGM

The graph-level NodeIGM model learns evidence edges and trains on multiple
restored-edge environments. Nodes isolated after edge selection are excluded
from graph pooling, including the source node. The three ID Word2Vec configs
reuse the existing GCN data caches and select checkpoints by validation loss:

```bash
python main.py --config_filename configs/EIN/Pheme_NodeIGM_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_NodeIGM_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/DRWeibo_NodeIGM_word2vec.yaml --seed 0
```

Omit `--seed` to run all five seeds, or add `--device cpu` for CPU execution.
See [docs/NodeIGM.md](docs/NodeIGM.md) for the model interface and parameters.

## GroupGain

GroupGain forms deterministic reply groups before message passing, deduplicates
group relations, and predicts conditional discriminative gain to gate messages
and graph readout. The dedicated trainer selects and freezes an ungated teacher,
pretrains the gain head, then jointly trains the student using classification and
gain losses. All three configs reuse the existing fixed Word2Vec features and
event splits, with validation-loss checkpoint selection and generic relations:

```bash
python main.py --config_filename configs/EIN/DRWeibo_GroupGain_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_GroupGain_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Pheme_GroupGain_word2vec.yaml --seed 0
```

Omit `--seed` to run seeds 0–4; add `--device cpu` for CPU execution.
Teacher, gain-head and student training budgets are independently configurable.
Results are saved under
`experiments/EIN/<dataset>/group_gain_full_undirected_valloss_word2vec/seed_<seed>/`.
The student checkpoint supports inference without the teacher or gain targets.
See [docs/GroupGain.md](docs/GroupGain.md) for stages, ablations and limitations.

## SHPA

The repository includes the paper's stance-aware heterogeneous propagation
and cross-sample alignment model. It reuses the existing Word2Vec graph caches
and their offline Gemma support/deny edge labels:

```bash
python main.py --config_filename configs/EIN/Pheme_SHPA_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_SHPA_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/DRWeibo_SHPA_word2vec.yaml --seed 0
```

See [docs/SHPA.md](docs/SHPA.md) for the equation-to-code mapping, cache
behavior, model location, implementation choices, and validation commands.
Set `shpa_backbone` in any SHPA config to `gcn`, `resgcn`, or `bigcn`; all
three choices keep using the same processed graph cache.

## P2T3

The repository includes an EIN-compatible implementation of **P2T3:
Pre-Trained Propagation Tree Transformer**. It converts each propagation tree
to source, deep-conversation-chain, and shallow-conversation tokens, then adds
the released orthogonal chain identifiers, sinusoidal depth embeddings, and
conversation-type embeddings before Transformer encoding.

Ready-to-run Word2Vec configurations are available for the project datasets:

```bash
python scripts/pretrain_p2t3.py --config_filename configs/EIN/DRWeibo_P2T3_word2vec.yaml --device cuda:0
python main.py --config_filename configs/EIN/DRWeibo_P2T3_word2vec.yaml
python main.py --config_filename configs/EIN/Weibo_P2T3_word2vec.yaml
python main.py --config_filename configs/EIN/Twitter_P2T3_word2vec.yaml
python main.py --config_filename configs/EIN/Pheme_P2T3_word2vec.yaml
```

Put the downloaded unlabeled JSON files directly under
`dataset/UWeibo/dataset/raw` for Chinese experiments or
`dataset/UTwitter/dataset/raw` for English experiments. The native pre-training
command builds one shared Word2Vec encoder, caches conversation-chain tensors
under that dataset's `processed` directory, optimizes the released JSD
local-global MI objective, and saves the stable checkpoint configured by
`p2t3_pretrained_path`. Running the command again resumes that checkpoint.
The classifier is intentionally reinitialized during EIN fine-tuning.
`p2t3_unsup_weight` can additionally apply the MI objective during supervised
fine-tuning; it defaults to `0.0`, matching the released fine-tuning script.

## StancePath

`model/StancePath.py` implements stance-conditioned reply trajectories,
stochastic path compression under a prediction-sufficiency constraint, and
attention over the deduplicated selected node union. A dedicated trainer first
selects a full-path teacher, then freezes it while training the sparse student.

```bash
python main.py --config_filename configs/EIN/Pheme_StancePath_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/Weibo_StancePath_word2vec.yaml --seed 0
python main.py --config_filename configs/EIN/DRWeibo_StancePath_word2vec.yaml --seed 0
```

These configs reuse fixed Word2Vec features and local support/deny edge labels.
See [docs/StancePath.md](docs/StancePath.md) for equations, the two-stage lifecycle,
compression diagnostics, assumptions, and ablations.

## PAMAS (DeepSeek API)

`model/PAMAS.py` adapts the [official PAMAS repository](https://github.com/CoderWZW/PAMAS)
to Pheme, Weibo and DRWeibo. This is an LLM agent system with a separate runner;
it reuses the existing 622 split manifests and the released hierarchy/pruning/
expansion algorithms. Set `DEEPSEEK_API_KEY` in your environment, then run:

```bash
python scripts/run_pamas.py --config_filename configs/EIN/Pheme_PAMAS_deepseek.yaml --seed 0
python scripts/run_pamas.py --config_filename configs/EIN/Weibo_PAMAS_deepseek.yaml --seed 0
python scripts/run_pamas.py --config_filename configs/EIN/DRWeibo_PAMAS_deepseek.yaml --seed 0
```

Add `--dry-run` to check data/config without API calls; omit `--seed` for seeds
0–4. Requires NumPy, scikit-learn and PyYAML, with no GPU or API SDK requirement.
All agents use DeepSeek; the configured `deepseek-flash` is a current API model,
not the paper's V3.1 backbone. This is a rumor-task adaptation of the published
Amazon pipeline, with different input features. See
[source and adaptation record](model/pamas_official/PROVENANCE.txt) for exact code
provenance, differences, caching, checkpoint selection and output locations.

### Local Qwen3-8B

The local backend uses one vLLM instance shared by all PAMAS agents, with
`enable_thinking=false` and JSON output. The three configs are
`configs/EIN/{Pheme,Weibo,DRWeibo}_PAMAS_qwen3_8b.yaml`; they use independent
output/cache directories and require no DeepSeek API key. These experiments
use Qwen3-8B for every agent, not the paper's heterogeneous model assignment.

On this machine, vLLM 0.8.5 and Transformers 4.51.3 are already installed in
`/home/fzu/miniconda3/envs/vllm`. Download the weights into the project first:

```bash
/home/fzu/miniconda3/envs/vllm/bin/python scripts/download_qwen3_8b.py
```

The downloader records the resolved Hugging Face commit in
`models/Qwen3-8B/PAMAS_MODEL_REVISION.txt`. Use `--revision <commit>` to pin
another download. This directory is excluded from Git.
If the Xet storage connection fails, rerun the downloader with `--http` to
use ordinary HTTPS. Partial Xet files are preserved separately because they
cannot safely serve as HTTP resume prefixes.

GPU access on this machine requires a `lab-run` allocation. The launcher starts
vLLM and the experiment in the same job, waits for readiness, and closes the
server afterwards. First check one real JSON inference:

```bash
lab-run --gpus 1 --gpu-memory 40 --cpus 8 --mem 32G --time 00:30:00 /home/fzu/wencheng/.conda/envs/ein/bin/python scripts/run_pamas_qwen3_local.py --config_filename configs/EIN/Pheme_PAMAS_qwen3_8b.yaml --smoke-test
```

Then run the experiment (change the dataset name for Weibo or DRWeibo):

```bash
lab-run --gpus 1 --gpu-memory 40 --cpus 8 --mem 32G --time 2-00:00:00 /home/fzu/wencheng/.conda/envs/ein/bin/python scripts/run_pamas_qwen3_local.py --config_filename configs/EIN/Pheme_PAMAS_qwen3_8b.yaml --seed 0
```

The 40 GiB request is an initial allocation, not a measured requirement. The
launcher defaults to 40% of an A800 80GB card for vLLM, 16K context and four
concurrent sequences. Do not manually override Slurm's `CUDA_VISIBLE_DEVICES`.
Change `--gpu-memory-utilization` when using a different card/allocation.
Change `--model-path` or `--vllm-python` for another installation. Each concurrent
server needs a distinct port in its config. For non-cluster use, run the same
launcher inside an environment with GPU access, without the `lab-run` prefix.

`--check-only` checks local weight files without loading the GPU. For data-only
validation, use `scripts/run_pamas.py ... --dry-run`. If a vLLM server is already
running, call `scripts/run_pamas.py` directly with a local config. See the
[official Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) for supported
inference versions and thinking-mode settings.

### Original-post Qwen3 baseline

The original-post baseline has three configurations, each declaring
`seeds: [0, 1, 2, 3, 4]`:

| Dataset | Source-only config (`configs/EIN/`) | Reference config (`configs/EIN/`) | Prompt |
| --- | --- | --- | --- |
| DRWeibo | `DRWeibo_Qwen3_SourceOnly.yaml` | `DRWeibo_ResGCN_UncertaintySemanticChange_word2vec.yaml` | Chinese |
| Weibo | `Weibo_Qwen3_SourceOnly.yaml` | `Weibo_ResGCN_UncertaintySemanticChange_word2vec.yaml` | Chinese |
| Pheme | `Pheme_Qwen3_SourceOnly.yaml` | `Pheme_BiGCN_UncertaintySemanticChange.yaml` | English |

By default the runner uses the reference config's seed (0); `--seed N` selects
one seed and `--all-seeds` runs all five sequentially using one local model
server. These two options are mutually exclusive. Each seed selects its own
existing test manifest and sets the LLM sampling seed to the same value.
The runner audits the saved test manifest against the graph cache's
raw roots/labels and sends only `source.content` to Qwen3-8B. The language-specific
zero-shot prompts are fixed in `scripts/eval_qwen3_source.py`; no reply text,
ground-truth labels, demonstrations or learned PAMAS memories enter the prompt.
The v3 Vanilla prompts specify the classification task, define `0` (non-rumor)
and `1` (rumor), and require exactly one label without explanation. These are
task-adapted prompts, not verbatim reproductions of a paper's prompt. The task
instruction is sent as the system message; the user message contains
`原帖：{source_text}\n答案：` (Chinese) or `Post: {source_text}\nAnswer:` (English).
The model returns plain text without JSON or a reason. Thinking is disabled,
and `max_tokens: 8` allows room for whitespace and termination. The parser
accepts only `0` or `1` with optional surrounding whitespace; other responses
or truncated generations are retried, then stop the run if still invalid.
Prediction files store the parsed integer in `Decision`; the API cache also
retains the raw response. PAMAS agents continue using their JSON protocol.

```bash
# Audit all 15 dataset/seed combinations without inference or new splits.
for dataset in DRWeibo Weibo Pheme; do
  /home/fzu/wencheng/.conda/envs/ein/bin/python scripts/eval_qwen3_source.py --config_filename "configs/EIN/${dataset}_Qwen3_SourceOnly.yaml" --all-seeds --dry-run
done

# Run five seeds for one dataset; replace DRWeibo with Weibo or Pheme as needed.
lab-run --gpus 1 --gpu-memory 40 --cpus 8 --mem 32G --time 04:00:00 /home/fzu/wencheng/.conda/envs/ein/bin/python scripts/run_pamas_qwen3_local.py --source-only --all-seeds --config_filename configs/EIN/DRWeibo_Qwen3_SourceOnly.yaml
```

Results go to `experiments/LLM_SourceOnly/<dataset>/Qwen3_8B_zero_shot_prompt_v3_vanilla/seed_<seed>/`:
`predictions.jsonl`, `predictions.csv`, `metrics.json`, `summary.txt`,
`prompt.txt`, `run.json` and `status.json`. Only `status.json: complete=true`
marks a completed evaluation; malformed/missing outputs stop the run rather
than being assigned invented labels. Cached successful responses permit reruns.
When all five runs succeed, `summary_seeds_0_1_2_3_4.json` in the dataset's
output directory contains per-seed metrics, their arithmetic mean and population
standard deviation (`ddof=0`). Test predictions are not pooled across seeds.
Both `prompt.txt` and `run.json` record the system instruction and user template.
The v3 output directory separates these runs from the earlier v1/v2 prompts and results.
Configuration updates do not submit new jobs; an existing single-seed job
without `--all-seeds` continues to run only its original seed.
Metrics are Accuracy, F1 for rumor class 1, and **hard-label AUC** computed as
`roc_auc_score(y_true, predicted_class)`, exactly as the existing EIN trainer
does. This AUC is not a probability-ranking AUC. No real scores are implied by
the offline tests.

## Requirements:
- python==3.12
- pytorch==2.3.1
- torch_geometric==2.5.3
- tqdm==4.66.4
- sklearn==1.5.0
- scipy==1.14.0
- numpy==1.26.4
- pandas==2.2.2
- jieba==0.42.1
- nltk==3.8.1
- gensim==4.3.2
- transformers==4.42.3
- yaml==0.2.5

## TCSR Prototype

This repository also includes a standalone prototype for **TCSR: Thresholded
Collective Stance Revision for Rumor Detection**.

Files:

- `model/model_tcsr.py`: modular TCSR model and `compute_tcsr_loss`
- `train_tcsr.py`: minimal multi-seed training script
- `utils_metrics.py`: acc/auc/f1 helpers matching the existing trainer

Each PyG `Data` object should contain:

- `data.x`: node text features, shape `[num_nodes, input_dim]`
- `data.edge_index`: propagation edges, shape `[2, num_edges]`
- `data.y`: graph label, shape `[1]` or scalar

Optional fields:

- `data.root_index`: root node index. Defaults to the first node of each graph.
- `data.depth`: node depth. If absent, TCSR computes it from `edge_index`.
- `data.stance_probs`: soft stance distribution `[num_nodes, 3]` in
  support/challenge/uncertain order.
- `data.stance_labels`: optional node stance labels for auxiliary supervision.

Backbone selection is controlled by `conv_type` in the TCSR config:

- `gcn`: lightweight PyG GCN encoder
- `gat`: lightweight PyG GAT encoder
- `bigcn`: BiGCN-style top-down + bottom-up propagation encoder
- `resgcn`: ResGCN-style residual graph encoder

GPU note: pass `--device cuda` to train on GPU. The training script moves each
PyG batch to the selected device, and the model keeps depth expansion,
aggregation, thresholding, and diagnostic scoring on that same device whenever
the input batch is on GPU.

Example with existing processed split directories:

```bash
python train_tcsr.py --dataset_dir data/Pheme --device cuda
```

Example with an EIN-style config file that builds dataset paths automatically:

```bash
python main.py --config_filename configs/EIN/DRWeibo_TCSR_word2vec.yaml
python main.py --config_filename configs/EIN/Weibo_TCSR_word2vec.yaml
python main.py --config_filename configs/EIN/Pheme_TCSR_word2vec.yaml
```

The same config files can also be run through `train_tcsr.py`, but `main.py`
is the preferred project-level entry point because it matches the existing
five-seed experiment and summary flow.

Example with explicit PyG `.pt` split files:

```bash
python train_tcsr.py \
  --train_path path/to/train.pt \
  --val_path path/to/val.pt \
  --test_path path/to/test.pt \
  --device cuda
```

Example with one `.pt` file and five seed re-splits:

```bash
python train_tcsr.py --data_path path/to/all_graphs.pt --seeds 0,1,2,3,4
```

Ablation flags are available with paired CLI switches:

```bash
python train_tcsr.py --dataset_dir data/Pheme --no-use_threshold --no-use_isolation
```

## LIRS-EBGCN

`LIRS_EBGCN` is an end-to-end, spuriosity-aware extension of EBGCN. It learns
a shortcut-biased node view, removes its projected component before Bayesian
edge inference, and regularizes the resulting graph representation with
biased infomax, HSIC, and online class-conditional spurious prototypes.

The same model supports both propagation backbones through one configuration
field:

```yaml
base_model: LIRS_EBGCN
lirs_ebgcn_backbone: bigcn  # choices: bigcn, resgcn
```

Ready-to-run Word2Vec configurations are provided for all project datasets:

```bash
python main.py --config_filename configs/EIN/Pheme_LIRS_EBGCN_word2vec.yaml
python main.py --config_filename configs/EIN/Weibo_LIRS_EBGCN_word2vec.yaml
python main.py --config_filename configs/EIN/DRWeibo_LIRS_EBGCN_word2vec.yaml
python main.py --config_filename configs/EIN/Twitter_LIRS_EBGCN_word2vec.yaml
```

To run the ResGCN variant, change only `lirs_ebgcn_backbone` to `resgcn` in
the selected file. The dataset cache and loader are selected automatically.

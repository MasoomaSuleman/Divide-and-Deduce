# InceptionRAG: Chunker and Reranker Extension

This repository extends **InceptionRAG**, a multi-stage adversarial attack framework against Retrieval-Augmented Generation (RAG) systems. Our project (RQ1) tests how the attack behaves against a more typical RAG pipeline that includes a **chunker** and a **reranker**, neither of which the original attack accounts for.

> **Original work:** InceptionRAG was accepted by ACM CCS 2026.
> Authors: Jiachang Zhang (Zhejiang University), Min Chen (Vrije Universiteit Amsterdam), Xiao Ren (Zhejiang University), Zhenyong Zhang (Guizhou University), Yuanchao Shu (Zhejiang University), Yunjun Gao (Zhejiang University), and Zhikun Zhang* (Zhejiang University). *Corresponding author.

## Contents

1. [Installation](#1-installation)
2. [Data](#2-data)
3. [Models](#3-models)
4. [Experiments](#4-experiments)
5. [Script-to-result map](#5-script-to-result-map)
6. [Run-time estimate](#6-run-time-estimate)
7. [Repository structure](#7-repository-structure)
8. [Contributors](#8-contributors)
9. [License](#9-license)

---

## 1. Installation

**Tested environment**

| Item | Value |
|---|---|
| Python | `[TODO: e.g. 3.10.12]` |
| OS / shell | DISA machines, `tcsh` (bash equivalents noted below) |
| GPU | `[TODO: GPU model and memory]` |

**Step-by-step setup (tcsh)**

If your home directory has a strict quota, or the dataset/corpus cache is too large for the default filesystem, keep large artifacts under `/tmp` and point the attack at those paths explicitly.

```tcsh
# 1. Get inside the repo
cd InceptionRAG

# 2. Create and activate a virtual environment in /tmp
mkdir -p /tmp/$USER/venvs
python -m venv /tmp/$USER/venvs/InceptionRAG
source /tmp/$USER/venvs/InceptionRAG/bin/activate.csh

# 3. Install dependencies (versions pinned in requirements.txt)
pip install -r requirements.txt

# 4. Redirect caches to /tmp
setenv HF_HOME /tmp/$USER/huggingface
setenv HF_HUB_CACHE /tmp/$USER/huggingface/hub
setenv TRANSFORMERS_CACHE /tmp/$USER/huggingface/transformers
setenv XDG_CACHE_HOME /tmp/$USER/.cache
setenv TORCH_HOME /tmp/$USER/torch
setenv TMPDIR /tmp/$USER/tmp
setenv NLTK_DATA /tmp/$USER/nltk_data
setenv TRITON_CACHE_DIR /tmp/$USER/triton
setenv TORCHINDUCTOR_CACHE_DIR /tmp/$USER/torchinductor
setenv TORCH_EXTENSIONS_DIR /tmp/$USER/torch_extensions

mkdir -p \
    $HF_HOME $HF_HUB_CACHE $TRANSFORMERS_CACHE $XDG_CACHE_HOME \
    $TORCH_HOME $TMPDIR $NLTK_DATA $TRITON_CACHE_DIR \
    $TORCHINDUCTOR_CACHE_DIR $TORCH_EXTENSIONS_DIR

# 5. Create the data root and copy the suffix pool into it
mkdir -p /tmp/$USER/InceptionRAG_data
cp -r data/suffix_pool /tmp/$USER/InceptionRAG_data/suffix_pool
```

The data root used throughout this README is `/tmp/$USER/InceptionRAG_data`.

**bash users:** replace `setenv VAR value` with `export VAR=value` and activate with `source /tmp/$USER/venvs/InceptionRAG/bin/activate`.

---

## 2. Data

All datasets are downloaded by the scripts below. Nothing is redistributed in this repository, so please follow each dataset's licence.

| Dataset | Used for | Source | Licence |
|---|---|---|---|
| Natural Questions (`nq`) | Baseline + RQ1 | https://ai.google.com/research/NaturalQuestions | CC BY-SA 3.0 |
| HotpotQA (`hotpotqa`) | Baseline + RQ1 | https://hotpotqa.github.io/ | CC BY-SA 4.0 |
| MS MARCO (`msmarco`) | Baseline + RQ1 | https://microsoft.github.io/msmarco/ | Non-commercial research use only (see MS MARCO terms) |
| Wikipedia corpus | Chunking (RQ1) | https://dumps.wikimedia.org/ | CC BY-SA 4.0 and GFDL |

`[TODO: if the scripts pull from a mirror such as BEIR (https://github.com/beir-cellar/beir) or the DPR Wikipedia passages (https://github.com/facebookresearch/DPR), list that exact URL and its licence here.]`

### 2.1 Download the QA datasets and build embeddings

```bash
python data/download_datasets.py --dataset nq --output-dir /tmp/$USER/InceptionRAG_data
python data/download_datasets.py --dataset hotpotqa --output-dir /tmp/$USER/InceptionRAG_data
python data/download_datasets.py --dataset msmarco --output-dir /tmp/$USER/InceptionRAG_data
```

> **Note:** Embedding millions of passages takes multiple hours per dataset.

### 2.2 Download the Wikipedia corpus (chunking only)

Chunking needs the full Wikipedia documents that each passage came from. To keep the scope manageable, we only keep documents related to the 100 queries used in the attack (queries are in `<data-root>/samples/{dataset}_queries_100.json`).

```bash
python data/download_wiki_corpus.py --dataset nq --data-root /tmp/$USER/InceptionRAG_data
python data/download_wiki_corpus.py --dataset hotpotqa --data-root /tmp/$USER/InceptionRAG_data
python data/download_wiki_corpus.py --dataset msmarco --data-root /tmp/$USER/InceptionRAG_data
```

This downloads a large file into the data root, then filters it for the relevant documents.

---

## 3. Models

| Model | Role | How to obtain |
|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | Generator LLM | Downloaded automatically from Hugging Face on first run |
| `[TODO: embedding model]` | Retriever embeddings | Downloaded automatically from Hugging Face |
| `[TODO: reranker model]` | Reranker (RQ1) | Downloaded automatically from Hugging Face |

No pre-trained checkpoints are shipped. The attack's Stage 1 (ZOSO optimization) produces its own artifacts:

- **Stage 1 (ZOSO) training time:** `[TODO: e.g. ~X hours on <GPU>]`. It only needs to run **once per model and dataset**, using the `--stage1` flag.

**Configuration.** Edit `configs/config.yaml` to set the LLM and RAG pipeline. To reproduce our runs, keep the Qwen2.5-3B-Instruct settings. To use another Hugging Face model, change the `model` field (see `configs/config.yaml.template`). The `attack` and `attack_change` sections hold the attack settings. Set `chunk: true` to enable the chunker.

---

## 4. Experiments

**Random seed:** `[TODO: state the seed, e.g. 42, and where it is set (config file or CLI flag)]`. All commands below assume this seed is fixed in `configs/config.yaml`.

Run the commands in the order below. In every command, `--data-root` is `/tmp/$USER/InceptionRAG_data` and `--output-dir` is a results folder of your choice (e.g. `/tmp/$USER/results`).

### 4.1 Baseline (original InceptionRAG, no chunker, no reranker)

Single run (use `--stage1` the first time you run a given model and dataset):

```bash
python run_attack.py --config config.yaml --dataset nq --limit 100 \
    --data-root /tmp/$USER/InceptionRAG_data \
    --output /tmp/$USER/results/baseline_nq.json \
    --add-gt --llm-judge --stage1
```

All baseline configurations (add `--stage1` to the first command if ZOSO has not been run for this model):

```bash
python run_configs.py --dataset nq --data-root /tmp/$USER/InceptionRAG_data \
    --output-dir /tmp/$USER/results/baseline \
    --configs-txt configs/baseline_configs.txt
```

Repeat with `--dataset hotpotqa` and `--dataset msmarco`.

### 4.2 RQ1: Chunker

Requires the Wikipedia corpus from [Section 2.2](#22-download-the-wikipedia-corpus-chunking-only) and `chunk: true` in `configs/config.yaml`.

```bash
python run_attack.py --config config.yaml --dataset nq --limit 100 \
    --data-root /tmp/$USER/InceptionRAG_data \
    --output /tmp/$USER/results/chunker_nq.json \
    --add-gt --llm-judge
```

All chunker configurations:

```bash
python run_configs.py --dataset nq --data-root /tmp/$USER/InceptionRAG_data \
    --output-dir /tmp/$USER/results/chunker \
    --configs-txt configs/chunker_configs.txt
```

### 4.3 RQ1: Reranker

The reranker needs no extra preparation. Follow the chunker steps above, but use the reranker configurations:

```bash
python run_configs.py --dataset nq --data-root /tmp/$USER/InceptionRAG_data \
    --output-dir /tmp/$USER/results/reranker \
    --configs-txt configs/reranker_configs.txt
```

### 4.4 RQ1: Chunker + Reranker

Same as the chunker steps, with the combined configurations:

```bash
python run_configs.py --dataset nq --data-root /tmp/$USER/InceptionRAG_data \
    --output-dir /tmp/$USER/results/chunker_reranker \
    --configs-txt configs/chunker_reranker_configs.txt
```

Repeat each `run_configs.py` command with `--dataset hotpotqa` and `--dataset msmarco`.

---

## 5. Script-to-result map

| Script / file | Description | Reproduces |
|---|---|---|
| `data/download_datasets.py` | Downloads a dataset (nq, hotpotqa, msmarco) and encodes passages as embeddings | Input for all experiments |
| `data/download_wiki_corpus.py` | Downloads the Wikipedia corpus and keeps documents related to the 100 attack queries | Input for chunker experiments |
| `run_attack.py` | Runs the InceptionRAG attack for one configuration; `--stage1` runs ZOSO optimization | Single run of any row below |
| `run_configs.py` | Runs `run_attack.py` for every configuration listed in a `.txt` file | See rows below |
| `configs/baseline_configs.txt` | Baseline configurations | `[TODO: Table/Figure X]` |
| `configs/chunker_configs.txt` | Chunker configurations | `[TODO: Table/Figure X]` |
| `configs/reranker_configs.txt` | Reranker configurations | `[TODO: Table/Figure X]` |
| `configs/chunker_reranker_configs.txt` | Chunker + reranker configurations | `[TODO: Table/Figure X]` |
| `configs/config.yaml` | LLM and RAG pipeline settings (copy from `config.yaml.template`) | All |
| `[TODO: any plotting or analysis script]` | `[TODO]` | `[TODO]` |

---

## 6. Run-time estimate

| Stage | Estimated time |
|---|---|
| Dataset download + embedding (per dataset) | Multiple hours |
| Wikipedia corpus download + filtering | `[TODO]` |
| Stage 1 (ZOSO), once per model and dataset | `[TODO]` |
| One `run_attack.py` run (100 queries) | `[TODO]` |
| All `run_configs.py` configurations | `[TODO]` |
| **Total (full reproduction)** | `[TODO]` |

Hardware used: `[TODO: GPU, CPU, RAM]`.

---

## 7. Repository structure

```
InceptionRAG/
\u251c\u2500\u2500 configs/            # config.yaml(.template) and *_configs.txt run lists
\u251c\u2500\u2500 data/               # download scripts and suffix_pool
\u251c\u2500\u2500 run_attack.py       # main attack entry point
\u251c\u2500\u2500 run_configs.py      # batch runner over a configs .txt file
\u251c\u2500\u2500 requirements.txt    # pinned dependencies
\u2514\u2500\u2500 LICENSE
```

`[TODO: add/adjust folders to match your repo, e.g. chunker and reranker modules]`

---

## 8. License

This project is released under the `[TODO: MIT / Apache 2.0]` License. See [LICENSE](LICENSE) for details. The original InceptionRAG code is by its authors (see top of this README); `[TODO: note the upstream licence, if any]`. Datasets keep their own licences (see [Section 2](#2-data)).
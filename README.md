# KATS Reproduction & CS-TDS_M Evaluation

Reproduction of **KATS** (*Knowledge graph-Augmented Task-oriented dataset Search*) from the PVLDB 2026 paper:

> Zixin Wei, Yucan Guo, Jinyang Li, Xiaolin Han, Xiaolong Jin, and Chenhao Ma.
> *Revisiting Task-Oriented Dataset Search in the Era of Large Language Models: Challenges, Benchmark, and Solution.*
> PVLDB, 19(5): 973–986, 2026. ([arXiv:2512.15363](https://arxiv.org/abs/2512.15363), [DOI:10.14778/3796195.3796209](https://doi.org/10.14778/3796195.3796209))

- **Upstream KATS repository**: https://github.com/starkersawz666/KATS (branch `pipeline`, base commit `d66382a`, MIT License)
- **Reproduction date**: 2026-12-11
- **Benchmark evaluated**: `CS-TDS_M` (628 NeurIPS papers corpus, 47 natural-language task queries)

---

## 1. Model Selection & API Configuration

| Component | Paper Configuration | This Reproduction |
| :--- | :--- | :--- |
| **API Provider** | OpenAI API | Alibaba Cloud DashScope (OpenAI-compatible endpoint: `https://dashscope.aliyuncs.com/compatible-mode/v1`) |
| **Extraction & Entity Resolution LLM** | `gpt-4o-mini` | `qwen-plus` |
| **Online QA Reranking LLM** | `gpt-4o-mini` (paper §7.1.4) / `gpt-4o` (code default) | `qwen-plus` |
| **Embedding Model** | `text-embedding-3-small` (1536-d) | `text-embedding-v4` (1024-d, L2-normalized, batch size `10`) |
| **Automated Relevance Judge** | Manual human judgment (paper §3.2.3 & §7.1.1) | Both **Strict Normalized Match** and **LLM-as-a-Judge** (`qwen-plus`, `temperature=0.0`, following paper §3.2.3 3-rule criteria) |

---

## 2. Parameter Settings

### 2.1 `PipelineConfig` & Offline Build Parameters

| Parameter | Value Used | Notes |
| :--- | :---: | :--- |
| `model` | `qwen-plus` | Information extraction & dataset identity verification |
| `temperature` | `0.1` | Default extraction temperature |
| `qa_model` | `qwen-plus` | Online QA reranking & answer generation |
| `qa_temperature` | `0.2` | Lowered from default `1.0` for more stable reranking |
| `embedding_model` | `text-embedding-v4` | Auto-configured `dimension=1024`, `batch_size=10` |
| `strong_similarity_threshold` | `0.8` | Task linking strong threshold (weight = `1.0`) |
| `weak_similarity_threshold` | `0.6` | Task linking weak threshold (edge weight = cosine sim) |
| `keyword_overlap_threshold` | `0.7` | Task linking keyword overlap threshold |
| `task_max_merge` | `10` | Max FAISS neighbors checked per task |
| `dataset_merge_k_neighbors` | `10` | Max FAISS neighbors checked per dataset |
| `dataset_merge_similarity_threshold` | `0.7` | Min cosine similarity to trigger dataset LLM judge |
| `download_workers` | `8` | Concurrent PDF downloads from `proceedings.neurips.cc` |
| `preprocess_workers` | `6` | Parallel PyMuPDF text extraction workers |
| `extract_workers` | `6` | Parallel LLM extraction workers |
| `retry_limit` | `3` | File-level extraction retries |
| `llm_retries` | `3` | DatasetMerger LLM retries (+ SDK `max_retries=5`, `timeout=120s`) |

### 2.2 Online Search & QA Parameters

| Parameter | Value Used | Notes |
| :--- | :---: | :--- |
| `top_k_datasets` (`--top-k`) | `10` | Evaluates Hit@1, @3, @5, @10 in a single pass |
| `qa_search_rate` | `2.0` | Passes `ceil(10 * 2.0) = 20` KG candidates to QA LLM |
| `initial_faiss_k` | `2` | Initial seed task candidates from FAISS (paper §7.1.4) |
| `similarity_threshold` | `0.85` | Direct seed task cosine similarity threshold |
| `min_seed_similarity` | `0.6` | Fallback seed task similarity threshold |
| `pagerank_alpha` | `0.85` | Personalized PageRank damping factor (paper §7.1.4) |

### 2.3 Software Environment

- **OS**: Windows (PowerShell)
- **Python**: `3.12.15` (Conda env `kats`)
- **Key packages**: `openai==1.108.1`, `faiss-cpu==1.12.0`, `pymupdf==1.26.4`, `tinydb==4.8.2`, `networkx==3.5`, `pandas==2.3.2`, `pyarrow==18.1.0`, `scikit-learn==1.7.2`, `disjoint-set`

---

## 3. Experimental Results on `CS-TDS_M`

Raw outputs are stored in [`outputs/CS-TDS_M/metrics.json`](outputs/CS-TDS_M/metrics.json) and [`outputs/CS-TDS_M/predictions.csv`](outputs/CS-TDS_M/predictions.csv).

### 3.1 Knowledge Graph & Efficiency (vs. Paper Table 1 & Table 5)

| Metric | Paper (`CS-TDS_M`) | This Reproduction (`qwen-plus` + `text-embedding-v4`) |
| :--- | :---: | :---: |
| Papers Downloaded & Processed | 628 | **628 / 628** (`Failed: 0`; 495 papers with datasets) |
| Extracted Dataset Mentions | ~1,779 | **1,840** |
| Unique Datasets After Entity Resolution | ~1,217 | **1,227** (613 duplicate nodes merged) |
| Task Nodes / Total KG Edges | — | **1,841** tasks / **11,019** edges (7,338 `similar_task` edges) |
| Offline Build Time | 5.2 h | **0.66 h** (2,370.85 s, with 6 concurrent workers) |
| Build LLM API Calls / Tokens | — / 21 M | **4,867 calls / 22.17 M tokens** (21.92M prompt + 0.25M completion) |
| Knowledge Base Storage Footprint | 255 MB | **75.8 MB** (TinyDB + Parquet + FAISS + GraphML + caches, excl. PDFs) |
| Avg. Search Latency (Searcher-only) | — | **0.214 s / query** |
| Avg. QA Latency (`top_k=10`) | 8.4 s (`top_k=5`) | **23.679 s / query** (`top_k=10`) |
| Avg. Per-Query QA Tokens (`top_k=10`) | 1,041 (`top_k=5`) | **3,358.1 tokens / query** (157,832 total across 47 queries) |

### 3.2 Retrieval Effectiveness (vs. Paper Table 4 & Figure 7, 47 Queries)

| System | Eval Protocol | Hit@1 | Hit@3 | Hit@5 | Hit@10 | EM (Top-1) | F1 (Top-1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Paper `KATS without LLM Rerank` (Fig. 7) | Human | 0.447 | 0.596 | 0.638 | 0.723 | — | — |
| **Ours `Searcher-only`** | **LLM-Judge (§3.2.3)** | **0.4894** | **0.5957** | **0.6170** | **0.7021** | **0.4043** | **0.4483** |
| **Ours `Searcher-only`** | Strict Normalized | 0.4043 | 0.4681 | 0.4894 | 0.5532 | 0.4043 | 0.4483 |
| Paper `KATS (ours)` (Table 4) | Human | 0.447 | 0.638 | 0.723 | 0.787 | 0.208 | 0.350 |
| **Ours `KATS Full QA`** | **LLM-Judge (§3.2.3)** | **0.4468** | **0.5532** | **0.6170** | **0.6596** | **0.3191** | **0.3575** |
| **Ours `KATS Full QA`** | Strict Normalized | 0.3191 | 0.3830 | 0.4468 | 0.4681 | 0.3191 | 0.3575 |

### 3.3 Key Observations

1. **Offline KG construction & graph retrieval closely reproduce the paper**: Unique resolved datasets (`1,227` vs `~1,217`), build token cost (`22.17M` vs `21M`), and `Searcher-only` Hit@1/3/5/10 (`0.489 / 0.596 / 0.617 / 0.702` vs Paper Figure 7's `0.447 / 0.596 / 0.638 / 0.723`) align very closely.
2. **Why `KATS Full QA` trailed `Searcher-only` slightly here**:
   - Under the original `qa_prompt.txt`, `qwen-plus` acted conservatively and refused to select any candidate on 2 queries (including Query #1 `CIFAR-10`, where `Searcher-only` had retrieved it at rank 9), and re-ranked other 3D scan datasets above `ShapeNet` on Query #36 (where `Searcher-only` ranked `ShapeNet` #1).
   - Running with `top_k=10` (passing 20 candidates and generating 10 detailed descriptions) also increased per-query QA tokens (`3,358` vs paper's `1,041` at `top_k=5`) and latency (`23.7s` vs `8.4s`).

---

## 4. Fixes Applied to Upstream KATS

To run KATS reliably on Windows with OpenAI-compatible providers (such as DashScope/Qwen), the following fixes were applied in [`KATS/src/task_oriented_dataset_search/`](KATS/src/task_oriented_dataset_search/):

1. **Custom `cache_root` fix** (`preprocessing/processor.py`, `pipeline.py`): Removed module-level hardcoded `CacheManager()` (`.cache`) so preprocessing writes into `cfg.cache_root`.
2. **Custom embedding model support** (`embedding/embedder.py`, `pipeline.py`): Added `embedding_model`, `embedding_api_key`, `embedding_api_base`, `embedding_batch_size`, and `embedding_dimension` to `PipelineConfig`, with auto-defaults for DashScope `text-embedding-v4` (`1024`-d, batch size `10`) and L2 vector normalization for FAISS `IndexFlatIP`.
3. **Windows non-ASCII path fix for FAISS** (`embedding/indexer.py`, `graph/task_merger.py`, `graph/dataset_merger.py`, `search/searcher.py`, `pipeline.py`): Added `read_faiss_index` / `write_faiss_index` with ASCII temp-file bridging so FAISS C++ `fopen` works cleanly under Chinese directory paths.
4. **Long-run robustness & token tracking** (`extraction/client.py`, `extraction/extractor.py`, `graph/dataset_merger.py`, `cli.py`): Added `timeout=120s`, `max_retries=5`, thread-safe LLM token accounting, periodic `DatasetMerger` checkpointing every 50 LLM calls, defensive JSON/keyword parsing, and fixed broken `cli.py` import.

---

## 5. How to Reproduce

```bash
# 1. Install patched KATS package in editable mode (Python 3.11+)
pip install -e ./KATS

# 2. Configure API credentials
cp .env.example .env
# Edit .env with your QWEN_API_KEY (or OPENAI_API_KEY)

# 3. Quick 5-paper smoke test
python run_reproduction.py --benchmark CS-TDS_M --smoke-n 5 --smoke-queries 5

# 4. Full CS-TDS_M reproduction (628 papers + 47 test queries)
python run_reproduction.py --benchmark CS-TDS_M --download-workers 8 --preprocess-workers 6 --extract-workers 6

# 5. Re-run evaluation only using existing built KG cache
python run_reproduction.py --benchmark CS-TDS_M --skip-download --skip-build
```

---

## 6. Repository Structure

```text
.
├── README.md                           # Reproduction report, parameters, models & results
├── run_reproduction.py                 # End-to-end downloader, builder & evaluator
├── .env.example                        # Environment variable template (no secrets)
├── .gitignore                          # Excludes .env, PDFs, caches, and logs
├── outputs/
│   └── CS-TDS_M/
│       ├── metrics.json                # Aggregated Table 4 & Table 5 metrics
│       └── predictions.csv             # Per-query ranked predictions & judge results (47 queries)
└── KATS/                               # Patched upstream KATS source & CS-TDS benchmark CSVs
    ├── src/task_oriented_dataset_search/
    ├── tests/benchmark/
    │   ├── CS-TDS_M/
    │   └── CS-TDS_L/
    └── ...
```

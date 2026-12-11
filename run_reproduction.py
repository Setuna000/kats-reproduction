#!/usr/bin/env python
"""
KATS Reproduction & CS-TDS Evaluation Runner
============================================
Supports:
- Automatic loading of `.env` (DashScope/Qwen OpenAI-compatible or OpenAI native).
- Resumable, concurrent downloading of CS-TDS_M / CS-TDS_L papers from NeurIPS URLs.
- Small-scale smoke testing (`--smoke-n 5 --smoke-queries 5`) before full benchmark runs.
- Offline KB construction (`TodsEngine.build()`) with timing, storage, and LLM token tracking.
- Online querying via both `engine.search()` (KG+Vector without LLM rerank) and `engine.qa()` (Full KATS).
- Automated evaluation of Paper Table 4 & Table 5 metrics:
  Hit Rate@1/3/5/10, EM (Top-1), F1 (Top-1), Offline Build Time, Storage Footprint,
  Build Token Cost, Per-Query Time Cost, Per-Query Token Cost.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from task_oriented_dataset_search.extraction.client import OpenAIClient
from task_oriented_dataset_search.pipeline import PipelineConfig, TodsEngine


ROOT_DIR = Path(__file__).resolve().parent
KATS_REPO_DIR = ROOT_DIR / "KATS"


def setup_logging(log_file: Optional[Path] = None, level: str = "INFO") -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        loaded[key] = val
        os.environ.setdefault(key, val)
    return loaded


def resolve_model_settings(args: argparse.Namespace) -> Dict[str, Any]:
    api_key = (
        args.api_key
        or os.environ.get("QWEN_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not api_key:
        raise ValueError(
            "No API key found. Set QWEN_API_KEY or OPENAI_API_KEY in .env or pass --api-key."
        )

    using_qwen = bool(os.environ.get("QWEN_API_KEY")) and not args.api_key
    api_base = (
        args.api_base
        or (os.environ.get("QWEN_BASE_URL") if using_qwen else None)
        or os.environ.get("OPENAI_BASE_URL")
    )
    model = (
        args.model
        or (os.environ.get("QWEN_MODEL") if using_qwen else None)
        or os.environ.get("OPENAI_MODEL")
        or "gpt-4o-mini"
    )
    qa_model = args.qa_model or model
    embedding_model = (
        args.embedding_model
        or (os.environ.get("QWEN_EMBEDDING_MODEL") if using_qwen else None)
        or os.environ.get("OPENAI_EMBEDDING_MODEL")
        or "text-embedding-3-small"
    )
    return {
        "api_key": api_key,
        "api_base": api_base,
        "model": model,
        "qa_model": qa_model,
        "embedding_model": embedding_model,
    }


def sanitize_filename(title: str, index: int) -> str:
    safe_title = "".join(
        c for c in str(title) if c.isalnum() or c in (" ", "_", "-")
    ).strip()
    safe_title = safe_title.replace(" ", "_")[:60] or f"doc_{index}"
    return f"{index:04d}_{safe_title}.pdf"


def download_single_pdf(
    index: int,
    url: str,
    title: str,
    out_dir: Path,
    proxy: Optional[str] = None,
    timeout: int = 30,
    retries: int = 3,
) -> Tuple[int, str, str]:
    filepath = out_dir / sanitize_filename(title, index)
    if filepath.exists() and filepath.stat().st_size > 1024:
        return index, "cached", str(filepath)

    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KATS-Repro/1.0"
        },
    )

    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            with opener.open(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 1024 or not data[:5].startswith(b"%PDF"):
                raise ValueError(
                    f"Downloaded payload does not look like a valid PDF ({len(data)} bytes)"
                )
            tmp_path = filepath.with_suffix(".pdf.tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(filepath)
            return index, "downloaded", str(filepath)
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(1.5 * attempt)

    return index, f"failed: {last_err}", str(filepath)


def prepare_corpus(
    build_csv: Path,
    corpus_dir: Path,
    limit: int = 0,
    workers: int = 4,
    proxy: Optional[str] = None,
) -> Dict[str, int]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(build_csv)
    if limit > 0:
        df = df.head(limit)

    tasks: List[Tuple[int, str, str]] = []
    for idx, row in df.iterrows():
        url = row.get("url")
        title = row.get("title", f"doc_{idx}")
        if pd.isna(url) or not str(url).strip():
            continue
        tasks.append((int(idx), str(url).strip(), str(title)))

    stats = {"total": len(tasks), "cached": 0, "downloaded": 0, "failed": 0}
    logging.info(
        f"Preparing corpus from {build_csv.name}: {len(tasks)} papers -> {corpus_dir}"
    )

    with ThreadPoolExecutor(max_workers=workers) as exe:
        futures = {
            exe.submit(download_single_pdf, idx, url, title, corpus_dir, proxy): idx
            for idx, url, title in tasks
        }
        done = 0
        for fut in as_completed(futures):
            idx, status, _ = fut.result()
            done += 1
            if status == "cached":
                stats["cached"] += 1
            elif status == "downloaded":
                stats["downloaded"] += 1
            else:
                stats["failed"] += 1
                logging.warning(f"Paper #{idx} download {status}")
            if done % 25 == 0 or done == len(tasks):
                logging.info(
                    f"Download progress: {done}/{len(tasks)} "
                    f"(downloaded={stats['downloaded']}, cached={stats['cached']}, failed={stats['failed']})"
                )

    return stats


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def normalize_dataset_name(name: str) -> str:
    text = str(name or "").lower().strip()
    text = re.sub(r"[\*`\"'()\[\]{}]", " ", text)
    text = re.sub(r"\b(dataset|datasets|corpus|benchmark|data)\b", " ", text)
    text = re.sub(r"[^a-z0-9\+\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_dataset_name(pred).split()
    gold_tokens = normalize_dataset_name(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def normalized_match(pred: str, gold: str) -> bool:
    np_str = normalize_dataset_name(pred)
    ng_str = normalize_dataset_name(gold)
    if not np_str or not ng_str:
        return False
    if np_str == ng_str:
        return True
    # Also handle exact compact match (e.g., "cifar 10" vs "cifar-10" vs "cifar10")
    cp = re.sub(r"[\s\-_]+", "", np_str)
    cg = re.sub(r"[\s\-_]+", "", ng_str)
    return cp == cg


def parse_qa_ranked_datasets(
    qa_text: str,
    candidate_titles: List[str],
    top_k: int,
    parser_client: Optional[OpenAIClient] = None,
) -> List[str]:
    """
    Extract ordered dataset titles recommended by KATS QAEngine natural-language output.
    Uses a lightweight LLM JSON extractor when parser_client is available so rejected
    datasets ("None of the following are relevant...") are never miscounted as predictions,
    with a regex fallback when running offline without LLM extraction.
    """
    if not qa_text or qa_text.startswith("ERROR:"):
        return []

    if parser_client is not None:
        prompt = (
            "Extract the ordered list of dataset names that the assistant ACTUALLY RECOMMENDS "
            "as relevant in the response below.\n"
            "Rules:\n"
            "- Preserve the exact ranking order from the response.\n"
            "- Do NOT include datasets that the assistant explicitly calls irrelevant, rejected, or not matching.\n"
            "- If the assistant states that NO dataset is relevant, return an empty list [].\n"
            f"- Return at most {top_k} dataset names.\n"
            'Return ONLY valid JSON: {"datasets": ["name1", "name2", ...]}\n\n'
            f"Assistant Response:\n{qa_text}"
        )
        try:
            resp = parser_client.chat(
                [{"role": "user", "content": prompt}], temperature=0.0
            )
            content = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                ds_list = parsed.get("datasets", [])
                if isinstance(ds_list, list):
                    cleaned: List[str] = []
                    seen = set()
                    for item in ds_list:
                        t = str(item).strip()
                        k = normalize_dataset_name(t)
                        if t and k and k not in seen:
                            seen.add(k)
                            cleaned.append(t)
                    return cleaned[:top_k]
        except Exception as e:
            logging.warning(f"LLM QA title extraction failed, falling back to regex: {e}")

    extracted: List[str] = []
    seen = set()

    def _add(raw_title: str) -> None:
        title = raw_title.strip().strip(":-–—.*`\"' ")
        title = re.sub(r"^(dataset\s*[:\-]\s*)", "", title, flags=re.IGNORECASE).strip()
        if not title or len(title) > 140:
            return
        key = normalize_dataset_name(title)
        if key and key not in seen:
            seen.add(key)
            extracted.append(title)

    # Fallback regex: numbered or bulleted bold titles
    for line in qa_text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        if re.search(r"\b(irrelevant|not relevant|unrelated)\b", line_s, re.IGNORECASE):
            continue
        m_item = re.match(
            r"^(?:###?\s*)?(?:\d+[\.\)]|[-*•✅])\s*\*\*(.+?)\*\*(?:\s*[:\-–—]\s*(.*))?$",
            line_s,
        )
        if m_item:
            bold_part = m_item.group(1).strip()
            rest_part = (m_item.group(2) or "").strip()
            if bold_part.lower() in {"dataset", "dataset name", "title"} and rest_part:
                _add(re.split(r"[\n(—–-]|:\s", rest_part, maxsplit=1)[0])
            else:
                _add(bold_part)
            continue

        m_num_plain = re.match(r"^\d+[\.\)]\s*([^:\n–—-]{2,80})\s*[:\-–—]", line_s)
        if m_num_plain:
            _add(m_num_plain.group(1))

    return extracted[:top_k]


def llm_judge_match(
    judge_client: OpenAIClient,
    task: str,
    ground_truth: str,
    predicted_list: List[str],
) -> Dict[str, Any]:
    """
    Mirrors KATS paper Section 3.2.3 relevance criteria:
    - Identical dataset
    - Variant or alias (e.g., MIMIC-III vs Medical Information Mart for Intensive Care III)
    - Functionally equivalent substitute from same dataset family or same task objective
    Returns the 1-based rank of the first relevant dataset (or None if none match).
    """
    if not predicted_list:
        return {"first_hit_rank": None, "matched_title": None, "reason": "empty predictions"}

    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(predicted_list))
    prompt = (
        "You are evaluating a task-oriented dataset search system following the CS-TDS benchmark protocol.\n"
        f"Task Query: {task}\n"
        f"Ground-Truth Dataset: {ground_truth}\n\n"
        f"Retrieved Ranked Datasets:\n{numbered}\n\n"
        "A retrieved dataset is considered RELEVANT if it satisfies ANY of these criteria:\n"
        "1. It is identical to the ground-truth dataset.\n"
        "2. It is a variant or alias of the ground-truth dataset (e.g., acronym vs full name, version variant).\n"
        "3. It is a functionally equivalent substitute from the same dataset family or serving the exact same task objective.\n\n"
        "Return ONLY a JSON object with keys:\n"
        '{"first_hit_rank": <integer 1..N or null if none relevant>, "matched_title": <string or null>, "reason": <short string>}'
    )
    try:
        resp = judge_client.chat(
            [{"role": "user", "content": prompt}], temperature=0.0
        )
        content = resp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            rank = parsed.get("first_hit_rank")
            if isinstance(rank, int) and 1 <= rank <= len(predicted_list):
                return {
                    "first_hit_rank": rank,
                    "matched_title": parsed.get("matched_title"),
                    "reason": parsed.get("reason", ""),
                }
            return {
                "first_hit_rank": None,
                "matched_title": None,
                "reason": parsed.get("reason", ""),
            }
    except Exception as e:
        logging.warning(f"LLM judge failed for gt='{ground_truth}': {e}")
    return {"first_hit_rank": None, "matched_title": None, "reason": "judge_error"}


def compute_metrics(
    records: List[Dict[str, Any]],
    pred_col: str,
    judge_rank_col: Optional[str] = None,
    ks: Tuple[int, ...] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"num_queries": 0}

    norm_hits = {k: 0 for k in ks}
    judge_hits = {k: 0 for k in ks}
    em_sum = 0.0
    f1_sum = 0.0

    for rec in records:
        gt = str(rec["ground_truth"])
        preds: List[str] = rec[pred_col]

        top1 = preds[0] if preds else ""
        if normalized_match(top1, gt):
            em_sum += 1.0
        f1_sum += token_f1(top1, gt)

        first_norm_rank: Optional[int] = None
        for idx, p in enumerate(preds, start=1):
            if normalized_match(p, gt):
                first_norm_rank = idx
                break
        for k in ks:
            if first_norm_rank is not None and first_norm_rank <= k:
                norm_hits[k] += 1

        if judge_rank_col:
            j_rank = rec.get(judge_rank_col)
            # Combine normalized hit and judge hit (strict hit is always a hit)
            effective_rank = j_rank
            if first_norm_rank is not None:
                effective_rank = (
                    min(first_norm_rank, j_rank)
                    if isinstance(j_rank, int)
                    else first_norm_rank
                )
            for k in ks:
                if effective_rank is not None and effective_rank <= k:
                    judge_hits[k] += 1

    result: Dict[str, Any] = {
        "num_queries": n,
        "exact_match_top1": round(em_sum / n, 4),
        "f1_top1": round(f1_sum / n, 4),
        "normalized_hit_rate": {f"@{k}": round(norm_hits[k] / n, 4) for k in ks},
    }
    if judge_rank_col:
        result["llm_judge_hit_rate"] = {
            f"@{k}": round(judge_hits[k] / n, 4) for k in ks
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KATS CS-TDS Reproduction & Automated Evaluation"
    )
    parser.add_argument(
        "--benchmark",
        choices=["CS-TDS_M", "CS-TDS_L"],
        default="CS-TDS_M",
        help="Benchmark subset to run.",
    )
    parser.add_argument(
        "--smoke-n",
        type=int,
        default=0,
        help="If > 0, run a smoke test using only the first N papers from Build CSV.",
    )
    parser.add_argument(
        "--smoke-queries",
        type=int,
        default=0,
        help="If > 0, evaluate only the first M test queries.",
    )
    parser.add_argument("--env-file", type=str, default=str(ROOT_DIR / ".env"))
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--qa-model", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    parser.add_argument("--proxy", type=str, default=None, help="HTTP(S) proxy for PDF downloads.")
    parser.add_argument("--corpus-dir", type=str, default=None)
    parser.add_argument("--cache-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--preprocess-workers", type=int, default=4)
    parser.add_argument("--extract-workers", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-qa", action="store_true", help="Only run KG+Vector Searcher (skip QA LLM rerank).")
    parser.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable LLM-as-a-Judge relevance scoring (compute normalized EM/F1/HitRate only).",
    )
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    load_dotenv_file(Path(args.env_file))
    model_cfg = resolve_model_settings(args)

    tag = (
        f"{args.benchmark}_smoke{args.smoke_n}"
        if args.smoke_n > 0
        else args.benchmark
    )
    bench_dir = KATS_REPO_DIR / "tests" / "benchmark" / args.benchmark
    build_csv = bench_dir / f"{args.benchmark}_Build_Data.csv"
    test_csv = bench_dir / f"{args.benchmark}_Test_Data.csv"

    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else ROOT_DIR / "data" / f"{tag}_corpus"
    cache_root = Path(args.cache_root) if args.cache_root else ROOT_DIR / f".cache_{tag}"
    output_dir = Path(args.output_dir) if args.output_dir else ROOT_DIR / "outputs" / tag
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(output_dir / "run.log", args.log_level)
    logging.info(
        f"Starting KATS runner | tag={tag} | model={model_cfg['model']} | "
        f"qa_model={model_cfg['qa_model']} | embedding_model={model_cfg['embedding_model']} | "
        f"api_base={model_cfg['api_base'] or 'OpenAI default'}"
    )

    download_stats: Dict[str, int] = {}
    if not args.skip_download:
        download_stats = prepare_corpus(
            build_csv=build_csv,
            corpus_dir=corpus_dir,
            limit=args.smoke_n,
            workers=args.download_workers,
            proxy=args.proxy,
        )
        if download_stats.get("downloaded", 0) + download_stats.get("cached", 0) == 0:
            raise RuntimeError("No PDFs available in corpus directory after download step.")

    config = PipelineConfig(
        input_folder=str(corpus_dir),
        api_key=model_cfg["api_key"],
        api_base=model_cfg["api_base"],
        cache_root=str(cache_root),
        model=model_cfg["model"],
        qa_model=model_cfg["qa_model"],
        qa_temperature=0.2,
        embedding_model=model_cfg["embedding_model"],
        preprocess_workers=args.preprocess_workers,
        extract_workers=args.extract_workers,
        retry_limit=3,
    )
    engine = TodsEngine(config=config)

    build_time_s = 0.0
    build_tokens = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not args.skip_build:
        engine.llm_client.reset_usage()
        t0 = time.perf_counter()
        engine.build()
        build_time_s = round(time.perf_counter() - t0, 2)
        build_tokens = engine.llm_client.get_usage()
        logging.info(
            f"Offline build completed in {build_time_s}s | LLM usage: {build_tokens}"
        )

    storage_mb = dir_size_mb(cache_root)

    # Load test queries
    df_test = pd.read_csv(test_csv)
    if args.smoke_queries > 0:
        df_test = df_test.head(args.smoke_queries)

    query_col = "task" if "task" in df_test.columns else "query"
    if query_col not in df_test.columns:
        raise ValueError(f"Cannot find 'task' or 'query' column in {test_csv}")

    judge_client = (
        None
        if args.no_llm_judge
        else OpenAIClient(
            api_key=model_cfg["api_key"],
            model=model_cfg["model"],
            base_url=model_cfg["api_base"],
            temperature=0.0,
        )
    )

    records: List[Dict[str, Any]] = []
    engine.qa_client.reset_usage()
    total_q = len(df_test)

    for idx, row in df_test.iterrows():
        task_text = row.get(query_col)
        gt = row.get("ground_truth", "")
        if pd.isna(task_text) or not str(task_text).strip():
            continue
        task_text = str(task_text).strip()
        gt = "" if pd.isna(gt) else str(gt).strip()

        logging.info(f"[{len(records)+1}/{total_q}] Querying: {task_text[:90]}...")

        t_s0 = time.perf_counter()
        try:
            search_docs = engine.search(task_text, top_k_datasets=args.top_k)
        except Exception as e:
            logging.error(f"Searcher failed on query {idx}: {e}")
            search_docs = []
        search_latency_s = round(time.perf_counter() - t_s0, 3)
        search_titles = [str(d.get("title", "")).strip() for d in search_docs if d.get("title")]

        qa_raw = ""
        qa_titles: List[str] = []
        qa_latency_s = 0.0
        if not args.skip_qa:
            t_q0 = time.perf_counter()
            try:
                qa_raw = engine.qa(task_text, top_k_datasets=args.top_k)
                qa_titles = parse_qa_ranked_datasets(
                    qa_raw, search_titles, args.top_k, parser_client=judge_client
                )
            except Exception as e:
                logging.error(f"QA failed on query {idx}: {e}")
                qa_raw = f"ERROR: {e}"
            qa_latency_s = round(time.perf_counter() - t_q0, 3)

        rec: Dict[str, Any] = {
            "query_id": int(idx),
            "task": task_text,
            "ground_truth": gt,
            "search_titles": search_titles,
            "qa_titles": qa_titles,
            "qa_raw_answer": qa_raw,
            "search_latency_s": search_latency_s,
            "qa_latency_s": qa_latency_s,
        }

        if judge_client is not None:
            s_judge = llm_judge_match(judge_client, task_text, gt, search_titles)
            rec["search_judge_rank"] = s_judge["first_hit_rank"]
            rec["search_judge_reason"] = s_judge["reason"]
            if not args.skip_qa:
                q_judge = llm_judge_match(judge_client, task_text, gt, qa_titles)
                rec["qa_judge_rank"] = q_judge["first_hit_rank"]
                rec["qa_judge_reason"] = q_judge["reason"]

        records.append(rec)

    qa_usage = engine.qa_client.get_usage()
    n_eval = len(records)
    avg_search_latency = (
        round(sum(r["search_latency_s"] for r in records) / n_eval, 3) if n_eval else 0.0
    )
    avg_qa_latency = (
        round(sum(r["qa_latency_s"] for r in records) / n_eval, 3) if n_eval else 0.0
    )
    avg_qa_tokens = (
        round(qa_usage["total_tokens"] / n_eval, 1) if (n_eval and not args.skip_qa) else 0.0
    )

    metrics_summary: Dict[str, Any] = {
        "benchmark": args.benchmark,
        "tag": tag,
        "models": {
            "extraction_model": model_cfg["model"],
            "qa_model": model_cfg["qa_model"],
            "embedding_model": model_cfg["embedding_model"],
            "api_base": model_cfg["api_base"] or "OpenAI default",
        },
        "download_stats": download_stats,
        "efficiency": {
            "offline_build_time_s": build_time_s,
            "offline_build_time_h": round(build_time_s / 3600, 4),
            "storage_footprint_mb": storage_mb,
            "build_llm_usage": build_tokens,
            "avg_search_latency_s": avg_search_latency,
            "avg_qa_latency_s": avg_qa_latency,
            "qa_llm_usage_total": qa_usage,
            "avg_per_query_qa_tokens": avg_qa_tokens,
        },
        "effectiveness": {
            "searcher_only": compute_metrics(
                records,
                pred_col="search_titles",
                judge_rank_col="search_judge_rank" if judge_client else None,
            ),
        },
    }
    if not args.skip_qa:
        metrics_summary["effectiveness"]["kats_full_qa"] = compute_metrics(
            records,
            pred_col="qa_titles",
            judge_rank_col="qa_judge_rank" if judge_client else None,
        )

    # Save predictions CSV & metrics JSON
    pred_rows = []
    for r in records:
        row_copy = dict(r)
        row_copy["search_titles"] = json.dumps(r["search_titles"], ensure_ascii=False)
        row_copy["qa_titles"] = json.dumps(r["qa_titles"], ensure_ascii=False)
        pred_rows.append(row_copy)
    pred_csv = output_dir / "predictions.csv"
    pd.DataFrame(pred_rows).to_csv(pred_csv, index=False, encoding="utf-8-sig")

    metrics_json = output_dir / "metrics.json"
    metrics_json.write_text(
        json.dumps(metrics_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logging.info(f"Saved predictions to: {pred_csv}")
    logging.info(f"Saved metrics to: {metrics_json}")
    print("\n=== KATS Evaluation Summary ===")
    print(json.dumps(metrics_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

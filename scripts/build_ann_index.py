"""Offline ANN Index Builder & Benchmark Suite (FlatIP vs HNSW_IP vs IVFFlat_IP).

Reconstructs raw float32 embeddings directly from existing FAISS IndexFlatIP stores
(no image/video re-encoding required), builds HNSW_IP and IVFFlat_IP index variants
alongside the original index.faiss (sharing metadata.json), and runs a comprehensive
latency + recall benchmark (both frame-level Top-K and video_max_pool Top-K).

Usage:
    python scripts/build_ann_index.py --dataset newsseek
    python scripts/build_ann_index.py --dataset newsseek --types HNSW_IP IVFFlat_IP --hnsw-m 32 --ivf-nlist 1024
    python scripts/build_ann_index.py --dataset newsseek --skip-build  # Benchmark existing indexes only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.storage.vector_store import (
    INDEX_VARIANT_FILENAMES,
    VectorStore,
    normalize_index_type,
)


def _generate_realistic_queries(
    vectors: np.ndarray,
    num_queries: int,
    seed: int = 42,
    noise_scale: float = 0.65,
) -> np.ndarray:
    """Generates in-distribution query vectors mimicking real cross-modal search.

    Perturbs randomly sampled dataset embeddings with isotropic Gaussian noise so
    query vectors sit on the same semantic manifold / cone as CLIP/SigLIP embeddings
    while having realistic cosine similarity margins (non-trivial nearest neighbors).
    """
    rng = np.random.default_rng(seed)
    n = vectors.shape[0]
    sample_n = min(num_queries, n)
    chosen_idx = rng.choice(n, size=sample_n, replace=False)
    base = vectors[chosen_idx].astype(np.float32, copy=True)

    # Add scaled unit-norm Gaussian noise so queries aren't trivial exact duplicates
    noise = rng.standard_normal(base.shape).astype(np.float32)
    faiss.normalize_L2(noise)
    queries = base + noise_scale * noise
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    faiss.normalize_L2(queries)
    return queries


def _top_k_distinct_videos(
    indices: np.ndarray,
    video_ids: Optional[List[Optional[str]]],
    k: int,
) -> List[str]:
    """Computes Top-K distinct video_ids using Video Max-Pooling order."""
    if video_ids is None:
        return [str(int(i)) for i in indices[:k] if i >= 0]

    seen: set[str] = set()
    kept: List[str] = []
    n_meta = len(video_ids)
    for idx in indices:
        if idx < 0 or idx >= n_meta:
            continue
        vid = video_ids[idx]
        key = vid if vid else str(int(idx))
        if key not in seen:
            seen.add(key)
            kept.append(key)
            if len(kept) >= k:
                break
    return kept


def _benchmark_single_config(
    store: VectorStore,
    queries: np.ndarray,
    gt_indices_k: np.ndarray,
    gt_videos_k: List[List[str]],
    video_ids: Optional[List[Optional[str]]],
    k: int = 10,
    fetch_k_vmp: int = 300,
    search_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Benchmarks latency and recall (frame-level @k and video_max_pool @k) for one config."""
    # Warmup
    store.search(queries[0], k=k, search_params=search_params)
    store.search(queries[0], k=fetch_k_vmp, search_params=search_params)

    latencies_k: List[float] = []
    recall_k_hits: List[float] = []
    recall_1_hits: List[float] = []

    for i in range(len(queries)):
        t0 = time.perf_counter()
        _, idx = store.search(queries[i], k=k, search_params=search_params)
        latencies_k.append((time.perf_counter() - t0) * 1000.0)

        gt_set = set(int(x) for x in gt_indices_k[i] if x >= 0)
        pred_set = set(int(x) for x in idx[:k] if x >= 0)
        recall_k_hits.append(len(gt_set & pred_set) / max(1, len(gt_set)))
        recall_1_hits.append(1.0 if (len(idx) > 0 and int(idx[0]) == int(gt_indices_k[i][0])) else 0.0)

    latencies_vmp: List[float] = []
    video_recall_hits: List[float] = []
    for i in range(len(queries)):
        t0 = time.perf_counter()
        _, idx_vmp = store.search(queries[i], k=fetch_k_vmp, search_params=search_params)
        latencies_vmp.append((time.perf_counter() - t0) * 1000.0)

        pred_vids = _top_k_distinct_videos(idx_vmp, video_ids, k=k)
        gt_vset = set(gt_videos_k[i])
        video_recall_hits.append(len(gt_vset & set(pred_vids)) / max(1, len(gt_vset)))

    return {
        "search_params": store.get_effective_search_params(k=k, search_params=search_params),
        "search_params_vmp": store.get_effective_search_params(k=fetch_k_vmp, search_params=search_params),
        f"recall_at_{k}_pct": round(float(np.mean(recall_k_hits) * 100.0), 2),
        "recall_at_1_pct": round(float(np.mean(recall_1_hits) * 100.0), 2),
        f"video_recall_at_{k}_pct": round(float(np.mean(video_recall_hits) * 100.0), 2),
        f"latency_k{k}_avg_ms": round(float(np.mean(latencies_k)), 3),
        f"latency_k{k}_p95_ms": round(float(np.percentile(latencies_k, 95)), 3),
        f"latency_k{fetch_k_vmp}_avg_ms": round(float(np.mean(latencies_vmp)), 3),
        f"latency_k{fetch_k_vmp}_p95_ms": round(float(np.percentile(latencies_vmp, 95)), 3),
    }


def build_and_benchmark_model(
    model_dir: Path,
    model_name: str,
    target_types: List[str],
    hnsw_params: Dict[str, Any],
    ivf_params: Dict[str, Any],
    num_queries: int = 100,
    k: int = 10,
    fetch_k_vmp: int = 300,
    skip_build: bool = False,
    skip_benchmark: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Builds requested ANN variants and benchmarks them against FlatIP for a single model store."""
    print(f"\n{'=' * 72}")
    print(f"[ANN Builder] Processing {model_name.upper()} store at: {model_dir}")
    print(f"{'=' * 72}")

    t_meta0 = time.perf_counter()
    shared_meta = VectorStore.load_metadata(model_dir)
    meta_load_ms = (time.perf_counter() - t_meta0) * 1000.0

    t_load0 = time.perf_counter()
    flat_store = VectorStore.load_db(model_dir, index_type="FlatIP", shared_metadata=shared_meta)
    flat_load_ms = (time.perf_counter() - t_load0) * 1000.0
    flat_size_mb = (model_dir / INDEX_VARIANT_FILENAMES["FlatIP"]).stat().st_size / (1024 * 1024)

    n_vectors = flat_store.count
    dim = flat_store.dim
    vectors = flat_store.reconstruct_vectors()

    model_report: Dict[str, Any] = {
        "model_name": model_name,
        "vectors": n_vectors,
        "dim": dim,
        "metadata_load_ms": round(meta_load_ms, 2),
        "indexes": {
            "FlatIP": {
                "file": INDEX_VARIANT_FILENAMES["FlatIP"],
                "file_size_mb": round(flat_size_mb, 2),
                "load_time_ms": round(flat_load_ms, 2),
                "build_time_sec": 0.0,
                "index_params": {},
            }
        },
    }

    built_stores: Dict[str, VectorStore] = {"FlatIP": flat_store}

    # 1. Build or load requested ANN variants
    for idx_type in target_types:
        if idx_type == "FlatIP":
            continue

        variant_path = model_dir / INDEX_VARIANT_FILENAMES[idx_type]
        if skip_build:
            if not variant_path.exists():
                print(f"[ANN Builder] Skipping {idx_type}: {variant_path} does not exist.")
                continue
            t0 = time.perf_counter()
            store = VectorStore.load_db(model_dir, index_type=idx_type, shared_metadata=shared_meta)
            load_ms = (time.perf_counter() - t0) * 1000.0
            size_mb = variant_path.stat().st_size / (1024 * 1024)
            built_stores[idx_type] = store
            model_report["indexes"][idx_type] = {
                "file": variant_path.name,
                "file_size_mb": round(size_mb, 2),
                "load_time_ms": round(load_ms, 2),
                "build_time_sec": None,
                "index_params": store.index_params,
            }
            continue

        params = dict(hnsw_params if idx_type == "HNSW_IP" else ivf_params)
        if idx_type == "IVFFlat_IP":
            # Keep nlist sensible if dataset is smaller than requested nlist
            max_sensible_nlist = max(1, min(params["nlist"], n_vectors))
            params["nlist"] = max_sensible_nlist
            params["nprobe"] = min(params["nprobe"], max_sensible_nlist)

        print(f"--> Building {idx_type} ({n_vectors:,} x {dim}D) with params={params} ...")
        t_build0 = time.perf_counter()
        ann_store = VectorStore(
            dim=dim,
            index_type=idx_type,
            model_name=flat_store.model_name,
            index_params=params,
        )
        ann_store.add_vectors(vectors, list(flat_store.metadata))
        build_sec = time.perf_counter() - t_build0
        print(f"--> Built {idx_type} in {build_sec:.2f}s")

        ann_store.save_index_variant(
            model_dir,
            extra_meta={"build_time_sec": round(build_sec, 3)},
        )

        # Measure fresh load latency from disk
        t_reload0 = time.perf_counter()
        reloaded_store = VectorStore.load_db(model_dir, index_type=idx_type, shared_metadata=shared_meta)
        load_ms = (time.perf_counter() - t_reload0) * 1000.0
        size_mb = variant_path.stat().st_size / (1024 * 1024)

        built_stores[idx_type] = reloaded_store
        model_report["indexes"][idx_type] = {
            "file": variant_path.name,
            "file_size_mb": round(size_mb, 2),
            "load_time_ms": round(load_ms, 2),
            "build_time_sec": round(build_sec, 3),
            "index_params": reloaded_store.index_params,
        }

    if skip_benchmark:
        return model_report

    # 2. Run Ground-Truth Exact FlatIP + ANN Benchmarks
    eff_fetch_vmp = min(fetch_k_vmp, n_vectors)
    eff_k = min(k, n_vectors)
    queries = _generate_realistic_queries(vectors, num_queries=num_queries, seed=seed)
    video_ids = [item.get("video_id") for item in flat_store.metadata]
    has_video_ids = any(v is not None for v in video_ids)
    vid_lookup = video_ids if has_video_ids else None

    print(f"--> Computing exact FlatIP ground truth on {len(queries)} queries (k={eff_k}, vmp_fetch_k={eff_fetch_vmp})...")
    gt_indices_k = np.empty((len(queries), eff_k), dtype=np.int64)
    gt_videos_k: List[List[str]] = []
    for i in range(len(queries)):
        _, idx_k = flat_store.search(queries[i], k=eff_k)
        gt_indices_k[i] = idx_k
        _, idx_vmp = flat_store.search(queries[i], k=eff_fetch_vmp)
        gt_videos_k.append(_top_k_distinct_videos(idx_vmp, vid_lookup, k=eff_k))

    flat_bm = _benchmark_single_config(
        flat_store,
        queries,
        gt_indices_k,
        gt_videos_k,
        vid_lookup,
        k=eff_k,
        fetch_k_vmp=eff_fetch_vmp,
    )
    flat_bm["speedup_k10"] = 1.0
    flat_bm["speedup_vmp"] = 1.0
    model_report["indexes"]["FlatIP"]["benchmark"] = flat_bm

    base_lat_k = max(flat_bm[f"latency_k{eff_k}_avg_ms"], 1e-6)
    base_lat_vmp = max(flat_bm[f"latency_k{eff_fetch_vmp}_avg_ms"], 1e-6)

    # Benchmark HNSW_IP default + ef_search sweep
    if "HNSW_IP" in built_stores:
        hnsw_store = built_stores["HNSW_IP"]
        default_bm = _benchmark_single_config(
            hnsw_store,
            queries,
            gt_indices_k,
            gt_videos_k,
            vid_lookup,
            k=eff_k,
            fetch_k_vmp=eff_fetch_vmp,
        )
        default_bm["speedup_k10"] = round(base_lat_k / max(default_bm[f"latency_k{eff_k}_avg_ms"], 1e-6), 2)
        default_bm["speedup_vmp"] = round(base_lat_vmp / max(default_bm[f"latency_k{eff_fetch_vmp}_avg_ms"], 1e-6), 2)
        model_report["indexes"]["HNSW_IP"]["benchmark"] = default_bm

        sweep_results = []
        for ef in (64, 128, 256):
            res = _benchmark_single_config(
                hnsw_store,
                queries,
                gt_indices_k,
                gt_videos_k,
                vid_lookup,
                k=eff_k,
                fetch_k_vmp=eff_fetch_vmp,
                search_params={"ef_search": ef},
            )
            res["configured_ef_search"] = ef
            res["speedup_k10"] = round(base_lat_k / max(res[f"latency_k{eff_k}_avg_ms"], 1e-6), 2)
            res["speedup_vmp"] = round(base_lat_vmp / max(res[f"latency_k{eff_fetch_vmp}_avg_ms"], 1e-6), 2)
            sweep_results.append(res)
        model_report["indexes"]["HNSW_IP"]["sweep"] = sweep_results

    # Benchmark IVFFlat_IP default + nprobe sweep
    if "IVFFlat_IP" in built_stores:
        ivf_store = built_stores["IVFFlat_IP"]
        default_bm = _benchmark_single_config(
            ivf_store,
            queries,
            gt_indices_k,
            gt_videos_k,
            vid_lookup,
            k=eff_k,
            fetch_k_vmp=eff_fetch_vmp,
        )
        default_bm["speedup_k10"] = round(base_lat_k / max(default_bm[f"latency_k{eff_k}_avg_ms"], 1e-6), 2)
        default_bm["speedup_vmp"] = round(base_lat_vmp / max(default_bm[f"latency_k{eff_fetch_vmp}_avg_ms"], 1e-6), 2)
        model_report["indexes"]["IVFFlat_IP"]["benchmark"] = default_bm

        nlist = int(ivf_store.index.nlist)
        sweep_results = []
        for nprobe in (8, 16, 32, 64):
            if nprobe > nlist:
                continue
            res = _benchmark_single_config(
                ivf_store,
                queries,
                gt_indices_k,
                gt_videos_k,
                vid_lookup,
                k=eff_k,
                fetch_k_vmp=eff_fetch_vmp,
                search_params={"nprobe": nprobe},
            )
            res["configured_nprobe"] = nprobe
            res["speedup_k10"] = round(base_lat_k / max(res[f"latency_k{eff_k}_avg_ms"], 1e-6), 2)
            res["speedup_vmp"] = round(base_lat_vmp / max(res[f"latency_k{eff_fetch_vmp}_avg_ms"], 1e-6), 2)
            sweep_results.append(res)
        model_report["indexes"]["IVFFlat_IP"]["sweep"] = sweep_results

    _print_model_summary(model_report, k=eff_k, fetch_k_vmp=eff_fetch_vmp)
    return model_report


def _print_model_summary(report: Dict[str, Any], k: int, fetch_k_vmp: int) -> None:
    print(f"\n--- Benchmark Summary: {report['model_name'].upper()} ({report['vectors']:,} x {report['dim']}D) ---")
    header = (
        f"{'Index':<14} {'Size(MB)':>8} {'Build(s)':>8} "
        f"{f'k={k}(ms)':>9} {'Spdup':>7} {f'k={fetch_k_vmp}(ms)':>10} {'Spdup':>7} "
        f"{f'R@{k}':>7} {'VidR@10':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in ("FlatIP", "HNSW_IP", "IVFFlat_IP"):
        entry = report["indexes"].get(name)
        if not entry or "benchmark" not in entry:
            continue
        bm = entry["benchmark"]
        build_str = f"{entry['build_time_sec']:.1f}" if entry["build_time_sec"] is not None else "-"
        print(
            f"{name:<14} {entry['file_size_mb']:>8.1f} {build_str:>8} "
            f"{bm[f'latency_k{k}_avg_ms']:>9.2f} {bm['speedup_k10']:>6.1f}x "
            f"{bm[f'latency_k{fetch_k_vmp}_avg_ms']:>10.2f} {bm['speedup_vmp']:>6.1f}x "
            f"{bm[f'recall_at_{k}_pct']:>6.2f}% {bm[f'video_recall_at_{k}_pct']:>7.2f}%"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build HNSW_IP & IVFFlat_IP FAISS indexes from existing IndexFlatIP stores and benchmark them."
    )
    parser.add_argument("--dataset", default="newsseek", help="Dataset directory under storage/ (default: newsseek)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["clip", "siglip"],
        help="Model sub-stores to process (default: clip siglip)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["HNSW_IP", "IVFFlat_IP"],
        help="ANN index types to build (default: HNSW_IP IVFFlat_IP)",
    )
    parser.add_argument("--hnsw-m", type=int, default=32, help="HNSW graph degree M (default: 32)")
    parser.add_argument(
        "--hnsw-ef-construction", type=int, default=200, help="HNSW efConstruction (default: 200)"
    )
    parser.add_argument("--hnsw-ef-search", type=int, default=128, help="HNSW default efSearch (default: 128)")
    parser.add_argument("--ivf-nlist", type=int, default=1024, help="IVFFlat number of clusters nlist (default: 1024)")
    parser.add_argument("--ivf-nprobe", type=int, default=32, help="IVFFlat default nprobe (default: 32)")
    parser.add_argument("--num-queries", type=int, default=100, help="Number of benchmark queries (default: 100)")
    parser.add_argument("--k", type=int, default=10, help="Top-K for frame & video recall (default: 10)")
    parser.add_argument(
        "--fetch-k-vmp",
        type=int,
        default=300,
        help="Candidate fetch K simulating video_max_pool (default: 300)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for benchmark queries")
    parser.add_argument("--skip-build", action="store_true", help="Benchmark existing saved indexes without rebuilding")
    parser.add_argument("--skip-benchmark", action="store_true", help="Build indexes only without running benchmark")
    parser.add_argument("--output", default=None, help="Output JSON report path (default: storage/<dataset>/ann_index_benchmark.json)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_types = [normalize_index_type(t) for t in args.types]

    storage_root = ROOT_DIR / "storage" / args.dataset
    if not storage_root.exists():
        raise FileNotFoundError(f"Dataset storage folder not found: {storage_root}")

    hnsw_params = {
        "M": args.hnsw_m,
        "ef_construction": args.hnsw_ef_construction,
        "ef_search": args.hnsw_ef_search,
    }
    ivf_params = {
        "nlist": args.ivf_nlist,
        "nprobe": args.ivf_nprobe,
    }

    full_report: Dict[str, Any] = {
        "dataset": args.dataset,
        "timestamp_unix": int(time.time()),
        "cpu_count": os.cpu_count(),
        "faiss_version": getattr(faiss, "__version__", "unknown"),
        "faiss_threads": faiss.omp_get_max_threads(),
        "benchmark_config": {
            "num_queries": args.num_queries,
            "k": args.k,
            "fetch_k_vmp": args.fetch_k_vmp,
            "seed": args.seed,
        },
        "models": {},
    }

    for model_name in args.models:
        model_dir = storage_root / model_name
        if not (model_dir / "index.faiss").exists() or not (model_dir / "metadata.json").exists():
            print(f"[ANN Builder] Skipping '{model_name}': missing index.faiss or metadata.json in {model_dir}")
            continue

        model_rep = build_and_benchmark_model(
            model_dir=model_dir,
            model_name=model_name,
            target_types=target_types,
            hnsw_params=hnsw_params,
            ivf_params=ivf_params,
            num_queries=args.num_queries,
            k=args.k,
            fetch_k_vmp=args.fetch_k_vmp,
            skip_build=args.skip_build,
            skip_benchmark=args.skip_benchmark,
            seed=args.seed,
        )
        full_report["models"][model_name] = model_rep

    if not args.skip_benchmark:
        out_path = Path(args.output) if args.output else (storage_root / "ann_index_benchmark.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        print(f"\n[ANN Builder] Saved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()

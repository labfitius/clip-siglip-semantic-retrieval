"""Comprehensive test suite for FAISS ANN Indexing (FlatIP vs HNSW_IP vs IVFFlat_IP).

Covers:
1. VectorStore unit tests: normalization, no input mutation, IVF auto-train & clamping,
   HNSW dynamic efSearch boost for large k, thread-safe per-call search_params,
   convert_index, shared metadata persistence, and vector reconstruction roundtrip.
2. NewsSeek 164,476-vector store integration: recall vs exact FlatIP and real speedup.
3. FastAPI end-to-end API tests: /api/status, /api/index-benchmark, /api/search across
   auto/FlatIP/HNSW_IP/IVFFlat_IP & aliases, /api/search-image, runtime overrides,
   shared-metadata memory check, and HTTP 400 validation errors.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import server
from src.storage.vector_store import (
    SUPPORTED_INDEX_TYPES,
    VectorStore,
    normalize_index_type,
)


def _make_clustered_vectors(
    n: int = 2000,
    dim: int = 64,
    n_clusters: int = 20,
    seed: int = 123,
) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    assigns = rng.integers(0, n_clusters, size=n)
    noise = rng.standard_normal((n, dim)).astype(np.float32) * 0.25
    vecs = centers[assigns] + noise
    # Intentionally scale norms != 1 to verify L2 normalization works properly
    scales = rng.uniform(0.5, 5.0, size=(n, 1)).astype(np.float32)
    vecs = (vecs * scales).astype(np.float32)
    meta = [
        {"id": f"item_{i}", "video_id": f"vid_{assigns[i]:03d}", "timestamp_sec": float(i % 100)}
        for i in range(n)
    ]
    return vecs, meta


class TestVectorStoreANNUnit(unittest.TestCase):
    def test_index_type_normalization_and_validation(self):
        self.assertEqual(normalize_index_type("FlatIP"), "FlatIP")
        self.assertEqual(normalize_index_type("flat"), "FlatIP")
        self.assertEqual(normalize_index_type("exact"), "FlatIP")
        self.assertEqual(normalize_index_type("FlatL2"), "FlatL2")
        self.assertEqual(normalize_index_type("hnsw"), "HNSW_IP")
        self.assertEqual(normalize_index_type("HNSW_IP"), "HNSW_IP")
        self.assertEqual(normalize_index_type("hnsw-ip"), "HNSW_IP")
        self.assertEqual(normalize_index_type("ivf"), "IVFFlat_IP")
        self.assertEqual(normalize_index_type("ivfflat"), "IVFFlat_IP")
        self.assertEqual(normalize_index_type("IVF_Flat"), "IVFFlat_IP")

        for bad in ("", "   ", "PQ64", "unknown_index"):
            with self.assertRaises(ValueError):
                normalize_index_type(bad)

    def test_l2_normalization_and_no_caller_mutation(self):
        vecs, meta = _make_clustered_vectors(n=400, dim=32, n_clusters=8, seed=7)
        vecs_snapshot = vecs.copy()
        query_raw = vecs[0] * 3.7  # deliberately unnormalized
        query_snapshot = query_raw.copy()

        for idx_type, params in (
            ("FlatIP", None),
            ("HNSW_IP", {"M": 16, "ef_construction": 100, "ef_search": 64}),
            ("IVFFlat_IP", {"nlist": 16, "nprobe": 8}),
        ):
            with self.subTest(index_type=idx_type):
                store = VectorStore(dim=32, index_type=idx_type, model_name="clip", index_params=params)
                store.add_vectors(vecs, meta)
                # Caller vectors must remain untouched
                np.testing.assert_array_equal(vecs, vecs_snapshot)

                dists, idxs = store.search(query_raw, k=5)
                np.testing.assert_array_equal(query_raw, query_snapshot)
                self.assertEqual(int(idxs[0]), 0)
                self.assertAlmostEqual(float(dists[0]), 1.0, places=4)

    def test_ivf_clamps_nlist_gracefully_on_small_dataset(self):
        vecs, meta = _make_clustered_vectors(n=50, dim=32, n_clusters=5, seed=9)
        store = VectorStore(dim=32, index_type="IVFFlat_IP", index_params={"nlist": 1024, "nprobe": 32})
        store.add_vectors(vecs, meta)
        self.assertEqual(store.count, 50)
        self.assertLessEqual(store.index.nlist, 50)
        dists, idxs = store.search(vecs[10], k=5)
        self.assertEqual(int(idxs[0]), 10)
        self.assertAlmostEqual(float(dists[0]), 1.0, places=4)

    def test_hnsw_and_ivfflat_high_recall_vs_flatip(self):
        vecs, meta = _make_clustered_vectors(n=2000, dim=64, n_clusters=25, seed=42)
        flat = VectorStore(dim=64, index_type="FlatIP")
        flat.add_vectors(vecs, meta)

        hnsw = flat.convert_index("HNSW_IP", {"M": 32, "ef_construction": 200, "ef_search": 128})
        ivf = flat.convert_index("IVFFlat_IP", {"nlist": 32, "nprobe": 12})

        rng = np.random.default_rng(999)
        queries = vecs[:50] + rng.standard_normal((50, 64)).astype(np.float32) * 0.2

        for name, ann in (("HNSW_IP", hnsw), ("IVFFlat_IP", ivf)):
            recalls = []
            for q in queries:
                _, gt_idx = flat.search(q, k=10)
                _, pred_idx = ann.search(q, k=10)
                recalls.append(len(set(gt_idx.tolist()) & set(pred_idx.tolist())) / 10.0)
            mean_recall = float(np.mean(recalls))
            self.assertGreaterEqual(mean_recall, 0.95, msg=f"{name} Recall@10 too low: {mean_recall:.3f}")

    def test_hnsw_dynamic_ef_search_boost_for_large_k(self):
        vecs, meta = _make_clustered_vectors(n=600, dim=32, n_clusters=10, seed=11)
        hnsw = VectorStore(dim=32, index_type="HNSW_IP", index_params={"M": 16, "ef_construction": 100, "ef_search": 32})
        hnsw.add_vectors(vecs, meta)

        eff = hnsw.get_effective_search_params(k=300)
        self.assertGreaterEqual(eff["ef_search"], 300)

        dists, idxs = hnsw.search(vecs[5], k=300)
        self.assertEqual(len(idxs), 300)
        self.assertEqual(int(idxs[0]), 5)
        self.assertTrue(np.all(np.diff(dists) <= 1e-5))

    def test_thread_safe_concurrent_search_with_different_params(self):
        vecs, meta = _make_clustered_vectors(n=800, dim=32, n_clusters=16, seed=15)
        hnsw = VectorStore(dim=32, index_type="HNSW_IP", index_params={"M": 16, "ef_construction": 100, "ef_search": 64})
        hnsw.add_vectors(vecs, meta)
        ivf = VectorStore(dim=32, index_type="IVFFlat_IP", index_params={"nlist": 16, "nprobe": 4})
        ivf.add_vectors(vecs, meta)

        def run_hnsw(i: int) -> int:
            _, idxs = hnsw.search(vecs[i], k=5, search_params={"ef_search": 32 + (i % 4) * 32})
            return int(idxs[0])

        def run_ivf(i: int) -> int:
            _, idxs = ivf.search(vecs[i], k=5, search_params={"nprobe": 2 + (i % 6)})
            return int(idxs[0])

        with ThreadPoolExecutor(max_workers=8) as ex:
            hnsw_top1 = list(ex.map(run_hnsw, range(40)))
            ivf_top1 = list(ex.map(run_ivf, range(40)))

        self.assertEqual(hnsw_top1, list(range(40)))
        self.assertEqual(ivf_top1, list(range(40)))

    def test_shared_metadata_persistence_and_variant_discovery(self):
        vecs, meta = _make_clustered_vectors(n=500, dim=32, n_clusters=10, seed=21)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            flat = VectorStore(dim=32, index_type="FlatIP", model_name="clip")
            flat.add_vectors(vecs, meta)
            flat.save_db(folder)

            self.assertEqual(VectorStore.discover_available_indexes(folder), ["FlatIP"])
            with self.assertRaises(FileNotFoundError):
                VectorStore.load_db(folder, index_type="HNSW_IP")

            hnsw = flat.convert_index("HNSW_IP", {"M": 16, "ef_construction": 80, "ef_search": 64})
            hnsw.save_index_variant(folder, extra_meta={"build_time_sec": 0.1})

            ivf = flat.convert_index("IVFFlat_IP", {"nlist": 16, "nprobe": 6})
            ivf.save_index_variant(folder, extra_meta={"build_time_sec": 0.1})

            avail = VectorStore.discover_available_indexes(folder)
            self.assertEqual(avail, ["FlatIP", "HNSW_IP", "IVFFlat_IP"])

            shared = VectorStore.load_metadata(folder)
            s_flat = VectorStore.load_db(folder, index_type="FlatIP", shared_metadata=shared)
            s_hnsw = VectorStore.load_db(folder, index_type="hnsw", shared_metadata=shared)
            s_ivf = VectorStore.load_db(folder, index_type="ivf", shared_metadata=shared)

            self.assertEqual(s_flat.index_type, "FlatIP")
            self.assertEqual(s_hnsw.index_type, "HNSW_IP")
            self.assertEqual(s_ivf.index_type, "IVFFlat_IP")
            self.assertEqual(s_hnsw.index_params["ef_search"], 64)
            self.assertEqual(s_ivf.index_params["nlist"], 16)
            self.assertEqual(s_ivf.index_params["nprobe"], 6)
            # Shared metadata list identity (no memory duplication)
            self.assertIs(s_flat.metadata, s_hnsw.metadata)
            self.assertIs(s_flat.metadata, s_ivf.metadata)

    def test_reconstruct_vectors_roundtrip(self):
        vecs, meta = _make_clustered_vectors(n=300, dim=32, n_clusters=8, seed=33)
        expected = vecs.copy()
        norms = np.linalg.norm(expected, axis=1, keepdims=True)
        expected = expected / norms

        for idx_type, params in (
            ("FlatIP", None),
            ("HNSW_IP", {"M": 16, "ef_construction": 80, "ef_search": 64}),
            ("IVFFlat_IP", {"nlist": 10, "nprobe": 4}),
        ):
            with self.subTest(index_type=idx_type):
                store = VectorStore(dim=32, index_type=idx_type, index_params=params)
                store.add_vectors(vecs, meta)
                reconstructed = store.reconstruct_vectors()
                self.assertEqual(reconstructed.shape, expected.shape)
                np.testing.assert_allclose(reconstructed, expected, atol=1e-5)


class TestNewsSeekANNIntegrationAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app)

    def test_newsseek_ann_files_and_benchmark_json_exist(self):
        for model in ("clip", "siglip"):
            folder = ROOT_DIR / "storage" / "newsseek" / model
            avail = VectorStore.discover_available_indexes(folder)
            self.assertIn("FlatIP", avail)
            self.assertIn("HNSW_IP", avail)
            self.assertIn("IVFFlat_IP", avail)

        bm_path = ROOT_DIR / "storage" / "newsseek" / "ann_index_benchmark.json"
        self.assertTrue(bm_path.exists(), msg="Run scripts/build_ann_index.py --dataset newsseek first")
        with open(bm_path, "r", encoding="utf-8") as f:
            bm = json.load(f)
        self.assertIn("clip", bm["models"])
        self.assertIn("siglip", bm["models"])

        for model in ("clip", "siglip"):
            m = bm["models"][model]["indexes"]
            # HNSW and IVFFlat must be genuinely faster than FlatIP and preserve high recall
            self.assertGreater(m["HNSW_IP"]["benchmark"]["speedup_k10"], 3.0)
            self.assertGreater(m["IVFFlat_IP"]["benchmark"]["speedup_k10"], 2.0)
            self.assertGreaterEqual(m["HNSW_IP"]["benchmark"]["recall_at_10_pct"], 95.0)
            self.assertGreaterEqual(m["IVFFlat_IP"]["benchmark"]["recall_at_10_pct"], 90.0)

    def test_status_and_index_benchmark_endpoints(self):
        r_status = self.client.get("/api/status")
        self.assertEqual(r_status.status_code, 200)
        st = r_status.json()
        self.assertEqual(st["supported_indexes"], list(SUPPORTED_INDEX_TYPES))
        ns = st["datasets"]["newsseek"]
        self.assertTrue(ns["ready"])
        self.assertEqual(ns["clip_vectors"], 164476)
        self.assertEqual(ns["siglip_vectors"], 164476)
        self.assertEqual(ns["available_indexes"], ["FlatIP", "HNSW_IP", "IVFFlat_IP"])
        self.assertEqual(ns["default_index"], "HNSW_IP")

        r_bm = self.client.get("/api/index-benchmark?dataset=newsseek")
        self.assertEqual(r_bm.status_code, 200)
        bm = r_bm.json()
        self.assertTrue(bm["ready"])
        self.assertIn("clip", bm["models"])
        self.assertIn("siglip", bm["models"])

    def test_api_search_across_all_index_types_and_speedup(self):
        q = "Người đi xe máy trên đường phố đông đúc"

        # Default (auto) resolves to HNSW_IP on NewsSeek
        r_auto = self.client.post("/api/search", json={"query": q, "dataset": "newsseek", "k": 10})
        self.assertEqual(r_auto.status_code, 200)
        d_auto = r_auto.json()
        self.assertEqual(d_auto["index_type"], "HNSW_IP")
        self.assertEqual(d_auto["benchmark"]["clip"]["index_type"], "HNSW_IP")
        self.assertEqual(d_auto["benchmark"]["siglip"]["index_type"], "HNSW_IP")
        self.assertEqual(d_auto["clip_results"][0]["video_id"], "kIRP3hZJuG8")
        self.assertEqual(d_auto["siglip_results"][0]["video_id"], "kIRP3hZJuG8")

        # Compare FlatIP vs HNSW_IP vs IVFFlat_IP (also testing aliases & runtime overrides)
        latencies = {}
        top_videos = {}
        for req_type, expected_canonical, extra in (
            ("flat", "FlatIP", {}),
            ("hnsw", "HNSW_IP", {"ef_search": 128}),
            ("ivf", "IVFFlat_IP", {"nprobe": 32}),
        ):
            payload = {
                "query": q,
                "dataset": "newsseek",
                "k": 10,
                "index_type": req_type,
                **extra,
            }
            # Warmup once, then measure
            r = self.client.post("/api/search", json=payload)
            self.assertEqual(r.status_code, 200, msg=r.text)
            r = self.client.post("/api/search", json=payload)
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["index_type"], expected_canonical)
            self.assertEqual(len(data["clip_results"]), 10)
            self.assertEqual(len(data["siglip_results"]), 10)
            self.assertEqual(data["clip_results"][0]["video_id"], "kIRP3hZJuG8")
            self.assertEqual(data["siglip_results"][0]["video_id"], "kIRP3hZJuG8")

            if expected_canonical == "HNSW_IP":
                fetch_k = data["benchmark"]["siglip"]["fetch_k"]
                self.assertGreaterEqual(fetch_k, 300)
                self.assertGreaterEqual(data["benchmark"]["siglip"]["search_params"]["ef_search"], fetch_k)
            elif expected_canonical == "IVFFlat_IP":
                self.assertEqual(data["benchmark"]["siglip"]["search_params"]["nprobe"], 32)

            latencies[expected_canonical] = (
                data["benchmark"]["clip"]["search_latency_ms"],
                data["benchmark"]["siglip"]["search_latency_ms"],
            )
            top_videos[expected_canonical] = {x["video_id"] for x in data["siglip_results"]}

        # ANN indexes must be faster than FlatIP on both CLIP & SigLIP
        self.assertLess(latencies["HNSW_IP"][0], latencies["FlatIP"][0])
        self.assertLess(latencies["HNSW_IP"][1], latencies["FlatIP"][1])
        self.assertLess(latencies["IVFFlat_IP"][0], latencies["FlatIP"][0])
        self.assertLess(latencies["IVFFlat_IP"][1], latencies["FlatIP"][1])

        # High Top-10 video overlap with exact FlatIP
        hnsw_overlap = len(top_videos["FlatIP"] & top_videos["HNSW_IP"])
        ivf_overlap = len(top_videos["FlatIP"] & top_videos["IVFFlat_IP"])
        self.assertGreaterEqual(hnsw_overlap, 8, msg=f"HNSW video overlap too low: {hnsw_overlap}/10")
        self.assertGreaterEqual(ivf_overlap, 8, msg=f"IVFFlat video overlap too low: {ivf_overlap}/10")

        # Shared metadata check across loaded server stores (zero metadata RAM duplication)
        s_flat = server.get_dataset_stores("newsseek", "FlatIP")
        s_hnsw = server.get_dataset_stores("newsseek", "HNSW_IP")
        s_ivf = server.get_dataset_stores("newsseek", "IVFFlat_IP")
        self.assertIs(s_flat.clip.metadata, s_hnsw.clip.metadata)
        self.assertIs(s_flat.clip.metadata, s_ivf.clip.metadata)
        self.assertIs(s_flat.siglip.metadata, s_hnsw.siglip.metadata)
        self.assertIs(s_flat.siglip.metadata, s_ivf.siglip.metadata)

    def test_api_search_image_with_ann_indexes(self):
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), color=(180, 90, 40)).save(buf, format="PNG")
        img_bytes = buf.getvalue()

        for idx_type in ("HNSW_IP", "IVFFlat_IP"):
            r = self.client.post(
                "/api/search-image",
                files={"file": ("probe.png", img_bytes, "image/png")},
                data={"dataset": "newsseek", "k": "6", "dedup_mode": "video_max_pool", "index_type": idx_type},
            )
            self.assertEqual(r.status_code, 200, msg=r.text)
            data = r.json()
            self.assertEqual(data["index_type"], idx_type)
            self.assertEqual(len(data["clip_results"]), 6)
            self.assertEqual(len(data["siglip_results"]), 6)

    def test_api_validation_errors(self):
        r_bad_idx = self.client.post(
            "/api/search",
            json={"query": "firefighter", "dataset": "newsseek", "index_type": "InvalidIndex"},
        )
        self.assertEqual(r_bad_idx.status_code, 400)

        r_bad_ef = self.client.post(
            "/api/search",
            json={"query": "firefighter", "dataset": "newsseek", "index_type": "HNSW_IP", "ef_search": 0},
        )
        self.assertEqual(r_bad_ef.status_code, 400)

        r_bad_nprobe = self.client.post(
            "/api/search",
            json={"query": "firefighter", "dataset": "newsseek", "index_type": "IVFFlat_IP", "nprobe": 0},
        )
        self.assertEqual(r_bad_nprobe.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

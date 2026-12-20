from __future__ import annotations

import os
import sys
import json
from typing import Any, List, Dict, Optional, Tuple, Union
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np

if sys.platform == "darwin":
    # Prevent OpenMP thread-pool clash between PyTorch and FAISS on macOS (SIGSEGV 139)
    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass


SUPPORTED_INDEX_TYPES: tuple[str, ...] = ("FlatIP", "FlatL2", "HNSW_IP", "IVFFlat_IP")
INNER_PRODUCT_INDEX_TYPES: tuple[str, ...] = ("FlatIP", "HNSW_IP", "IVFFlat_IP")

INDEX_TYPE_ALIASES: dict[str, str] = {
    "flat": "FlatIP",
    "flatip": "FlatIP",
    "flat_ip": "FlatIP",
    "exact": "FlatIP",
    "flatl2": "FlatL2",
    "flat_l2": "FlatL2",
    "hnsw": "HNSW_IP",
    "hnswip": "HNSW_IP",
    "hnsw_ip": "HNSW_IP",
    "ivf": "IVFFlat_IP",
    "ivfflat": "IVFFlat_IP",
    "ivf_flat": "IVFFlat_IP",
    "ivfflat_ip": "IVFFlat_IP",
    "ivf_flat_ip": "IVFFlat_IP",
}

INDEX_VARIANT_FILENAMES: dict[str, str] = {
    "FlatIP": "index.faiss",
    "FlatL2": "index.faiss",
    "HNSW_IP": "index_hnsw.faiss",
    "IVFFlat_IP": "index_ivfflat.faiss",
}

DEFAULT_INDEX_PARAMS: dict[str, dict[str, Any]] = {
    "FlatIP": {},
    "FlatL2": {},
    "HNSW_IP": {"M": 32, "ef_construction": 200, "ef_search": 128},
    "IVFFlat_IP": {"nlist": 1024, "nprobe": 32},
}


def normalize_index_type(index_type: str) -> str:
    """Normalizes canonical names or short aliases (e.g. 'hnsw', 'ivf', 'flat') to a supported index_type."""
    if not isinstance(index_type, str) or not index_type.strip():
        raise ValueError(f"index_type must be one of {SUPPORTED_INDEX_TYPES}")
    raw = index_type.strip()
    if raw in SUPPORTED_INDEX_TYPES:
        return raw
    key = raw.lower().replace("-", "_")
    if key in INDEX_TYPE_ALIASES:
        return INDEX_TYPE_ALIASES[key]
    raise ValueError(
        f"Unsupported index_type '{index_type}'. Supported: {SUPPORTED_INDEX_TYPES} "
        f"(aliases: flat, hnsw, ivf, ivfflat)."
    )


def infer_index_type(index: faiss.Index) -> str:
    """Infers canonical VectorStore index_type from a loaded FAISS Index instance."""
    if isinstance(index, faiss.IndexHNSW):
        return "HNSW_IP"
    if isinstance(index, faiss.IndexIVF):
        return "IVFFlat_IP"
    if isinstance(index, faiss.IndexFlatL2):
        return "FlatL2"
    if isinstance(index, faiss.IndexFlatIP):
        return "FlatIP"
    if getattr(index, "metric_type", faiss.METRIC_INNER_PRODUCT) == faiss.METRIC_L2:
        return "FlatL2"
    return "FlatIP"


def _sidecar_meta_path(index_path: Path) -> Path:
    return index_path.with_suffix(".meta.json")


class VectorStore:
    """FAISS-based Vector Store for Cross-Modal Semantic Retrieval.

    Supports:
    - Exact Cosine Similarity search via IndexFlatIP (L2 normalized vectors).
    - Exact L2 distance search via IndexFlatL2.
    - High-speed ANN Graph search via IndexHNSWFlat (METRIC_INNER_PRODUCT).
    - High-speed ANN Inverted File search via IndexIVFFlat (METRIC_INNER_PRODUCT).
    - Shared metadata persistence (metadata.json) across multiple FAISS index variants.
    """

    def __init__(
        self,
        dim: int = 512,
        index_type: str = "FlatIP",
        model_name: str = "clip",
        index_params: Optional[dict[str, Any]] = None,
    ) -> None:
        canonical = normalize_index_type(index_type)
        self.dim: int = int(dim)
        self.index_type: str = canonical
        self.model_name: str = model_name
        self.index_params: dict[str, Any] = dict(DEFAULT_INDEX_PARAMS.get(canonical, {}))
        if index_params:
            self.index_params.update(index_params)
        self.index: faiss.Index = self._create_index()
        self.metadata: list[dict[str, Any]] = []

    def _uses_inner_product(self) -> bool:
        return self.index_type in INNER_PRODUCT_INDEX_TYPES

    def _create_index(self) -> faiss.Index:
        if self.index_type == "FlatIP":
            return faiss.IndexFlatIP(self.dim)
        if self.index_type == "FlatL2":
            return faiss.IndexFlatL2(self.dim)
        if self.index_type == "HNSW_IP":
            m = int(self.index_params.get("M", 32))
            ef_construction = int(self.index_params.get("ef_construction", 200))
            ef_search = int(self.index_params.get("ef_search", 128))
            idx = faiss.IndexHNSWFlat(self.dim, m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = ef_construction
            idx.hnsw.efSearch = ef_search
            self.index_params.update({"M": m, "ef_construction": ef_construction, "ef_search": ef_search})
            return idx
        if self.index_type == "IVFFlat_IP":
            nlist = max(1, int(self.index_params.get("nlist", 1024)))
            nprobe = max(1, min(int(self.index_params.get("nprobe", 32)), nlist))
            quantizer = faiss.IndexFlatIP(self.dim)
            idx = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
            idx.nprobe = nprobe
            self.index_params.update({"nlist": nlist, "nprobe": nprobe})
            return idx
        raise ValueError(f"Unsupported index_type: {self.index_type}")

    def add_vectors(
        self,
        vectors: np.ndarray,
        metadata_list: list[dict[str, Any]],
    ) -> None:
        """Adds vector embeddings (with auto-normalization and IVF training) and metadata."""
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be a 2D numpy array, got shape {vectors.shape}")
        if vectors.shape[0] != len(metadata_list):
            raise ValueError(
                f"Number of vectors ({vectors.shape[0]}) does not match metadata count ({len(metadata_list)})"
            )
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Vector dim ({vectors.shape[1]}) does not match store dim ({self.dim})")
        if vectors.shape[0] == 0:
            return

        # Copy to contiguous float32 so caller arrays are never mutated in-place by normalize_L2
        vecs = np.array(vectors, dtype=np.float32, copy=True, order="C")

        if self._uses_inner_product():
            faiss.normalize_L2(vecs)

        if not self.index.is_trained:
            if isinstance(self.index, faiss.IndexIVF) and vecs.shape[0] < self.index.nlist:
                # Gracefully clamp nlist when training on small datasets/tests
                effective_nlist = max(1, vecs.shape[0])
                self.index_params["nlist"] = effective_nlist
                self.index_params["nprobe"] = min(int(self.index_params.get("nprobe", 32)), effective_nlist)
                self.index = self._create_index()
            self.index.train(vecs)

        self.index.add(vecs)
        self.metadata.extend(metadata_list)

    def reconstruct_vectors(self) -> np.ndarray:
        """Reconstructs all stored vectors as a contiguous (ntotal, dim) float32 array."""
        n = self.index.ntotal
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)

        if isinstance(self.index, faiss.IndexIVF):
            self.index.make_direct_map()

        vectors = self.index.reconstruct_n(0, n)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def convert_index(
        self,
        target_index_type: str,
        index_params: Optional[dict[str, Any]] = None,
    ) -> VectorStore:
        """Builds a new VectorStore of target_index_type from this store's existing vectors."""
        canonical = normalize_index_type(target_index_type)
        vectors = self.reconstruct_vectors()
        new_store = VectorStore(
            dim=self.dim,
            index_type=canonical,
            model_name=self.model_name,
            index_params=index_params,
        )
        new_store.add_vectors(vectors, list(self.metadata))
        return new_store

    def get_effective_search_params(
        self, k: int, search_params: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Returns the effective runtime search parameters that will be applied for a query."""
        sp = search_params or {}
        if isinstance(self.index, faiss.IndexHNSW):
            base_ef = int(self.index_params.get("ef_search", self.index.hnsw.efSearch))
            req_ef = int(sp["ef_search"]) if sp.get("ef_search") is not None else base_ef
            effective_ef = max(1, req_ef, int(k))
            return {"ef_search": effective_ef}
        if isinstance(self.index, faiss.IndexIVF):
            base_nprobe = int(self.index_params.get("nprobe", self.index.nprobe))
            req_nprobe = int(sp["nprobe"]) if sp.get("nprobe") is not None else base_nprobe
            effective_nprobe = max(1, min(req_nprobe, self.index.nlist))
            return {"nprobe": effective_nprobe, "nlist": int(self.index.nlist)}
        return {}

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        search_params: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Searches nearest vectors for a single query vector (thread-safe per-call params)."""
        if self.index.ntotal == 0:
            raise RuntimeError("VectorStore is empty. Please add vectors before searching.")

        query = np.array(query_vector, dtype=np.float32, copy=True, order="C")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.shape[1] != self.dim:
            raise ValueError(f"Query vector dim ({query.shape[1]}) does not match store dim ({self.dim})")

        if self._uses_inner_product():
            faiss.normalize_L2(query)

        k = max(1, min(int(k), self.index.ntotal))
        eff = self.get_effective_search_params(k=k, search_params=search_params)

        if isinstance(self.index, faiss.IndexHNSW):
            ef_search = eff["ef_search"]
            if hasattr(faiss, "SearchParametersHNSW"):
                params = faiss.SearchParametersHNSW(efSearch=ef_search)
                distances, indices = self.index.search(query, k, params=params)
            else:
                self.index.hnsw.efSearch = ef_search
                distances, indices = self.index.search(query, k)
        elif isinstance(self.index, faiss.IndexIVF):
            nprobe = eff["nprobe"]
            if hasattr(faiss, "SearchParametersIVF"):
                params = faiss.SearchParametersIVF(nprobe=nprobe)
                distances, indices = self.index.search(query, k, params=params)
            else:
                self.index.nprobe = nprobe
                distances, indices = self.index.search(query, k)
        else:
            distances, indices = self.index.search(query, k)

        return distances[0], indices[0]

    def search_with_metadata(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        search_params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Searches Top-K nearest items and returns enriched metadata dicts with scores."""
        distances, indices = self.search(query_vector, k=k, search_params=search_params)

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances, indices):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(dist)
            item["rank"] = len(results) + 1
            results.append(item)
        return results

    def save_db(self, folder_path: Union[str, Path]) -> None:
        """Saves primary FAISS binary index (index.faiss) and metadata JSON to disk."""
        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)

        index_path = folder / "index.faiss"
        meta_path = folder / "metadata.json"

        faiss.write_index(self.index, str(index_path))
        print(f"[VectorStore] Saved FAISS {self.index_type} index ({self.index.ntotal} vectors) -> {index_path}")

        payload = {
            "dim": self.dim,
            "index_type": self.index_type,
            "index_params": self.index_params,
            "model_name": self.model_name,
            "count": len(self.metadata),
            "items": self.metadata,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[VectorStore] Saved metadata ({len(self.metadata)} items) -> {meta_path}")

    def save_index_variant(
        self,
        folder_path: Union[str, Path],
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> Path:
        """Saves an ANN index variant alongside existing metadata.json without duplicating it.

        For example, HNSW_IP saves to 'index_hnsw.faiss' + 'index_hnsw.meta.json',
        and IVFFlat_IP saves to 'index_ivfflat.faiss' + 'index_ivfflat.meta.json'.
        """
        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)

        filename = INDEX_VARIANT_FILENAMES[self.index_type]
        index_path = folder / filename
        sidecar_path = _sidecar_meta_path(index_path)

        faiss.write_index(self.index, str(index_path))

        sidecar: dict[str, Any] = {
            "dim": self.dim,
            "index_type": self.index_type,
            "index_params": self.index_params,
            "model_name": self.model_name,
            "count": int(self.index.ntotal),
            "index_filename": filename,
        }
        if extra_meta:
            sidecar.update(extra_meta)

        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(sidecar, f, ensure_ascii=False, indent=2)

        size_mb = index_path.stat().st_size / (1024 * 1024)
        print(
            f"[VectorStore] Saved {self.index_type} variant "
            f"({self.index.ntotal} vectors, {size_mb:.2f} MB) -> {index_path}"
        )
        return index_path

    @classmethod
    def load_metadata(cls, folder_path: Union[str, Path]) -> dict[str, Any]:
        """Loads metadata.json once so it can be shared across multiple index variants."""
        meta_path = Path(folder_path) / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata JSON not found at: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def discover_available_indexes(
        cls,
        folder_path: Union[str, Path],
        primary_index_type: Optional[str] = None,
    ) -> list[str]:
        """Fast filesystem check returning all FAISS index types available in folder_path."""
        folder = Path(folder_path)
        if not folder.exists() or not (folder / "metadata.json").exists():
            return []

        available: list[str] = []
        primary_path = folder / "index.faiss"
        if primary_path.exists():
            p_type = primary_index_type
            sidecar = _sidecar_meta_path(primary_path)
            if p_type is None and sidecar.exists():
                try:
                    with open(sidecar, "r", encoding="utf-8") as f:
                        p_type = json.load(f).get("index_type")
                except Exception:
                    p_type = None
            available.append(normalize_index_type(p_type) if p_type else "FlatIP")

        for variant_type in ("HNSW_IP", "IVFFlat_IP"):
            variant_path = folder / INDEX_VARIANT_FILENAMES[variant_type]
            if variant_path.exists() and variant_type not in available:
                available.append(variant_type)

        return available

    @classmethod
    def load_db(
        cls,
        folder_path: Union[str, Path],
        index_type: Optional[str] = None,
        shared_metadata: Optional[dict[str, Any]] = None,
    ) -> VectorStore:
        """Loads FAISS index (primary or named ANN variant) and metadata JSON.

        Args:
            folder_path: Directory containing metadata.json and index*.faiss files.
            index_type: Optional index type or alias ('FlatIP', 'HNSW_IP', 'IVFFlat_IP',
                'flat', 'hnsw', 'ivf'). When None, loads primary 'index.faiss'.
            shared_metadata: Optional pre-loaded dict from VectorStore.load_metadata()
                to avoid re-parsing large metadata.json files across index variants.
        """
        folder = Path(folder_path)
        meta_path = folder / "metadata.json"
        if shared_metadata is None and not meta_path.exists():
            raise FileNotFoundError(f"Metadata JSON not found at: {meta_path}")

        target_type = normalize_index_type(index_type) if index_type is not None else None
        primary_path = folder / "index.faiss"

        if target_type is None:
            index_path = primary_path
            if not index_path.exists():
                raise FileNotFoundError(f"FAISS index not found at: {index_path}")
        else:
            variant_path = folder / INDEX_VARIANT_FILENAMES[target_type]
            if variant_path.exists():
                index_path = variant_path
            elif primary_path.exists():
                # Check if primary index.faiss itself matches the requested type
                index_path = primary_path
            else:
                raise FileNotFoundError(
                    f"FAISS {target_type} index not found at '{variant_path}' "
                    f"(build it first with scripts/build_ann_index.py)."
                )

        data: dict[str, Any] = shared_metadata if shared_metadata is not None else cls.load_metadata(folder)
        dim: int = int(data.get("dim", 512))
        model_name: str = data.get("model_name", "clip")
        items: list[dict[str, Any]] = data.get("items", [])

        sidecar_data: dict[str, Any] = {}
        sidecar_path = _sidecar_meta_path(index_path)
        if sidecar_path.exists():
            try:
                with open(sidecar_path, "r", encoding="utf-8") as f:
                    sidecar_data = json.load(f)
            except Exception:
                sidecar_data = {}

        index = faiss.read_index(str(index_path))
        inferred_type = infer_index_type(index)

        if target_type is not None and index_path == primary_path and inferred_type != target_type:
            variant_path = folder / INDEX_VARIANT_FILENAMES[target_type]
            raise FileNotFoundError(
                f"Requested index_type '{target_type}' not found in {folder} "
                f"(primary index.faiss is '{inferred_type}', expected '{variant_path.name}')."
            )

        resolved_type = sidecar_data.get("index_type") or (
            data.get("index_type") if index_path == primary_path else None
        ) or inferred_type
        resolved_type = normalize_index_type(resolved_type)
        # Ensure resolved type matches the actual FAISS index structure
        if resolved_type != inferred_type:
            resolved_type = inferred_type

        params: dict[str, Any] = dict(DEFAULT_INDEX_PARAMS.get(resolved_type, {}))
        if index_path == primary_path and isinstance(data.get("index_params"), dict):
            params.update(data["index_params"])
        if isinstance(sidecar_data.get("index_params"), dict):
            params.update(sidecar_data["index_params"])

        # Synchronize live FAISS index attributes with stored params
        if isinstance(index, faiss.IndexHNSW):
            params.setdefault("ef_construction", int(index.hnsw.efConstruction))
            ef_search = int(params.get("ef_search", index.hnsw.efSearch))
            index.hnsw.efSearch = ef_search
            params["ef_search"] = ef_search
        elif isinstance(index, faiss.IndexIVF):
            params["nlist"] = int(index.nlist)
            nprobe = max(1, min(int(params.get("nprobe", index.nprobe)), int(index.nlist)))
            index.nprobe = nprobe
            params["nprobe"] = nprobe

        store = cls.__new__(cls)
        store.dim = int(index.d)
        store.index_type = resolved_type
        store.index_params = params
        store.model_name = model_name
        store.index = index
        store.metadata = items

        print(
            f"[VectorStore] Loaded {index.ntotal} vectors ({store.dim}D, {model_name}, "
            f"{resolved_type}, file={index_path.name}) from {folder}"
        )
        return store

    @property
    def count(self) -> int:
        return self.index.ntotal

    def __len__(self) -> int:
        return self.index.ntotal


class DualModelVectorStore:
    """Unified container managing parallel CLIP and SigLIP stores for a given dataset."""

    def __init__(self, clip_store: Optional[VectorStore] = None, siglip_store: Optional[VectorStore] = None):
        self.clip = clip_store
        self.siglip = siglip_store

    @classmethod
    def load(cls, base_dir: Union[str, Path], index_type: Optional[str] = None) -> DualModelVectorStore:
        """Loads both CLIP and SigLIP sub-stores from base_dir/clip and base_dir/siglip."""
        base = Path(base_dir)
        clip_dir = base / "clip"
        siglip_dir = base / "siglip"

        clip_store = VectorStore.load_db(clip_dir, index_type=index_type) if clip_dir.exists() else None
        siglip_store = VectorStore.load_db(siglip_dir, index_type=index_type) if siglip_dir.exists() else None

        return cls(clip_store=clip_store, siglip_store=siglip_store)

    def save(self, base_dir: Union[str, Path]) -> None:
        """Saves both stores under base_dir/clip and base_dir/siglip."""
        base = Path(base_dir)
        if self.clip is not None:
            self.clip.save_db(base / "clip")
        if self.siglip is not None:
            self.siglip.save_db(base / "siglip")

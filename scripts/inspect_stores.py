import os
import sys
import json
from pathlib import Path
import faiss

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.storage.vector_store import INDEX_VARIANT_FILENAMES, VectorStore

targets = [
    ("COCO CLIP", "storage/coco/clip"),
    ("COCO SigLIP", "storage/coco/siglip"),
    ("NewsSeek CLIP", "storage/newsseek/clip"),
    ("NewsSeek SigLIP", "storage/newsseek/siglip"),
]

for name, p in targets:
    folder = Path(p)
    meta_p = folder / "metadata.json"
    idx_p = folder / "index.faiss"
    if idx_p.exists() and meta_p.exists():
        avail = VectorStore.discover_available_indexes(folder)
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        count = len(meta.get("items", []))
        variant_summaries = []
        for idx_type in avail:
            fpath = folder / INDEX_VARIANT_FILENAMES[idx_type]
            if fpath.exists():
                idx = faiss.read_index(str(fpath))
                size_mb = fpath.stat().st_size / (1024 * 1024)
                variant_summaries.append(
                    f"{idx_type}({idx.ntotal}x{idx.d}D, {size_mb:.1f} MB)"
                )
        print(f"{name}: READY - metadata={count} | indexes: {', '.join(variant_summaries)}")
    else:
        print(f"{name}: NOT FOUND or INCOMPLETE in {p}")

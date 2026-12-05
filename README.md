# Semantic Image & Video Retrieval: A Comparative Study of CLIP and SigLIP

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Framework-EE4C2C.svg)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61DAFB.svg)

## Overview

This repository contains the theoretical framework, literature review, reproducible benchmarking code, empirical reports, and full-stack comparative retrieval demo for an in-depth study comparing **OpenAI CLIP** (*Contrastive Language-Image Pre-Training*) and **Google SigLIP** (*Sigmoid Loss for Language Image Pre-Training*) on **Cross-Modal Semantic Retrieval**.

The project evaluates both models across two complementary benchmarks and three international video retrieval query paradigms:
1. **MS COCO Karpathy Test Split (In-Domain Static Images):** 5,000 test images / 25,010 reference captions.
2. **NewsSeek Multilingual News Video Dataset (Out-of-Domain Video Keyframes):** 698 multilingual news broadcasts / 164,476 scene-based keyframes (~103 hours of video).
3. **Query Taxonomy Evaluation (VBS / TRECVID paradigms):** Textual Known-Item Search (**KIS**), **Temporal Alignment** via Monotonic Dynamic Programming, and Ad-hoc Video Search (**AVS**).

## Evaluated Models

| Model | Checkpoint | Patch Grid (224×224) | Embedding Dim | Loss Function | Tokenizer |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **CLIP** (OpenAI, 2021) | `openai/clip-vit-base-patch32` | 32×32 (49 tokens) | 512D | InfoNCE (Symmetric Softmax) | BPE (49,408 vocab, max 77) |
| **SigLIP** (Google DeepMind, 2023) | `google/siglip-base-patch16-224` | 16×16 (196 tokens) | 768D | Pairwise Sigmoid Loss | SentencePiece (250k vocab, max 64) |

## Summary of Empirical Results

### 1. MS COCO Karpathy Test 5K (Text-to-Image Retrieval)

| Metric | CLIP (ViT-B/32) | SigLIP (ViT-B/16-224) | Delta |
| :--- | :---: | :---: | :---: |
| **T2I Recall@1** | 30.51% | **47.81%** | +17.30% |
| **T2I Recall@5** | 55.96% | **72.45%** | +16.49% |
| **T2I Recall@10** | 66.82% | **80.98%** | +14.16% |
| **Mean Recall (T2I mR)** | 51.10% | **67.08%** | +15.98% |
| **MRR** | 0.4262 | **0.5908** | +0.1646 |
| **Modality Gap ($\|\mu_I - \mu_T\|_2$)** | **0.8269** | 1.0524 | +0.2255 |

### 2. NewsSeek Multilingual Benchmark (698 Videos / 164,476 Keyframes, Video Max-Pooling)

| Metric | CLIP (ViT-B/32) | SigLIP (ViT-B/16-224) | Delta |
| :--- | :---: | :---: | :---: |
| **Video Recall@1** | 38.40% | **40.54%** | +2.14% |
| **Video Recall@5** | 63.47% | **64.61%** | +1.14% |
| **Video Recall@10** | **75.64%** | 73.78% | -1.86% |
| **Mean Recall (mR)** | 59.17% | **59.64%** | +0.47% |
| **MRR** | 0.5009 | **0.5159** | +0.0150 |
| **R@1 English (615 videos)** | 39.19% | **42.28%** | +3.09% |
| **R@1 Non-EN metadata (83 videos)\*** | **32.53%** | 27.71% | -4.82% |
| **Modality Gap** | **0.8230** | 1.0622 | +0.2392 |

*\*Note: Title-script inspection of `newsseek_manifest.json` shows that 57/83 (68.7%) videos tagged as Non-EN (`vi`, `ko`, `ja`, `ar`, `hi`) actually use English titles; only 26/83 carry native non-English script titles (`zh`: 9, `ja`: 15, `vi`: 2). See [report/benchmark_semantic_search_report.md](report/benchmark_semantic_search_report.md) for full analysis and methodological limitations (including ViT-B/32 vs ViT-B/16 patch-size confounding).*

## Repository Structure

```text
clip-siglip-semantic-retrieval/
├── problem/                    # Formal problem statement, generic framework & unknowns
├── related-work/               # SOTA literature comparison (CLIP, ALIGN, OpenCLIP, BLIP, BLIP-2, SigLIP) + PDFs
├── pipeline/                   # Training & inference pipelines (InfoNCE vs Sigmoid Loss)
├── evaluation/                 # Mathematical definitions of retrieval & geometry metrics
├── clip/ & siglip/             # Original papers (PDF), official reference repos & topic guides
├── semantic-retrieval/         # Dense semantic retrieval background guide
├── vision-language/            # Vision-Language evolution background guide
├── report/                     # Comprehensive Markdown reports:
│   ├── clip_vs_siglip_deep_dive_report.md       # Deep theoretical & architectural study
│   ├── eda_report.md                            # MS COCO & NewsSeek EDA findings
│   ├── benchmark_semantic_search_report.md      # Quantitative benchmark analysis
│   ├── query_taxonomy_benchmark_report.md       # KIS / Temporal / AVS evaluation
│   └── vlm_newsseek_taxonomy_queries.md         # Grounded bilingual (EN/VI) VLM queries
├── datasets/                   # Dataset docs, sample annotations & NewsSeek metadata (media gitignored)
├── notebooks/                  # Executed EDA notebooks & Colab GPU encoding notebook
├── kaggle/                     # Kaggle GPU kernel notebooks for COCO & NewsSeek encoding
├── scripts/                    # Official data processing, GPU encoding & taxonomy evaluation scripts
├── src/                        # Core Python package:
│   ├── models/                 # CLIPWrapper & SigLIPWrapper (HuggingFace Transformers)
│   ├── datasets/               # MS COCO Karpathy & NewsSeek PyTorch Datasets
│   ├── evaluation/             # Recall@K, mR, MRR, Modality Gap & CLI benchmark runner
│   ├── storage/                # FAISS IndexFlatIP VectorStore & DualModelVectorStore
│   ├── search_strategies/      # Fusion (RRF), Temporal DP alignment, multi-detail & similarity filter
│   ├── video_pipeline/         # Scene detection, tiered keyframes, VI->EN translator & comparative engine
│   └── demo.py                 # Minimal single-image CLIP vs SigLIP smoke test
├── server.py                   # FastAPI backend API for dual-model search & live telemetry
├── frontend/                   # React + Vite + Tailwind CSS dual-model search & benchmark UI
├── app.py                      # Alternative Streamlit dual-model search & benchmark dashboard
├── tests/                      # Unit & API verification suite (VI->EN translation & deduplication)
├── coco_benchmark_results.json # Saved MS COCO Test 5K benchmark results
├── newsseek_benchmark_results.json # Saved NewsSeek 698-video benchmark results
├── requirements.txt            # Full Python dependencies
└── workflow.md                 # Course project workflow & academic rubric
```

## Installation & Quick Start

### 1. Clone and install Python dependencies

```bash
git clone https://github.com/labfitius/clip-siglip-semantic-retrieval.git
cd clip-siglip-semantic-retrieval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the quick inference smoke test (no dataset required)

```bash
python src/demo.py
```

### 3. Prepare datasets & vector indexes

Large media files and FAISS vector indexes (`storage/`) are excluded from Git via `.gitignore`.
- **MS COCO:** Follow [datasets/README.md](datasets/README.md) (or run `python make_samples.py` for a 5-image local sample).
- **NewsSeek:** Follow [datasets/newsseek/README.md](datasets/newsseek/README.md) or run [notebooks/Colab_Encode_NewsSeek_Clean.ipynb](notebooks/Colab_Encode_NewsSeek_Clean.ipynb) on Google Colab GPU, then unzip `newsseek_vector_stores.zip` into the project root so `storage/newsseek/{clip,siglip}/{index.faiss,metadata.json}` exists.

### 4. Run benchmarks

```bash
# Evaluate on MS COCO, NewsSeek, or both
python src/evaluation/benchmark.py --dataset both --batch_size 64
```

### 5. Launch the Interactive Demo UI

**Option A — FastAPI + React Web App (Recommended):**

```bash
# Terminal 1: Start FastAPI backend on http://127.0.0.1:8000
uvicorn server:app --host 127.0.0.1 --port 8000

# Terminal 2: Start React frontend (dev mode) or build static bundle
cd frontend
npm install
npm run dev      # Dev server (proxies /api to :8000)
# or: npm run build  (then open http://127.0.0.1:8000 directly)
```

**Option B — Streamlit Dashboard:**

```bash
streamlit run app.py
```

### 6. Run automated tests

```bash
python -m unittest tests/test_vietnamese_retrieval.py -v
```

*(Note: End-to-end API tests require the NewsSeek and/or COCO FAISS stores under `storage/`.)*

## References

- Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML.
- Zhai, X., et al. (2023). *Sigmoid Loss for Language Image Pre-Training.* ICCV.
- Karpathy, A., & Fei-Fei, L. (2015). *Deep Visual-Semantic Alignments for Generating Image Descriptions.* CVPR.
- Jia, C., et al. (2021). *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision (ALIGN).* ICML.
- Li, J., et al. (2022/2023). *BLIP / BLIP-2: Bootstrapping Language-Image Pre-training.* ICML.

---
*Developed for academic research, empirical reproduction, and comparative evaluation of Vision-Language semantic retrieval.*

# Dual-Model Semantic Retrieval Frontend (CLIP vs SigLIP)

React + Vite + Tailwind CSS v4 web interface for interactive cross-modal semantic search and live comparative benchmarking between **OpenAI CLIP (ViT-B/32, 512D)** and **Google SigLIP (ViT-B/16-224, 768D)**.

## Key Features
- **Side-by-Side Dual Retrieval:** Compare CLIP and SigLIP top-K results, cosine scores, separation margins, and rank-1 agreement in real time.
- **Vietnamese-to-English Auto-Translation:** Optional VI→EN query translation pipeline for multilingual NewsSeek queries.
- **3 Deduplication Modes:** Video Max-Pool (distinct videos), Temporal NMS, and Raw Keyframes.
- **Query Taxonomy Selector:** Built-in bilingual presets covering Textual KIS, Temporal Alignment, and AVS.
- **Benchmark Dashboard:** Visual comparison of MS COCO Karpathy Test 5K and NewsSeek 698-video evaluation results.

## Development & Build

Ensure the FastAPI backend ([`server.py`](../server.py)) is running on `http://127.0.0.1:8000`:

```bash
npm install
npm run dev      # Start Vite dev server
npm run build    # Build production bundle into frontend/dist/ (served directly by server.py)
npm run lint     # Run Oxlint checks
```

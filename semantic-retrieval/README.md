# Truy xuất Ngữ nghĩa Đa phương thức (Semantic Retrieval)

Thư mục này tóm lược nền tảng cơ chế **Dense Semantic Retrieval** làm cầu nối giữa phát biểu bài toán ([`../problem/README.md`](../problem/README.md)) và phần triển khai thực nghiệm với CLIP/SigLIP.

## Luồng xử lý Truy xuất Vector (Dense Retrieval Pipeline)
```text
Text / Image Query ──► Encoder (CLIP / SigLIP) ──► L2-Normalized Vector ──► FAISS IndexFlatIP ──► Top-K Ranking & Post-Processing
```

1. **Biểu diễn dày đặc (Dense Embedding):** Ánh xạ hình ảnh (hoặc video keyframes) và văn bản vào cùng không gian vector chuẩn hóa $L_2$ ($\|v\|_2 = 1$).
2. **Đo lường tương đồng (Vector Similarity):** Tích vô hướng (Inner Product) trên vector đã chuẩn hóa $L_2$ tương đương **Cosine Similarity**, cho phép tìm kiếm chính xác trên hàng trăm nghìn vector trong vài mili-giây bằng **FAISS `IndexFlatIP`** ([`../src/storage/vector_store.py`](../src/storage/vector_store.py)).
3. **Chiến lược truy xuất nâng cao đã cài đặt trong dự án:**
   - **Video-Level Aggregation & Deduplication:** Video Max-Pooling, Temporal NMS và Raw Keyframes ([`../src/video_pipeline/comparative_search.py`](../src/video_pipeline/comparative_search.py)).
   - **Hợp nhất đa mô hình (RRF):** Reciprocal Rank Fusion kết hợp CLIP + SigLIP ([`../src/search_strategies/fusion.py`](../src/search_strategies/fusion.py)).
   - **Truy xuất chuỗi thời gian (Temporal Alignment):** Quy hoạch động đơn điệu thời gian ([`../src/search_strategies/temporal_dp.py`](../src/search_strategies/temporal_dp.py)).
   - **Hỗ trợ truy vấn tiếng Việt:** Bộ dịch đa tầng VI→EN ([`../src/video_pipeline/query_translator.py`](../src/video_pipeline/query_translator.py)).

## Tài liệu liên quan
- Khung bài toán & các ẩn số: [`../problem/README.md`](../problem/README.md).
- Tiến trình huấn luyện & kiểm thử: [`../pipeline/README.md`](../pipeline/README.md).
- Đánh giá phân loại truy vấn KIS / Temporal / AVS: [`../report/query_taxonomy_benchmark_report.md`](../report/query_taxonomy_benchmark_report.md).
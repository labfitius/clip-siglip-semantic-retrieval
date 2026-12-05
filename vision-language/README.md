# Tiến hóa Nghiên cứu Thị giác - Ngôn ngữ (Vision-Language Background)

Tài liệu này tóm lược bối cảnh lịch sử phát triển của lĩnh vực **Vision-Language Pre-training (VLP)** dẫn đến sự ra đời của kiến trúc Dual-Encoder trong CLIP và SigLIP.

## Các giai đoạn phát triển chính

1. **Giai đoạn Two-Stage Cross-Attention (2019–2020 — ViLBERT, LXMERT, UNITER, OSCAR):**
   - Dùng Object Detector tiền huấn luyện (Faster R-CNN) trích xuất các vùng bounding box rồi trộn sớm với token văn bản qua Cross-Attention Transformer.
   - *Hạn chế:* Rất chậm, từ vựng đóng theo danh mục detector, độ phức tạp truy xuất $O(N \times M)$ không khả thi cho kho dữ liệu lớn.
2. **Bước ngoặt Dual-Encoder & Contrastive Learning (2021–2022 — CLIP, ALIGN, OpenCLIP):**
   - Tách rời hoàn toàn Image Tower và Text Tower, học trực tiếp từ hàng trăm triệu đến hàng tỷ cặp ảnh–văn bản web bằng **InfoNCE Loss**.
   - *Đột phá:* Cho phép mã hóa ảnh ngoại tuyến (offline indexing) và truy xuất tức thời bằng tích vô hướng Cosine Similarity; hỗ trợ Zero-Shot thế giới mở.
3. **Kết hợp Multi-Objective & Đóng băng LLM (2022–2023 — BLIP, BLIP-2):**
   - Bổ sung cơ chế làm sạch dữ liệu (CapFilt), ITM Cross-Attention cho re-ranking và Q-Former giảm chi phí huấn luyện.
4. **Tối ưu hóa Hàm mất mát với Pairwise Sigmoid (2023 — SigLIP):**
   - Thay Softmax toàn cục bằng **Pairwise Sigmoid Loss** kèm learnable bias $b$, loại bỏ nút thắt `All-Gather` và giảm xung đột ngữ nghĩa (*Semantic Collision*) ở batch size lớn.

## Tài liệu đầy đủ
- So sánh có hệ thống 6 mô hình SOTA theo 4 công đoạn: [`../related-work/README.md`](../related-work/README.md).
- Phân tích lịch sử & sơ đồ kiến trúc chi tiết: [`../report/clip_vs_siglip_deep_dive_report.md`](../report/clip_vs_siglip_deep_dive_report.md) (Mục 1).

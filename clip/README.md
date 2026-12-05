# Nghiên cứu OpenAI CLIP (Contrastive Language-Image Pre-Training)

Thư mục này lưu trữ bài báo gốc và mã nguồn tham chiếu chính thức của **OpenAI CLIP**:
- **Bài báo gốc:** [`Learning_Transferable_Visual_Models_From_Natural_Language_Supervision.pdf`](./Learning_Transferable_Visual_Models_From_Natural_Language_Supervision.pdf) (Radford et al., ICML 2021).
- **Mã nguồn tham chiếu:** [`CLIP_Official/`](./CLIP_Official/).

## Tóm tắt kỹ thuật cốt lõi
- **Kiến trúc Dual-Encoder (Two-Tower):** Tách độc lập Image Encoder (ResNet / ViT) và Text Encoder (Causal Masked Transformer), chỉ tương tác tại lớp cuối qua tích vô hướng Cosine Similarity giúp truy xuất quy mô lớn đạt tốc độ cao với vector database (FAISS).
- **Cấu hình thực nghiệm trong đồ án (`openai/clip-vit-base-patch32`):** Ảnh đầu vào $224 \times 224$ chia thành $7 \times 7 = 49$ patch tokens ($32 \times 32$), không gian nhúng **512D Float32**, tokenizer BPE 49,408 tokens (tối đa 77 tokens).
- **Hàm mất mát:** Symmetric InfoNCE Softmax Contrastive Loss với nhiệt độ học được $t = \exp(t') \le 100$. Điểm nghẽn chính là yêu cầu `All-Gather` toàn batch ($O(B^2)$ bộ nhớ) và hiện tượng *Semantic Collision* khi batch lớn.

## Tài liệu chi tiết & Cài đặt trong dự án
- Phân tích chuyên sâu kiến trúc & toán học: [`../report/clip_vs_siglip_deep_dive_report.md`](../report/clip_vs_siglip_deep_dive_report.md) (Mục 2).
- Wrapper cài đặt thực nghiệm: [`../src/models/clip_wrapper.py`](../src/models/clip_wrapper.py).

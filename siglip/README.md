# Nghiên cứu Google SigLIP (Sigmoid Loss for Language Image Pre-Training)

Thư mục này lưu trữ bài báo gốc và mã nguồn tham chiếu chính thức của **Google SigLIP** (thuộc hệ sinh thái BigVision):
- **Bài báo gốc:** [`Sigmoid_Loss_for_Language_Image_Pre-Training.pdf`](./Sigmoid_Loss_for_Language_Image_Pre-Training.pdf) (Zhai et al., ICCV 2023).
- **Mã nguồn tham chiếu:** [`BigVision_Official/`](./BigVision_Official/).

## Tóm tắt kỹ thuật cốt lõi
- **Cải tiến trực tiếp từ CLIP:** Giữ nguyên kiến trúc Dual-Encoder nhưng thay thế hoàn toàn Softmax InfoNCE bằng **Pairwise Sigmoid Loss**, chuyển bài toán so sánh toàn batch thành phân loại nhị phân độc lập từng cặp ảnh–văn bản:
  $$L_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^B \sum_{j=1}^B \log \sigma\big(z_{ij}(t \cdot x_i \cdot y_j + b)\big)$$
- **Vai trò của Learnable Bias $b$ (khởi tạo $-10$):** Cân bằng gradient trước tỷ lệ mất cân bằng âm/dương $(B-1):1$, đồng thời cho phép tối ưu phần cứng bằng **Ring Collective Permute** ($O(b^2)$ VRAM thay vì `All-Gather`).
- **Cấu hình thực nghiệm trong đồ án (`google/siglip-base-patch16-224`):** Ảnh $224 \times 224$ chia thành $14 \times 14 = 196$ patch tokens ($16 \times 16$), không gian nhúng **768D Float32**, tokenizer WebLI SentencePiece 250,000 tokens (tối đa 64 tokens).

## Tài liệu chi tiết & Cài đặt trong dự án
- Phân tích chuyên sâu kiến trúc & hàm mất mát: [`../report/clip_vs_siglip_deep_dive_report.md`](../report/clip_vs_siglip_deep_dive_report.md) (Mục 3 & 4).
- Wrapper cài đặt thực nghiệm: [`../src/models/siglip_wrapper.py`](../src/models/siglip_wrapper.py).

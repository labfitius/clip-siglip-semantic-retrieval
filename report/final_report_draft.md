# BÁO CÁO ĐỒ ÁN NGHIÊN CỨU ỨNG DỤNG (BẢN NHÁP ĐÁNH GIÁ)

# TRUY XUẤT NGỮ NGHĨA ĐA PHƯƠNG THỨC: NGHIÊN CỨU SO SÁNH THỰC NGHIỆM GIỮA OPENAI CLIP VÀ GOOGLE SIGLIP

> **Thông tin hành chính *(điền trước khi xuất bản Final)***
> - **Môn học / Học phần:** `[Nhập tên môn học]`
> - **Giảng viên hướng dẫn:** `[Nhập tên GVHD]`
> - **Sinh viên / Nhóm thực hiện:** `[Họ tên – MSSV]`
> - **Mã nguồn dự án:** https://github.com/labfitius/clip-siglip-semantic-retrieval
> - **Ngày cập nhật bản nháp:** 05/12/2026

---

## Tóm tắt (Abstract)

Truy xuất ngữ nghĩa hình ảnh và video bằng ngôn ngữ tự nhiên (**Cross-Modal Semantic Retrieval**) là bài toán nền tảng trong thị giác máy tính hiện đại, cho phép tìm kiếm nội dung đa phương tiện theo ý nghĩa thay vì từ khóa hay siêu dữ liệu thủ công. Nghiên cứu này tái hiện (reproduce), đối chuẩn định lượng (benchmark) và phân tích chuyên sâu hai mô hình Thị giác – Ngôn ngữ (Vision-Language Models) tiêu biểu theo kiến trúc tháp đôi (Dual-Encoder): **OpenAI CLIP (ViT-B/32, 512D)** sử dụng hàm mất mát đối chiếu **InfoNCE Softmax** và **Google SigLIP (ViT-B/16-224, 768D)** sử dụng hàm mất mát nhị phân độc lập **Pairwise Sigmoid Loss**.

Hệ thống được đánh giá thực nghiệm trên hai bộ dữ liệu mang tính bổ trợ cao: (1) **MS COCO Karpathy Test 5K** (5,000 ảnh tĩnh, 25,010 câu chú thích) đại diện cho miền ảnh đời thường chuẩn hóa, và (2) **NewsSeek Multilingual Video** (698 video thời sự đa ngôn ngữ, 164,476 khung hình đại diện trích xuất theo phân cảnh, tổng ~103 giờ video) đại diện cho bài toán dịch chuyển miền (Domain Shift) ngoài thực tế; đồng thời mở rộng đánh giá theo 3 trục phân loại truy vấn chuẩn quốc tế (**Textual KIS**, **Temporal Alignment** với quy hoạch động đơn điệu, và **Ad-hoc Video Search – AVS**). Kết quả thực nghiệm cho thấy **SigLIP** vượt trội rõ rệt về độ chính xác xếp hạng đỉnh trên MS COCO (**47.81% vs 30.51% T2I R@1**, **0.5908 vs 0.4262 MRR**) và dẫn đầu trên NewsSeek ở **R@1 (40.54% vs 38.40%)**, **R@5 (64.61% vs 63.47%)** và **MRR (0.5159 vs 0.5009)**, trong khi **CLIP** duy trì khoảng cách không gian phương thức (Modality Gap) hẹp hơn (**0.82 vs 1.05–1.06**) và độ phủ **R@10** cạnh tranh trên video tin tức (**75.64% vs 73.78%**). Đồ án cũng xây dựng hoàn chỉnh chương trình minh họa Full-Stack (FastAPI + FAISS `IndexFlatIP` + React/Streamlit) tích hợp bộ dịch truy vấn đa tầng Việt→Anh và 3 cơ chế khử trùng lặp khung hình.

---

## Mục lục

1. [Chương 1. Phát biểu Bài toán (Problem Statement)](#chương-1-phát-biểu-bài-toán-problem-statement)
2. [Chương 2. Khảo sát Tổng quan (Related Works & Research Gaps)](#chương-2-khảo-sát-tổng-quan-related-works--research-gaps)
3. [Chương 3. Cơ sở Lý thuyết & Giải pháp: CLIP vs SigLIP](#chương-3-cơ-sở-lý-thuyết--giải-pháp-clip-vs-siglip)
4. [Chương 4. Dữ liệu Thực nghiệm & Phân tích Khám phá (Datasets & EDA)](#chương-4-dữ-liệu-thực-nghiệm--phân-tích-khám-phá-datasets--eda)
5. [Chương 5. Hệ thống Thước đo, Thực nghiệm Đối chuẩn & Thảo luận](#chương-5-hệ-thống-thước-đo-thực-nghiệm-đối-chuẩn--thảo-luận)
6. [Chương 6. Chương trình Minh họa (Full-Stack Demo System)](#chương-6-chương-trình-minh-họa-full-stack-demo-system)
7. [Chương 7. Kết luận & Hướng Phát triển](#chương-7-kết-luận--hướng-phát-triển)
8. [Phụ lục A. Bảng Phân công Công việc & Tiến độ](#phụ-lục-a-bảng-phân-công-công-việc--tiến-độ)
9. [Tài liệu Tham khảo (References)](#tài-liệu-tham-khảo-references)

---

## Chương 1. Phát biểu Bài toán (Problem Statement)

### 1.1. Định nghĩa Bài toán (Input & Output)

Bài toán trọng tâm của đồ án là **Truy xuất Ngữ nghĩa Chéo phương thức (Cross-Modal Semantic Retrieval)**, cụ thể tập trung vào tác vụ **Text-to-Image / Text-to-Video Retrieval**:

- **Đầu vào (Input):**
  - Một câu truy vấn ngôn ngữ tự nhiên $q$ (Text Query) mô tả đối tượng, hành động, bối cảnh hoặc chuỗi sự kiện mong muốn tìm kiếm.
  - Một cơ sở dữ liệu $\mathcal{D} = \{x_1, x_2, \dots, x_N\}$ gồm $N$ hình ảnh tĩnh hoặc tập khung hình đại diện (keyframes) trích xuất từ kho video.
- **Đầu ra (Output):**
  - Danh sách xếp hạng Top-$K$ hình ảnh / phân đoạn video từ $\mathcal{D}$ theo thứ tự độ tương đồng ngữ nghĩa giảm dần so với câu truy vấn $q$.
- **Thách thức cốt lõi (Semantic Gap):** Hình ảnh là mảng pixel không gian 3 kênh $(H \times W \times 3)$ còn văn bản là chuỗi ký hiệu rời rạc. Hệ thống cần thu hẹp khoảng cách ngữ nghĩa bằng cách ánh xạ cả hai phương thức vào một **không gian nhúng chung dày đặc (Shared Dense Embedding Space)** sao cho các cặp ảnh–văn bản cùng ngữ nghĩa nằm gần nhau và các cặp không liên quan bị đẩy xa nhau.

*(Chiều ngược lại — **Image-to-Text Retrieval** — nhận đầu vào là hình ảnh và trả về danh sách chú thích phù hợp; trong đồ án này, hệ thống hỗ trợ tìm kiếm ảnh ngược về mặt kỹ thuật, còn thực nghiệm đối chuẩn toàn tập tập trung vào chiều Text-to-Image và Text-to-Video.)*

### 1.2. Framework Chung cho Hệ thống (Độc lập Phương pháp)

Tuân thủ nguyên tắc thiết kế tổng quát (chưa gắn cứng mô hình cụ thể để thấy rõ không gian thiết kế cho nhiều giải pháp), một hệ thống truy xuất ngữ nghĩa dựa trên học biểu diễn gồm **4 công đoạn chính**:

```mermaid
flowchart LR
    DB["Cơ sở dữ liệu Ảnh / Video"] --> S1["Công đoạn 1: Trích xuất đặc trưng Thị giác f_I(I; θ_I)"]
    Q["Câu truy vấn Văn bản"] --> S2["Công đoạn 2: Trích xuất đặc trưng Văn bản f_T(T; θ_T)"]
    S1 --> V_I["Tập Vector Ảnh {v_I}"]
    S2 --> V_T["Vector Truy vấn v_T"]
    V_I --> S3["Công đoạn 3: Đo lường Độ tương đồng S(v_I, v_T)"]
    V_T --> S3
    S3 --> S4["Công đoạn 4: Xếp hạng, Tổng hợp & Truy xuất Top-K"]
    S4 --> OUT["Danh sách Kết quả Xếp hạng"]
```

1. **Công đoạn 1 – Trích xuất đặc trưng hình ảnh (Image Feature Extraction):** Tiếp nhận ảnh thô (hoặc keyframe video) và mã hóa thành vector đặc trưng trong không gian đa chiều.
2. **Công đoạn 2 – Trích xuất đặc trưng văn bản (Text Feature Extraction):** Tiếp nhận văn bản thô và mã hóa thành vector đặc trưng cùng số chiều với không gian hình ảnh.
3. **Công đoạn 3 – Đo lường độ tương đồng (Similarity Measurement):** Tính điểm tương đồng hoặc khoảng cách giữa vector truy vấn và toàn bộ tập vector cơ sở dữ liệu.
4. **Công đoạn 4 – Xếp hạng & Truy xuất (Ranking & Retrieval):** Sắp xếp điểm số giảm dần, áp dụng cơ chế tổng hợp (như Video Max-Pooling, khử trùng lặp hoặc căn chỉnh chuỗi thời gian) và trả về Top-$K$ kết quả.

### 1.3. Xác định các Ẩn số (Unknowns) Cần Giải quyết

Từ framework 4 công đoạn trên, đồ án xác định **5 ẩn số cốt lõi** mà mọi phương pháp SOTA đều phải trả lời:

| Công đoạn / Giai đoạn | Ẩn số cần xác định | Câu hỏi nghiên cứu tương ứng |
| :--- | :--- | :--- |
| **Công đoạn 1** (Image Extraction) | **Ẩn số 1:** Hàm ánh xạ $f_I(I; \theta_I)$ | Kiến trúc mạng nào (CNN/ResNet hay Vision Transformer; độ phân giải patch bao nhiêu) bảo toàn tốt nhất ngữ nghĩa vật thể, thuộc tính và quan hệ không gian? |
| **Công đoạn 2** (Text Extraction) | **Ẩn số 2:** Hàm ánh xạ $f_T(T; \theta_T)$ | Kiến trúc xử lý ngôn ngữ và bộ tách từ (BPE vs SentencePiece, độ dài context) nào hiểu tốt cú pháp, ngữ cảnh và đa ngôn ngữ? |
| **Giai đoạn Huấn luyện** (Alignment) | **Ẩn số 3:** Cơ chế căn chỉnh đa phương thức | Làm sao kéo hai phân phối đặc trưng vốn khác biệt bản chất về chung một không gian thống nhất mà không sụp đổ biểu diễn? |
| **Giai đoạn Huấn luyện** (Optimization) | **Ẩn số 4:** Hàm mục tiêu / Hàm mất mát $\mathcal{L}$ | Hàm mất mát nào (InfoNCE Softmax, ITM, hay Pairwise Sigmoid) tối ưu đồng thời độ chính xác biểu diễn và khả năng mở rộng phần cứng (batch size, băng thông)? |
| **Công đoạn 3 & 4** (Retrieval) | **Ẩn số 5:** Thước đo $S(v_I, v_T)$ & chiến lược truy xuất | Thước đo nào (Cosine/Dot Product vs Cross-Attention) và chiến lược hậu xử lý nào đạt cân bằng giữa độ chính xác và độ phức tạp tính toán trên dữ liệu lớn? |

### 1.4. Tập Dữ liệu Thử nghiệm

Để đánh giá công bằng cả kịch bản chuẩn hóa (**In-Domain**) lẫn kịch bản thực tế (**Out-of-Domain**), đồ án sử dụng hai bộ dữ liệu:
1. **MS COCO 2014 (Karpathy Test Split):** 5,000 ảnh đời thường kèm 25,010 câu chú thích do con người gán nhãn (1 ảnh : 5 captions) — chuẩn vàng để đánh giá truy xuất ngữ nghĩa ảnh tĩnh.
2. **NewsSeek Core v1 (Multilingual Event-Centric News Video):** 698 video thời sự (~103 giờ, 7 ngôn ngữ) được trích xuất thành 164,476 keyframes theo biên phân cảnh — đánh giá độ bền vững khi chuyển miền sang tin tức thực tế và truy xuất video dài.

---

## Chương 2. Khảo sát Tổng quan (Related Works & Research Gaps)

### 2.1. Tiến hóa Nghiên cứu Thị giác – Ngôn ngữ

Trước năm 2021, các hệ thống Vision-Language (như **ViLBERT**, **LXMERT**, **UNITER**, **OSCAR**) chủ yếu theo kiến trúc hai giai đoạn (**Two-Stage Cross-Attention**): dùng bộ phát hiện vật thể tiền huấn luyện (Faster R-CNN) cắt ra các hộp giới hạn vùng (Bounding Boxes), sau đó đưa cả đặc trưng vùng và văn bản vào một mạng Transformer tương tác chéo. Cách tiếp cận này vướng ba nhược điểm chí tử: chi phí tính toán khổng lồ, từ vựng đóng theo số lớp của detector (80–1,600 lớp), và độ phức tạp truy xuất $O(N \times M)$ không thể mở rộng cho kho dữ liệu lớn.

```mermaid
flowchart LR
    subgraph PreCLIP["Giai đoạn 1: Two-Stage (2019-2020)"]
        A1["Ảnh + Văn bản"] --> A2["Faster R-CNN + Cross-Attention (ViLBERT/UNITER)"] --> A3["Từ vựng đóng, chậm O(N*M)"]
    end
    subgraph Dual["Giai đoạn 2: Dual-Encoder Contrastive (2021-2022)"]
        B1["Ảnh + Văn bản (Web 400M-2B)"] --> B2["CLIP / ALIGN / OpenCLIP (InfoNCE Softmax)"] --> B3["Truy xuất nhanh, nhưng nghẽn All-Gather & Semantic Collision"]
    end
    subgraph Sigmoid["Giai đoạn 3: Sigmoid & Efficient VLP (2023+)"]
        C1["Tối ưu Loss & Chi phí"] --> C2["BLIP-2 (Q-Former) & SigLIP (Pairwise Sigmoid)"] --> C3["Độc lập cặp, mở rộng batch tới 1M, tối ưu Retrieval"]
    end
    PreCLIP --> Dual --> Sigmoid
```

### 2.2. Bảng So sánh các Giải pháp SOTA theo Đúng 4 Công đoạn của Framework

Để đảm bảo so sánh nhất quán, 6 mô hình SOTA tiêu biểu được đặt trên cùng hệ quy chiếu 4 công đoạn của Chương 1:

| Mô hình (Năm) | Công đoạn 1: Image Encoder | Công đoạn 2: Text Encoder | Huấn luyện: Hàm mất mát (Loss) | Công đoạn 3 & 4: Similarity & Truy xuất | Đóng góp & Đặc trưng chính |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CLIP** (OpenAI, 2021) | ResNet / ViT | Causal Transformer (BPE 49k) | **InfoNCE Loss** (Symmetric Softmax trên toàn batch) | Dot Product / Cosine Similarity | Tiên phong học biểu diễn Zero-Shot quy mô lớn (WIT-400M) bằng kiến trúc Dual-Encoder. |
| **ALIGN** (Google, 2021) | EfficientNet | BERT | InfoNCE Loss | Dot Product / Cosine Similarity | Mở rộng dữ liệu web thô không lọc lên 1.8 tỷ cặp, chứng minh sức mạnh quy mô dữ liệu. |
| **OpenCLIP** (LAION, 2022) | ViT (đa dạng cỡ) | Transformer | InfoNCE Loss | Dot Product / Cosine Similarity | Tái hiện mã nguồn mở trên tập LAION-400M/2B/5B, công bố quy luật mở rộng (scaling laws). |
| **BLIP** (Salesforce, 2022) | ViT | Bi-directional Transformer | Kết hợp 3 Loss: ITC + ITM + LM | Cosine (lọc thô) + Cross-Attention ITM (Re-ranking) | Đề xuất CapFilt lọc nhiễu chú thích web; thống nhất cả tác vụ hiểu (Retrieval) và sinh (Captioning). |
| **BLIP-2** (Salesforce, 2023) | ViT đóng băng (CLIP/EVA-CLIP) | LLM đóng băng (OPT/Flan-T5) | Q-Former (ITC + ITM + ITG) | Cosine + Re-ranking / Sinh ngôn ngữ | Đóng băng cả 2 nhánh lớn, chỉ huấn luyện cầu nối Q-Former giúp giảm mạnh chi phí huấn luyện. |
| **SigLIP** (DeepMind, 2023) | ViT (ViT-B/16, So400m) | Transformer (SentencePiece 250k) | **Pairwise Sigmoid Loss** (nhị phân độc lập + bias $b$) | Dot Product / Cosine Similarity | Loại bỏ nút thắt Softmax toàn batch & `All-Gather`, triệt tiêu Semantic Collision, mở rộng batch tới 1M. |

### 2.3. Khoảng trống Nghiên cứu (Research Gaps) & Động lực Đề tài

Đối chiếu bảng so sánh trên cho thấy các tồn đọng cốt lõi của dòng mô hình Contrastive (CLIP/ALIGN/OpenCLIP):
1. **Nghẽn băng thông và bộ nhớ khi mở rộng Batch Size:** Softmax trong InfoNCE bắt buộc gom toàn bộ embedding qua `All-Gather` và vật lý hóa ma trận $B \times B$ ($O(B^2)$ VRAM).
2. **Xung đột ngữ nghĩa (Semantic Collision):** Khi batch lớn, nhiều ảnh khác nhau cùng mô tả một chủ đề (vd: người chơi bóng, cảnh họp báo) vẫn bị Softmax ép làm mẫu âm tính của nhau, tạo gradient sai lệch.
3. **Hiệu quả ở batch nhỏ & độ nhạy ngưỡng lọc:** InfoNCE suy giảm mạnh khi batch size nhỏ và điểm Cosine suy luận bị nén hẹp, khó đặt ngưỡng lọc cố định.

**Động lực đồ án:** Trực tiếp tái hiện, đối chuẩn định lượng và mổ xẻ bản chất giữa **CLIP** (InfoNCE) và **SigLIP** (Pairwise Sigmoid) trên cả ảnh tĩnh (MS COCO) lẫn video thời sự thực tế (NewsSeek), trả lời câu hỏi: *liệu cải tiến hàm mất mát cùng kiến trúc của SigLIP có thực sự mang lại ưu thế vượt trội trong bài toán truy xuất ngữ nghĩa thực tế hay không, và trong kịch bản nào CLIP vẫn giữ lợi thế?*

---

## Chương 3. Cơ sở Lý thuyết & Giải pháp: CLIP vs SigLIP

Phần này trình bày giải pháp theo đúng mạch logic **Nguyên lý → Phương pháp → Giải thuật (Training & Inference Pipeline)**.

### 3.1. OpenAI CLIP (Contrastive Language-Image Pre-Training)

**Nguyên lý & Kiến trúc:** CLIP sử dụng kiến trúc tháp đôi hoàn toàn tách biệt (phiên bản thực nghiệm trong đồ án là `openai/clip-vit-base-patch32`):
- **Image Encoder (ViT-B/32):** Ảnh $224 \times 224 \times 3$ được cắt thành $7 \times 7 = 49$ patch kích thước $32 \times 32$, chiếu tuyến tính sang chiều ẩn 768, ghép token `[class]` và positional embedding, đi qua 12 tầng Transformer (Pre-LN, QuickGELU), rồi chiếu tuyến tính `visual_projection` $\in \mathbb{R}^{768 \times 512}$ về **512D** và chuẩn hóa $L_2$.
- **Text Encoder:** 12 tầng Transformer (chiều ẩn 512, 8 heads) dùng Causal Attention Mask và tokenizer **BPE (49,408 tokens, giới hạn cứng 77 tokens)**. Đặc trưng câu lấy tại vị trí token `<|endoftext|>` rồi chiếu về **512D** và chuẩn hóa $L_2$.

```mermaid
flowchart TD
    subgraph CLIP_Arch["Kiến trúc OpenAI CLIP (ViT-B/32, 512D)"]
        I["Ảnh 224x224"] --> P["Patch 32x32 (49 tokens)"] --> ViT["12-layer ViT + Linear Proj -> 512D"] --> NI["L2 Norm: x_i"]
        T["Văn bản"] --> BPE["BPE Tokenizer (49k, max 77)"] --> TF["12-layer Causal Transformer -> 512D"] --> NT["L2 Norm: y_j"]
        NI --> S["Ma trận Logits S_ij = exp(t') * (x_i · y_j)"]
        NT --> S
        S --> L["Symmetric InfoNCE Softmax Loss (Toàn Batch B x B)"]
    end
```

**Hàm mất mát InfoNCE Đối xứng:** Với một mini-batch gồm $B$ cặp ảnh–chú thích đã chuẩn hóa $L_2$ là $\{(x_i, y_i)\}_{i=1}^B$ và tham số nhiệt độ học được $t = \exp(t') \le 100$:

$$L_{i2t} = -\frac{1}{B}\sum_{i=1}^B \log \frac{\exp(t \cdot x_i \cdot y_i)}{\sum_{j=1}^B \exp(t \cdot x_i \cdot y_j)}, \qquad L_{t2i} = -\frac{1}{B}\sum_{i=1}^B \log \frac{\exp(t \cdot x_i \cdot y_i)}{\sum_{j=1}^B \exp(t \cdot x_j \cdot y_i)}$$

$$L_{\text{CLIP}} = \frac{L_{i2t} + L_{t2i}}{2}$$

### 3.2. Google SigLIP (Sigmoid Loss for Language Image Pre-Training)

**Nguyên lý & Kiến trúc:** SigLIP kế thừa triết lý Dual-Encoder của CLIP nhưng loại bỏ hoàn toàn chuẩn hóa Softmax toàn batch (phiên bản thực nghiệm là `google/siglip-base-patch16-224`):
- **Image Encoder (ViT-B/16):** Ảnh $224 \times 224 \times 3$ được chia thành $14 \times 14 = \mathbf{196}$ patch kích thước $16 \times 16$ (mật độ không gian mịn gấp 4 lần ViT-B/32), kết hợp Multi-Head Attention Pooling (MAP), xuất vector **768D** chuẩn hóa $L_2$.
- **Text Encoder:** Transformer đa ngôn ngữ dùng tokenizer **WebLI SentencePiece (250,000 tokens, tối đa 64 tokens)**, xuất vector **768D** chuẩn hóa $L_2$.

**Hàm mất mát Pairwise Sigmoid Loss:** Biến bài toán căn chỉnh thành phân loại nhị phân độc lập cho từng cặp $(x_i, y_j)$ với nhãn $z_{ij} = +1$ nếu $i = j$ và $z_{ij} = -1$ nếu $i \neq j$:

$$L_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^B \sum_{j=1}^B \log \left(\frac{1}{1 + \exp\big(-z_{ij}(t \cdot x_i \cdot y_j + b)\big)}\right)$$

**Vai trò toán học quyết định của Learnable Bias $b = -10$:** Trong một batch kích thước $B$, tỷ lệ mẫu Âm : Dương là $(B-1):1$ (với $B = 32,768$ có tới $32,767$ mẫu âm cho mỗi mẫu dương). Nếu $b = 0$, tại bước khởi tạo $x_i \cdot y_j \approx 0 \Rightarrow \sigma(0) = 0.5$, tổng loss từ hàng trăm triệu cặp âm sẽ bùng nổ và nhấn chìm gradient của các cặp dương. Khởi tạo $b = -10$ đưa xác suất ban đầu về $\sigma(-10) \approx 4.54 \times 10^{-5}$, khớp với xác suất tiên nghiệm ngẫu nhiên $1/32,768 \approx 3.05 \times 10^{-5}$, giúp quá trình hội tụ ổn định ngay từ bước đầu.

**Tối ưu phần cứng bằng Ring Collective Permute:** Nhờ không cần mẫu số Softmax toàn cục, các thiết bị GPU/TPU chỉ cần giữ cố định khối ảnh cục bộ $b$ và luân chuyển vòng tròn các khối vector văn bản, giảm bộ nhớ ma trận loss từ $O(B^2)$ xuống $O(b^2)$ và bỏ lệnh `All-Gather`:

```mermaid
sequenceDiagram
    autonumber
    participant D1 as GPU/TPU 1 (I1..b, T1..b)
    participant D2 as GPU/TPU 2 (I_b+1..2b, T_b+1..2b)
    participant D3 as GPU/TPU 3 (I_2b+1..3b, T_2b+1..3b)
    D1->>D1: Tính Sigmoid Loss cục bộ (chứa đường chéo dương)
    D2->>D2: Tính Sigmoid Loss cục bộ
    D3->>D3: Tính Sigmoid Loss cục bộ
    D1->>D2: Ring Permute gửi khối Text T1..b
    D2->>D3: Ring Permute gửi khối Text T_b+1..2b
    D3->>D1: Ring Permute gửi khối Text T_2b+1..3b
    D1->>D1: Tích lũy Loss âm (O(b^2) VRAM, không cần All-Gather)
    D2->>D2: Tích lũy Loss âm
    D3->>D3: Tích lũy Loss âm
```

### 3.3. Tiến trình Hoạt động (Training & Inference Pipeline)

1. **Giai đoạn Huấn luyện (Training Pipeline):**
   - **Input:** Mini-batch $N$ cặp ảnh–văn bản $(I_1, T_1), \dots, (I_N, T_N)$.
   - **Groundtruth (Output xác thực):** Ma trận định danh (Identity Matrix) kích thước $N \times N$ — đường chéo chính $(i = j)$ mang nhãn dương tính ($1$ ở CLIP / $+1$ ở SigLIP), ngoài đường chéo $(i \neq j)$ mang nhãn âm tính ($0$ / $-1$).
   - **Forward & Backward:** Mã hóa hai nhánh → chuẩn hóa $L_2$ → nhân ma trận tương đồng $S = V_I V_T^T$ → tính $L_{\text{CLIP}}$ hoặc $L_{\text{SigLIP}}$ so với Groundtruth → lan truyền ngược cập nhật $\theta_I, \theta_T$ bằng AdamW.
2. **Giai đoạn Kiểm thử & Truy xuất (Inference Pipeline):**
   - **Offline Indexing (1 lần):** Mã hóa toàn bộ $N$ ảnh (hoặc $164,476$ keyframes NewsSeek) qua Image Encoder, chuẩn hóa $L_2$ và nạp vào chỉ mục vector **FAISS `IndexFlatIP`** (tích vô hướng chính xác trên vector đơn vị = Cosine Similarity).
   - **Online Retrieval:** Mã hóa câu truy vấn $q$ qua Text Encoder (tùy chọn dịch tự động VI→EN) → tìm Top-$K$ trong FAISS chỉ trong vài mili-giây → áp dụng hậu xử lý (Video Max-Pooling / Temporal NMS / Monotonic DP Alignment).

### 3.4. Bảng Đối chiếu Tổng hợp Kỹ thuật: CLIP vs SigLIP

| Tiêu chí so sánh | OpenAI CLIP (`ViT-B/32`) | Google SigLIP (`ViT-B/16-224`) | Ý nghĩa thực tiễn |
| :--- | :--- | :--- | :--- |
| **Hàm mất mát** | InfoNCE Softmax (Categorical CE) | Pairwise Sigmoid (Binary CE) | SigLIP độc lập từng cặp, phù hợp multi-positive |
| **Chuẩn hóa mẫu số** | Toàn cục theo hàng & cột | Không cần chuẩn hóa toàn batch | Loại bỏ cạnh tranh giả tạo giữa các ảnh cùng chủ đề |
| **Giao tiếp phân tán & VRAM** | `All-Gather`, $O(B^2)$ | Ring Collective Permute, $O(b^2)$ | Mở rộng batch size cực lớn, tiết kiệm băng thông |
| **Tham số định cỡ logit** | Nhiệt độ $t \le 100$ | Nhiệt độ $t$ + Learnable Bias $b$ (-10) | Ổn định gradient và định cỡ xác suất độc lập |
| **Số Patch / Chiều Vector** | 32×32 (49 tokens) / **512D** | 16×16 (196 tokens) / **768D** | SigLIP mịn gấp 4 lần về không gian, giàu đặc trưng hơn |
| **Số tham số / Dung lượng FAISS** | ~151M / ~322 MB (164K vecs) | ~203M / ~482 MB (164K vecs) | CLIP nhẹ hơn ~25% tham số và 33% RAM/Disk index |
| **Tokenizer & Context** | BPE 49,408 / **max 77 tokens** | SentencePiece 250,000 / **max 64 tokens** | SigLIP giàu từ vựng đa ngữ hơn nhưng trần ngắn hơn |

---

## Chương 4. Dữ liệu Thực nghiệm & Phân tích Khám phá (Datasets & EDA)

Phân tích EDA được thực thi đầy đủ trên hai Jupyter Notebook (`notebooks/eda-coco-karpathy-test5k.ipynb` và `notebooks/eda-newsseek-keyframes.ipynb`), làm rõ quy mô, quy cách gán nhãn, tính đa dạng và các thách thức nội tại của từng tập dữ liệu.

### 4.1. Tập Dữ liệu 1: MS COCO Karpathy Test Split (In-Domain)

- **Quy mô & Gán nhãn:** 5,000 ảnh đời thường trích từ `val2014` theo phân chia chuẩn Karpathy, đi kèm **25,010 câu chú thích** (đúng tỷ lệ 1 ảnh : 5 chú thích do 5 người khác nhau mô tả độc lập bằng tiếng Anh).
- **Đặc trưng văn bản & Cắt cụt token:** Độ dài trung bình $10.43 \pm 2.36$ từ (tối đa 43 từ). Cả CLIP (max 53/77 tokens) và SigLIP (max 58/64 tokens) đều có **tỷ lệ cắt cụt 0.000%**, đảm bảo đánh giá thuần chất năng lực căn chỉnh không bị nhiễu bởi tokenizer.
- **Thách thức 1 – Độ phân kỳ từ vựng nội cụm:** Độ tương đồng Jaccard trung bình giữa 5 câu mô tả của cùng một bức ảnh chỉ đạt **$0.211 \pm 0.073$ (21.1%)**, buộc mô hình phải hiểu ngữ nghĩa sâu thay vì khớp từ khóa bề mặt.
- **Thách thức 2 – Biến dạng tỷ lệ khung hình:** Tỷ lệ $W/H$ trung bình $1.24$ (trung vị $1.33$ — khung ngang 4:3), nên phép resize về ảnh vuông $224 \times 224$ gây biến dạng 24%–33%, đòi hỏi mật độ patch cao để bảo toàn vật thể nhỏ.
- **Thách thức 3 – Va chạm ngữ nghĩa (Semantic Collision):** Mô phỏng tần suất trùng chủ đề trong mini-batch cho thấy xác suất xuất hiện ít nhất 2 ảnh cùng danh mục vật thể đạt **97.7%** tại $B=16$ và **100.0% tại mọi $B \ge 32$** — minh chứng thực nghiệm lý giải bất lợi của InfoNCE Softmax so với Pairwise Sigmoid Loss.

![Phân bố độ dài từ và độ dài token trên MS COCO 5K](./figures/eda_coco_01.png)
*Hình 4.1: Phân bố độ dài từ và độ dài token CLIP/SigLIP trên 25,010 chú thích MS COCO Karpathy Test 5K (tỷ lệ cắt cụt 0%).*

![Phân bố độ phân kỳ từ vựng Jaccard giữa 5 chú thích cùng ảnh](./figures/eda_coco_02.png)
*Hình 4.2: Phân bố Intra-Image Caption Divergence (Mean Jaccard = 0.211), cho thấy 5 câu chú thích cùng một ảnh sử dụng góc nhìn và từ vựng rất đa dạng.*

![Mô phỏng xác suất đụng độ ngữ nghĩa theo kích thước Mini-Batch](./figures/eda_coco_04.png)
*Hình 4.3: Xác suất đụng độ ngữ nghĩa (Semantic Collision) trong mini-batch trên MS COCO chạm mức 100% từ kích thước batch $B \ge 32$.*

### 4.2. Tập Dữ liệu 2: NewsSeek Multilingual News Video (Out-of-Domain)

- **Quy mô & Tính đa dạng:** **698 video thời sự truyền hình** (~103 giờ, thời lượng từ 30 giây đến 58.35 phút, trung bình 8.90 phút) thu thập từ nhiều hãng tin quốc tế (ABC, NBC, CBS, NHK, VTV, CCTV, Arirang...) thuộc 7 mã ngôn ngữ: `en` (615 – 88.1%), `ja` (37 – 5.3%), `vi` (23 – 3.3%), `ko` (12 – 1.7%), `zh` (9 – 1.3%), `hi` (1) và `ar` (1).
- **Pipeline trích xuất Keyframe phân tầng (Tiered Policy):** Phát hiện biên cảnh bằng độ lệch biểu đồ màu HSV, sau đó áp dụng chính sách phân tầng: cảnh $\le 3$s lấy 1 frame, cảnh 3–10s lấy 3 frames, cảnh $>10$s lấy 5 frames. EDA cho thấy gần **49% cảnh kéo dài trên 10 giây**, khẳng định lấy 1 frame/cảnh sẽ bỏ sót phần lớn diễn biến. Khoảng cách trung bình giữa 2 keyframe liên tiếp đạt **$2.24 \pm 0.42$ giây**.
  - *Ghi chú đồng bộ số liệu:* Manifest tiền xử lý bước EDA chứa **166,241 keyframes**, còn lượt mã hóa streaming in-memory trên Colab bằng `detect_scenes_fast()` (lấy mẫu HSV mỗi 0.25s) trích xuất chính xác **164,476 keyframes** (chênh lệch ~1.06%, phủ đủ 698/698 video, 0 video trống).
- **Phát hiện quan trọng về Cắt cụt Token & Metadata Đa ngôn ngữ:**
  1. Thử nghiệm tokenization trên câu tin tức dài cùng nội dung qua 5 ngôn ngữ cho thấy **cả hai mô hình đều bị cắt cụt trên câu tiếng Việt/Nhật dài**: Tiếng Việt tốn **92 tokens** với CLIP (vượt trần 77) và **113 tokens** với SigLIP (vượt trần 64); Tiếng Nhật tốn 80 (CLIP) và 113 (SigLIP).
  2. Kiểm định trực tiếp chữ viết tiêu đề trong `newsseek_manifest.json` chỉ ra rằng trong **83 video gắn nhãn `language != en`**, có tới **57/83 video (68.7%) thực chất sử dụng tiêu đề bằng tiếng Anh** (`vi`: 21/23, `ko`: 12/12, `ja`: 22/37, `ar`: 1/1, `hi`: 1/1); chỉ có **26 video** mang tiêu đề chữ bản ngữ (`zh`: 9/9, `ja`: 15/37, `vi`: 2/23). Đây là phát hiện thực chứng cực kỳ quan trọng khi diễn giải kết quả benchmark nhóm Non-EN.

![Phân bố thời lượng video, số keyframe và tầng phân cảnh trên NewsSeek](./figures/eda_newsseek_01.png)
*Hình 4.4: Phân bố thời lượng video, số lượng keyframe trên mỗi video và tỷ trọng 3 tầng độ dài phân cảnh trên tập NewsSeek (698 video).*

![Phân bố ngôn ngữ trong tập NewsSeek](./figures/eda_newsseek_03.png)
*Hình 4.5: Cơ cấu 7 nhóm ngôn ngữ theo metadata của 698 video tin tức trong tập NewsSeek Core v1.*

![So sánh độ phân mảnh token đa ngôn ngữ giữa CLIP và SigLIP](./figures/eda_newsseek_04.png)
*Hình 4.6: Đối chiếu số lượng token sinh ra bởi CLIP BPE (trần 77) và SigLIP SentencePiece (trần 64) trên câu tin tức đa ngôn ngữ — cả hai đều vượt trần trên câu tiếng Việt/Nhật dài.*

---

## Chương 5. Hệ thống Thước đo, Thực nghiệm Đối chuẩn & Thảo luận

### 5.1. Mối liên hệ giữa Hàm mất mát và Thước đo Đánh giá

Để tránh lỗi kinh điển *"học một đằng, đánh giá một nẻo"*, đồ án làm rõ sự tương ứng trực tiếp giữa mục tiêu huấn luyện và thước đo kiểm thử:
- Cả **InfoNCE** (tối đa hóa xác suất Softmax của cặp đúng) và **Pairwise Sigmoid** (đẩy $P(y=+1) \to 1$ cho cặp đúng và $0$ cho cặp sai) đều trực tiếp tối đa hóa tích vô hướng $v_{I_i} \cdot v_{T_i}^T$ (Cosine Similarity sau chuẩn hóa $L_2$) của cặp tương ứng so với các cặp khác.
- Khi kiểm thử bằng phép nhân ma trận $S = V_I V_T^T$, việc nâng điểm cặp đúng trực tiếp đẩy thứ hạng $\text{Rank}(y_i^*)$ lên đầu bảng, qua đó tối ưu trực tiếp các thước đo xếp hạng **Recall@K** và **MRR**.

### 5.2. Định nghĩa Toán học các Độ đo

1. **Recall@K ($K \in \{1, 5, 10\}$):** Tỷ lệ phần trăm truy vấn có đối tượng đúng nằm trong Top-$K$:
   $$\text{Recall@K} = \frac{1}{|\mathcal{Q}|} \sum_{i=1}^{|\mathcal{Q}|} \mathbb{I}\big(\text{Rank}(y_i^*) \le K\big) \times 100\%$$
2. **Mean Recall (mR):** Trung bình cộng của R@1, R@5, R@10.
3. **Mean Reciprocal Rank (MRR):** Trung bình nghịch đảo thứ hạng đầu tiên của kết quả đúng:
   $$\text{MRR} = \frac{1}{|\mathcal{Q}|} \sum_{i=1}^{|\mathcal{Q}|} \frac{1}{\text{Rank}(y_i^*)}$$
4. **Modality Gap ($\Delta_{\text{modality}}$):** Khoảng cách Euclidean giữa tâm cụm vector ảnh và tâm cụm vector văn bản:
   $$\Delta_{\text{modality}} = \|\mu_I - \mu_T\|_2 = \left\|\frac{1}{N}\sum_{i=1}^N v_{I_i} - \frac{1}{M}\sum_{j=1}^M v_{T_j}\right\|_2$$
5. **Độ phức tạp & Hiệu năng vận hành:** Số tham số, số chiều vector, dung lượng FAISS index, thời gian mã hóa và thông lượng streaming (fps).

### 5.3. Môi trường Cài đặt Thực nghiệm

- **Phần cứng:**
  - *Mã hóa & Benchmark NewsSeek (698 video / 164,476 frames):* Google Colab **NVIDIA L4 (22 GB VRAM)**, chế độ **FP16 autocast**, giải mã video in-memory tuần tự (`cap.grab()`) + 4 luồng prefetch CPU.
  - *Benchmark MS COCO 5K & Kiểm thử hệ thống local:* NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM) / CPU Linux cục bộ (cho truy vấn online thời gian thực).
- **Phần mềm:** Python 3.10+, PyTorch 2.x, HuggingFace `transformers`, `faiss-cpu` (`IndexFlatIP`), `opencv-python-headless`, `sentencepiece`, FastAPI + Uvicorn, React + Vite + Tailwind CSS v4, Streamlit.
- **Kiểm định tính toàn vẹn kho vector xuất từ Colab:** Kiểm tra trực tiếp cấu trúc nhị phân của cả hai file `index.faiss` (`336.8 MB` CLIP 512D và `505.3 MB` SigLIP 768D) xác nhận **0 NaN, 0 Inf, 0 Zero-norm**, chuẩn hóa $L_2 = 1.000000$ trên toàn bộ 164,476 vector và khớp 100% metadata của 698 video.

### 5.4. Kết quả Thực nghiệm 1: MS COCO Karpathy Test 5K (Text-to-Image)

| Chỉ số Đánh giá | OpenAI CLIP (ViT-B/32) | Google SigLIP (ViT-B/16-224) | Chênh lệch ($\Delta$) | Vượt trội |
| :--- | :---: | :---: | :---: | :---: |
| **T2I Recall@1** | 30.51% | **47.81%** | **+17.30%** | SigLIP |
| **T2I Recall@5** | 55.96% | **72.45%** | **+16.49%** | SigLIP |
| **T2I Recall@10** | 66.82% | **80.98%** | **+14.16%** | SigLIP |
| **T2I Mean Recall (mR)** | 51.10% | **67.08%** | **+15.98%** | SigLIP |
| **T2I MRR** | 0.4262 | **0.5908** | **+0.1646** | SigLIP |
| **Modality Gap ($\downarrow$)** | **0.8269** | 1.0524 | +0.2255 | CLIP |
| **Điểm TB Cặp Dương (Pos)** | 0.3046 | 0.1150 | -0.1896 | *(Khác thang đo $t, b$)* |
| **Thời gian encode 25,010 text** | **7.20 s** | 24.26 s | +17.06 s | CLIP |
| **Thời gian encode 5,000 ảnh (thô)\*** | 888.07 s | 50.46 s | *(Khác điều kiện I/O/cache)* | *Không kết luận tốc độ* |

*\*Lưu ý khoa học:* Về lý thuyết, ViT-B/16 (196 tokens) có FLOPs lớn hơn ViT-B/32 (49 tokens) khoảng 4 lần. Thời gian 888.07 s của lượt chạy CLIP phản ánh khác biệt điều kiện I/O/cache đĩa nên báo cáo không kết luận SigLIP encode ảnh nhanh hơn CLIP.

**Nhận xét:** Trên ảnh tĩnh đời thường chuẩn hóa, SigLIP tạo bước nhảy vọt **+17.30% R@1** và **+0.1646 MRR**. Kết quả này cộng hưởng từ 3 yếu tố: (1) hàm Pairwise Sigmoid Loss khắc phục Semantic Collision (vốn đạt 100% ở $B \ge 32$ trên COCO), (2) lưới patch $16 \times 16$ (196 tokens so với 49 tokens) giữ chi tiết vật thể nhỏ tốt gấp 4 lần, và (3) không gian nhúng 768D huấn luyện trên tập WebLI quy mô lớn.

### 5.5. Kết quả Thực nghiệm 2: NewsSeek Multilingual Benchmark (698 Video / 164,476 Keyframes)

Truy xuất video được đánh giá bằng chiến lược **Video Max-Pooling** ($\text{Score}(V_i, q) = \max_{k \in \mathcal{K}_i} \text{sim}(v_k, v_q)$):

| Chỉ số Đánh giá | OpenAI CLIP (ViT-B/32) | Google SigLIP (ViT-B/16-224) | Chênh lệch ($\Delta$) | Vượt trội |
| :--- | :---: | :---: | :---: | :---: |
| **Video Recall@1 (Max-Pool)** | 38.40% | **40.54%** | **+2.14%** (+5.6% tương đối) | SigLIP |
| **Video Recall@5 (Max-Pool)** | 63.47% | **64.61%** | **+1.14%** | SigLIP |
| **Video Recall@10 (Max-Pool)** | **75.64%** | 73.78% | -1.86% | CLIP |
| **Video Mean Recall (mR)** | 59.17% | **59.64%** | **+0.47%** | SigLIP |
| **Video MRR** | 0.5009 | **0.5159** | **+0.0150** | SigLIP |
| **R@1 English (615 video)** | 39.19% | **42.28%** | **+3.09%** | SigLIP |
| **R@1 Non-EN metadata (83 video)** | **32.53%** | 27.71% | -4.82% | CLIP |
| **Modality Gap ($\downarrow$)** | **0.8230** | 1.0622 | +0.2392 | CLIP |
| **Thông lượng Streaming (L4 GPU)** | 57.3 fps (47.8 phút) | 57.3 fps (47.8 phút) | Encode song song FP16 | Đồng hạng |

**Nhận xét:**
- Khi chuyển sang miền tin tức thực tế phức tạp (nhiều cảnh dẫn trường quay, tiêu đề mang tính báo chí trừu tượng), khoảng cách giữa hai mô hình thu hẹp nhưng **SigLIP vẫn giữ ưu thế rõ ở độ chính xác đỉnh** (R@1 +2.14%, R@5 +1.14%, MRR +0.0150, và đặc biệt nhóm 615 video tiếng Anh đạt 42.28% vs 39.19%).
- Hiện tượng **CLIP đạt R@1_NonEN (32.53% vs 27.71%) và R@10 (75.64% vs 73.78%) cao hơn** được giải thích định lượng bởi kết quả kiểm tra `newsseek_manifest.json` ở Mục 4.2: **68.7% (57/83)** video gắn nhãn Non-EN thực chất có tiêu đề tiếng Anh, trong khi 26 video còn lại (`ja`/`zh`/`vi`) chứa nhiều tên riêng địa danh và ngày phát sóng đặc thù ít liên hệ trực tiếp với hình ảnh khung hình.

### 5.6. Kết quả Thực nghiệm 3: Đánh giá Phân loại Truy vấn (Query Taxonomy Benchmark)

Thực nghiệm mở rộng trên kho 164,476 keyframes NewsSeek theo 3 trục chuẩn quốc tế VBS/TRECVID (`scripts/evaluate_query_taxonomy.py` và bộ truy vấn bám ngữ cảnh VLM `report/vlm_newsseek_taxonomy_queries.md`):

| Trục Taxonomy | Mục tiêu & Cơ chế đánh giá | Kết quả định lượng nổi bật (CLIP vs SigLIP) |
| :--- | :--- | :--- |
| **1. Textual KIS** *(Known-Item Search)* | Tìm chính xác 1 khung hình/video mục tiêu ("kim trong đáy bể"). | Trên truy vấn tự do chi tiết (`KIS_1`, `KIS_5` EN), SigLIP đạt biên phân tách $\Delta$ cao gấp **3.5–6.8 lần** CLIP. Trên bộ Grounded VLM, SigLIP đạt **Rank 1** (`KIS_03` Đập Tam Hiệp, `KIS_05` VI) và **Rank 4** (`KIS_02` Cháy phà, CLIP Rank 10), trong khi CLIP vẫn cạnh tranh ở một số truy vấn ngắn (`KIS_01`). |
| **2. Temporal Alignment** *(Chuỗi sự kiện $E_1 \to E_2$)* | Căn chỉnh chuỗi hành động tuần tự ($\Delta t \ge 3$s) bằng Quy hoạch động đơn điệu (`temporal_dp.py`). | Trên truy vấn tiếng Việt, CLIP sinh rất nhiều chuỗi nhiễu (64–72 chuỗi với span $>500$s), còn SigLIP lọc chặt hơn rõ rệt (28–60 chuỗi, span sát hành động thực như `9.51s` ở `TEMP_2` EN và `24.96s` ở `TEMP_1` VI). |
| **3. Ad-hoc Video Search (AVS)** | Tìm tối đa số video phân biệt cùng chủ đề rộng trong Top-30. | Trên 5 chủ đề VLM-grounded tiếng Anh, **SigLIP vượt trội ở 4/5 chủ đề** (+22.2% đến +90.9% độ phủ video; ví dụ cứu hộ động đất đạt **21 vs 11 video**). Với truy vấn tiếng Việt chưa dịch, cả hai đều suy giảm và cần tầng dịch VI→EN. |

### 5.7. Giới hạn Thực nghiệm & Tính hợp lệ (Threats to Validity)

Để đánh giá khách quan trước hội đồng phản biện, đồ án chủ động ghi nhận 3 giới hạn phương pháp luận:
1. **Biến nhiễu kiến trúc Patch & Dữ liệu tiền huấn luyện:** Cặp đối chuẩn dùng hai checkpoint phổ biến là **CLIP ViT-B/32** (49 patches, WIT-400M) và **SigLIP ViT-B/16** (196 patches, WebLI). Mức chênh lệch +17.30% R@1 trên COCO là hiệu ứng tổng hợp của cả Sigmoid Loss, độ phân giải patch 4x, chiều 768D và quy mô tập huấn luyện — không quy riêng cho một yếu tố đơn lẻ. Đối chứng cô lập hơn với `openai/clip-vit-base-patch16` là bước mở rộng trực tiếp tiếp theo.
2. **Phạm vi chiều đánh giá:** Benchmark toàn tập hiện tập trung vào chiều **Text-to-Image / Text-to-Video**; chiều ngược I2T/V2T và so sánh Mean-Pooling vs Max-Pooling đã cài đặt hàm tính sẵn trong `src/evaluation/metrics.py` để mở rộng.
3. **Tính hỗn hợp ngôn ngữ trong nhãn NewsSeek:** Do 57/83 video gắn nhãn Non-EN dùng tiêu đề tiếng Anh, năng lực tiếng Việt thuần được kiểm chứng riêng qua bộ truy vấn song ngữ và test suite `tests/test_vietnamese_retrieval.py`.

---

## Chương 6. Chương trình Minh họa (Full-Stack Demo System)

### 6.1. Kiến trúc Hệ thống Ứng dụng

Nhằm trực quan hóa sự khác biệt giữa CLIP và SigLIP trên dữ liệu thực tế 164,476 keyframes, đồ án xây dựng hệ thống tìm kiếm đối chiếu song song Full-Stack:

```mermaid
flowchart LR
    UI["React + Vite Web UI (Port 8000) / Streamlit UI (Port 8501)"] --> API["FastAPI Backend (server.py)"]
    API --> TR["QueryTranslator VI -> EN (Taxonomy Bank / NMT / Offline Fallback)"]
    TR --> ENG["ComparativeSearchEngine (Song song CLIP & SigLIP)"]
    ENG --> F1["FAISS IndexFlatIP - CLIP (512D, 164,476 vecs)"]
    ENG --> F2["FAISS IndexFlatIP - SigLIP (768D, 164,476 vecs)"]
    F1 --> DD["3 Chế độ Dedup: Video Max-Pool / Temporal NMS / Raw"]
    F2 --> DD
    DD --> TEL["Telemetry trực tiếp: Score, Margin Δ, Rank-1 Agreement, Latency"]
    TEL --> UI
```

Các tính năng kỹ thuật nổi bật đã hoàn thiện:
- **Truy vấn song song (Dual-Model Side-by-Side):** Hiển thị đồng thời kết quả Top-$K$ của CLIP và SigLIP kèm độ trễ mã hóa, điểm Cosine, biên tách đỉnh (Separation Margin) và độ đồng thuận Top-5 / Rank-1.
- **Bộ dịch truy vấn đa tầng Việt → Anh (`src/video_pipeline/query_translator.py`):** Tự động nhận diện tiếng Việt có dấu / không dấu và dịch sang tiếng Anh qua 3 tầng (Taxonomy Bank + LRU Cache → Online NMT → Offline MarianMT / Fallback an toàn), giải quyết triệt để hiện tượng phân mảnh và cắt cụt token tiếng Việt.
- **3 Chế độ Khử trùng lặp (Deduplication):** *Video Max-Pool* (mỗi video giữ khung hình đỉnh nhất), *Temporal NMS* (loại khung hình cùng video cách nhau dưới $\Delta t$ giây) và *Raw Keyframes*.
- **Kiểm thử tự động (`tests/test_vietnamese_retrieval.py`):** Đã kiểm chứng toàn bộ unit tests nhận diện ngôn ngữ và deduplication (`6/6 PASS` trong `0.005s`) cùng các endpoint `/api/status`, `/api/benchmark`, `/api/search` trên dữ liệu 164,476 vector NewsSeek.

### 6.2. Ảnh chụp Minh họa Giao diện Demo Thực tế

Các ảnh chụp dưới đây được ghi nhận trực tiếp từ hệ thống Full-Stack (`http://127.0.0.1:8000`) chạy trên kho vector **164,476 keyframes NewsSeek** ở môi trường CPU cục bộ:

1. **Tìm kiếm song song CLIP vs SigLIP bằng câu truy vấn tiếng Việt (Hình 6.1):**
   - **Truy vấn gốc (VI):** *"Người đi xe máy trên đường phố đông đúc"* → tự động dịch sang tiếng Anh (**VI → EN**): *"People riding motorbikes on a crowded street"* (`Cache / Google NMT`, `0.07 ms`).
   - **Chế độ:** `Video Max-Pool (1/video)`, Top-$K = 12$.
   - **Kết quả đo trực tiếp (Live Telemetry):**
     - **Rank-1 Agreement:** **Identical Match** — cả hai mô hình đều truy xuất chính xác phóng sự tài liệu về Việt Nam *"Inside a Changing Nation | Vietnam: Looking for Home (full documentary) | FRONTLINE/World"* ở vị trí #1 (CLIP tại mốc `08:13`, điểm `34.9%`; SigLIP tại mốc `12:43`, điểm `14.5%`).
     - **Độ trễ truy vấn trên CPU (Text Encode + FAISS 164K):** CLIP **`115.78 ms`** / SigLIP **`539.84 ms`** (đều dưới 0.6 giây không cần GPU).
     - **Separation Margin ($\Delta$ Top1–Top2):** CLIP `2.79%` / SigLIP `1.09%`; độ trùng khớp video Top-5: `2/5`.

![Giao diện tìm kiếm song song CLIP vs SigLIP với truy vấn tiếng Việt trên 164,476 keyframes NewsSeek](./figures/demo_01_dual_search_vi.png)
*Hình 6.1: Màn hình tìm kiếm đối chiếu song song CLIP ViT-B/32 vs SigLIP ViT-B/16-224 trên NewsSeek (164,476 keyframes) với tính năng tự động dịch VI→EN và Video Max-Pooling.*

2. **Bảng Dashboard Đối chuẩn Thực nghiệm — NewsSeek 698 Video (Hình 6.2):**

![Bảng Dashboard đối chuẩn NewsSeek 698 video / 164,476 keyframes](./figures/demo_02_benchmark_newsseek.png)
*Hình 6.2: Giao diện Benchmark Report hiển thị bảng so sánh định lượng CLIP vs SigLIP trên toàn bộ 698 video (164,476 keyframes) tập NewsSeek cùng các nhận định kỹ thuật.*

3. **Bảng Dashboard Đối chuẩn Thực nghiệm — MS COCO Karpathy Test 5K (Hình 6.3):**

![Bảng Dashboard đối chuẩn MS COCO Karpathy Test 5K](./figures/demo_03_benchmark_coco.png)
*Hình 6.3: Giao diện Benchmark Report hiển thị kết quả đối chuẩn MS COCO Karpathy Test Split (5,000 ảnh / 25,010 chú thích), nổi bật với mức chênh lệch +17.30% R@1 của SigLIP.*

---

## Chương 7. Kết luận & Hướng Phát triển

### 7.1. Kết luận

Đồ án đã hoàn thành trọn vẹn mục tiêu nghiên cứu lý thuyết, tái hiện mô hình, phân tích dữ liệu, đối chuẩn định lượng quy mô lớn và xây dựng hệ thống minh họa thực tế:
1. **Về mặt Lý thuyết:** Làm rõ bản chất tiến hóa từ Contrastive InfoNCE Softmax (CLIP) sang Pairwise Sigmoid Loss kèm Learnable Bias $b=-10$ và Ring Collective Permute (SigLIP), giải quyết trực diện hai nút thắt cốt lõi là băng thông `All-Gather` và hiện tượng *Semantic Collision*.
2. **Về mặt Thực nghiệm:** Khẳng định **SigLIP (ViT-B/16-224)** vượt trội rõ rệt về độ chính xác xếp hạng đỉnh trên cả ảnh tĩnh chuẩn hóa (**MS COCO 5K: 47.81% vs 30.51% R@1**) lẫn video thời sự thực tế (**NewsSeek 698 video: 40.54% vs 38.40% R@1, 0.5159 vs 0.5009 MRR**) và trên phần lớn bài toán KIS/Temporal/AVS bám ngữ cảnh; trong khi **CLIP (ViT-B/32)** nhẹ hơn về tài nguyên (512D, ~151M tham số), duy trì Modality Gap hẹp hơn và độ phủ R@10 cạnh tranh trên tin tức.
3. **Về mặt Ứng dụng:** Chứng minh việc kết hợp kho vector FAISS, Video Max-Pooling, Monotonic DP và tầng dịch truy vấn VI→EN biến các mô hình VLM nền tảng thành công cụ tìm kiếm video tiếng Việt có độ chính xác và tốc độ đáp ứng thực tế.

### 7.2. Hướng Phát triển

- Bổ sung đối chứng cô lập cùng kích thước patch (**CLIP ViT-B/16** vs **SigLIP ViT-B/16**) và mở rộng sang thế hệ **SigLIP 2 / ViT-So400m@384px**.
- Đánh giá đầy đủ chiều ngược **Image-to-Text (I2T) / Video-to-Text (V2T)** và so sánh định lượng **Mean-Pooling vs Max-Pooling** trên kho vector NewsSeek.
- Tích hợp tầng **Re-ranking đa phương thức** (BLIP-2 / Cross-Encoder hoặc Reranker VLM) cho Top-20 ứng viên và kết hợp tín hiệu phụ đề ASR (Whisper) với đặc trưng thị giác cho video thời sự.

---

## Phụ lục A. Bảng Phân công Công việc & Tiến độ

*(Điền tên thành viên và cập nhật ngày thực tế theo yêu cầu Mục 2.9 của `workflow.md`)*

| Giai đoạn | Hạng mục công việc | Phụ trách | Thời gian dự kiến | Sản phẩm đầu ra | Trạng thái |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Tuần 1–2** | Đọc bài báo gốc (CLIP, SigLIP, ALIGN, BLIP, BLIP-2), phát biểu bài toán & Related Works | `[Thành viên ...]` | `[DD/MM – DD/MM]` | `problem/`, `related-work/`, `vision-language/` | Hoàn thành |
| **Tuần 3–4** | Nghiên cứu sâu kiến trúc, hàm mất mát & thiết kế hệ thống thước đo đánh giá | `[Thành viên ...]` | `[DD/MM – DD/MM]` | `pipeline/`, `evaluation/`, `clip_vs_siglip_deep_dive_report.md` | Hoàn thành |
| **Tuần 5–6** | Tải & phân tích EDA dữ liệu MS COCO 5K và NewsSeek 698 video | `[Thành viên ...]` | `[DD/MM – DD/MM]` | 2 EDA notebooks + `eda_report.md` | Hoàn thành |
| **Tuần 7–8** | Cài đặt wrappers, pipeline streaming GPU (Colab L4/Kaggle), xây dựng FAISS & chạy Benchmark | `[Thành viên ...]` | `[DD/MM – DD/MM]` | `src/`, `Colab_Encode_NewsSeek_Clean.ipynb`, JSON kết quả | Hoàn thành |
| **Tuần 9–10** | Xây dựng Demo Full-Stack (FastAPI + React + Streamlit), VI→EN translator, Query Taxonomy & Tests | `[Thành viên ...]` | `[DD/MM – DD/MM]` | `server.py`, `frontend/`, `app.py`, `tests/` | Hoàn thành |
| **Tuần 11** | Tổng hợp báo cáo Doc/PDF, thiết kế Slide bảo vệ & tổng duyệt | `[Cả nhóm]` | `[DD/MM – DD/MM]` | Báo cáo Final + Slide bảo vệ | Đang hoàn thiện |

---

## Tài liệu Tham khảo (References)

1. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* International Conference on Machine Learning (ICML), pp. 8748–8763.
2. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). *Sigmoid Loss for Language Image Pre-Training.* IEEE/CVF International Conference on Computer Vision (ICCV), pp. 11975–11986.
3. Karpathy, A., & Fei-Fei, L. (2015). *Deep Visual-Semantic Alignments for Generating Image Descriptions.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3128–3137.
4. Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context.* European Conference on Computer Vision (ECCV), pp. 740–755.
5. Jia, C., Yang, Y., Xia, Y., Chen, Y. T., Parekh, Z., Pham, H., ... & Duerig, T. (2021). *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision (ALIGN).* ICML, pp. 4904–4916.
6. Cherti, M., Beaumont, R., Wightman, R., Wortsman, M., Ilharco, G., Gordon, C., ... & Jitsev, J. (2023). *Reproducible Scaling Laws for Contrastive Language-Image Learning (OpenCLIP).* CVPR, pp. 2818–2829.
7. Li, J., Li, D., Xiong, C., & Hoi, S. (2022). *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML, pp. 12888–12900.
8. Li, J., Li, D., Savarese, S., & Hoi, S. (2023). *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.* ICML, pp. 19730–19742.
9. Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022). *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* NeurIPS.
10. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs (FAISS).* IEEE Transactions on Big Data, 7(3), 535–547.

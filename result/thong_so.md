# Thông Số & Kết Quả Thực Nghiệm Trực Tiếp Trên UI (CLIP vs SigLIP)

- **Thời điểm thực nghiệm:** 14/12/2026
- **Hệ thống kiểm thử:** Dual-Model Semantic Retrieval Workstation (`http://127.0.0.1:8000` — FastAPI + React + FAISS `IndexFlatIP`)
- **Môi trường suy luận trực tiếp:** CPU cục bộ (không cần GPU cho truy vấn online)
- **Hai mô hình đối chuẩn:**
  - **OpenAI CLIP:** `openai/clip-vit-base-patch32` (512D Float32, Patch 32×32 – 49 tokens, BPE 49k)
  - **Google SigLIP:** `google/siglip-base-patch16-224` (768D Float32, Patch 16×16 – 196 tokens, SentencePiece 250k)
- **Kho dữ liệu truy vấn trực tiếp:** NewsSeek Multilingual News Video (**698 video / 164,476 keyframes** đã chuẩn hóa $L_2 = 1.000000$)
- **Kho dữ liệu đối chuẩn trên Dashboard:** NewsSeek 698 video & MS COCO Karpathy Test 5K (5,000 ảnh / 25,010 chú thích)

---

## 1. Bảng Tổng Hợp Thông Số 5 Kịch Bản Truy Vấn Trực Tiếp (NewsSeek, $K = 6$)

| Mã TN | Truy vấn gốc (Tiếng Việt) | Dịch VI→EN | Câu truy vấn hiệu lực (Encoded Query) | Bộ dịch / Độ trễ dịch | Chế độ Dedup | Độ trễ CLIP / SigLIP | Top-1 CLIP / SigLIP | Margin $\Delta$ CLIP / SigLIP | Top-5 Match |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TN1** | *Người đi xe máy trên đường phố đông đúc* | **BẬT** | `"The biker on the crowded street"` | Cache (`Opus-MT Offline`) / `0.10 ms`\* | `Video Max-Pool` | **117.01 ms** / 296.72 ms | 31.2% / 13.8% | **1.55%** / 0.45% | `2/5` |
| **TN2** | *Người đi xe máy trên đường phố đông đúc* | **TẮT** | *(Tiếng Việt gốc — không dịch)* | Disabled | `Video Max-Pool` | 216.32 ms / 414.37 ms | 30.7% / 13.0% | **0.30%** / 0.45% | `1/5` |
| **TN3** | *Phà chở khách bốc cháy nghi ngút khói đen trên biển* | **BẬT** | `"All passengers are on fire"` *(lệch nghĩa NMT)* | `Opus-MT Offline` / `854.78 ms` | `Video Max-Pool` | **127.04 ms** / 368.85 ms | 32.2% / 12.3% | **1.52%** / 0.93% | `2/5` |
| **TN4** | *Đội cứu hộ đào bới đống đổ nát sau động đất* | **BẬT** | `"Rescue team dug into the debris after the earthquake"` | `Opus-MT Offline` / `1001.61 ms` | `Video Max-Pool` | **144.54 ms** / 362.89 ms | 35.4% / 17.4% | **0.99%** / 0.67% | `0/5` |
| **TN5** | *Người đi xe máy trên đường phố đông đúc* | **BẬT** | `"The biker on the crowded street"` | Cache (`Opus-MT Offline`) / `0.06 ms` | `Temporal NMS (≥5s)` | **123.59 ms** / 358.98 ms | 31.2% / 13.8% | **0.66%** / 0.42% | `1/5` |

*\*Ghi chú:* Lần gọi khởi tạo (cold-start) của mô hình dịch ngoại tuyến `Opus-MT Offline` tốn `30,428.7 ms` để nạp trọng số vào RAM; từ các câu sau độ trễ dịch thực tế chỉ ~`0.85–1.00 s` (và `0.06–0.10 ms` khi trúng LRU Cache).

---

## 2. Chi Tiết Kết Quả & Ảnh Minh Họa Zoom Cận Cảnh Từng Thực Nghiệm

### Thực nghiệm 1 (TN1): Truy vấn Tiếng Việt có Dịch Tự Động (`Video Max-Pool`, $K = 6$)

- **Truy vấn gốc:** `Người đi xe máy trên đường phố đông đúc`
- **Cấu hình:** Auto-Translate `ON` → `"The biker on the crowded street"` (`Cache (Opus-MT Offline) • 0.1 ms`), Dedup = `Video Max-Pool (1/video)`
- **Query Profile:** `TIẾNG VIỆT (VI)` · `COMPLEX_COMPOSITIONAL` · `Video Max-Pool (1/video)` · `Relational / Spatial Cue`
- **Telemetry:** CLIP `117.01 ms` | SigLIP `296.72 ms` | Top-1 `31.2%` vs `13.8%` | Margin $\Delta$ `1.55%` vs `0.45%` | Top-5 Video Match `2/5` | Rank-1 Agreement: `Divergent Perspectives`

| Hạng | OpenAI CLIP ViT-B/32 (512D) | Thời điểm / Frame | Điểm | Google SigLIP ViT-B/16-224 (768D) | Thời điểm / Frame | Điểm |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **#1** | *Inside a Changing Nation \| Vietnam: Looking for Home (full documentary) \| FRONTLINE/World* | `08:30` (`#15307`, Peak/44f) | **31.2%** | *Why Lebanon is divided over the war with Israel \| On The Ground* | `14:06` (`#21159`, Peak/15f) | **13.7%** |
| **#2** | *Why Lebanon is divided over the war with Israel \| On The Ground* | `14:03` (`#21075`, Peak/5f) | 30.4% | *When shame changes sides - The case of Gisèle Pelicot \| DW Documentary* | `51:17` (`#76940`, Peak/4f) | 13.6% |
| **#3** | *Survivors uncover new evidence in Australia’s contaminated blood scandal \| Australian Story* | `24:13` (`#36348`, Peak/4f) | 29.5% | *Illegal dolphin hunting \| DW Documentary* | `18:22` (`#27558`, Peak/3f) | 13.6% |

*(Lưu ý: SigLIP đưa đúng bộ phim tài liệu Việt Nam `Inside a Changing Nation | Vietnam: Looking for Home...` lên vị trí **#4** tại mốc `12:58` / `#23330`, Peak/34f, điểm `13.1%`.)*

![Kết quả TN1 — Truy vấn tiếng Việt có dịch tự động VI->EN, Video Max-Pool](./01_vi_translated_motorbike_maxpool.png)

---

### Thực nghiệm 2 (TN2 — Ablation): Cùng Truy Vấn Nhưng TẮT Dịch Tự Động (Raw Vietnamese)

- **Truy vấn gốc:** `Người đi xe máy trên đường phố đông đúc`
- **Cấu hình:** Auto-Translate `OFF` (mã hóa thẳng tiếng Việt có dấu), Dedup = `Video Max-Pool (1/video)`
- **Telemetry:** CLIP `216.32 ms` (+85% chậm hơn TN1) | SigLIP `414.37 ms` (+40% chậm hơn TN1) | Top-1 `30.7%` vs `13.0%` | Margin $\Delta$ CLIP sụt mạnh từ `1.55%` → **`0.30%`** | Top-5 Video Match giảm `2/5` → **`1/5`**

| Hạng | OpenAI CLIP ViT-B/32 (512D) | Thời điểm / Frame | Điểm | Google SigLIP ViT-B/16-224 (768D) | Thời điểm / Frame | Điểm |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **#1** | *Danger Warning: Risks of Children Overusing Electronic Devices \| News Roundup \| VTV24* | `09:32` (`#17171`, Peak/27f) | 30.7% | *BREAKING NEWS \| 188 still missing after strongest earthquake in a decade in Colombia \| VTV24* | `04:57` (`#7426`, Peak/28f) | 13.0% |
| **#2** | *BREAKING NEWS \| 188 still missing after strongest earthquake in a decade in Colombia \| VTV24* | `00:35` (`#891`, Peak/31f) | 30.5% | *Ministry of Construction explains social housing purchase prices \| News Roundup \| VTV24* | `08:43` (`#15710`, Peak/12f) | 12.7% |
| **#3** | *11:30 AM Launch of the Vegetarian Culinary Association* | `00:20` (`#503`, Peak/3f) | 30.4% | *Dozens of utility poles block a billion-dong road \| News Cluster \| VTV24* | `00:37` (`#1128`, Peak/43f) | 12.6% |

- **Phát hiện đối chứng (Ablation Insight):** Khi tắt dịch VI→EN, **cả hai mô hình đều sụp đổ hoàn toàn về mặt ngữ nghĩa** và rơi vào hiện tượng *OCR / script-matching bias*: kéo hàng loạt bản tin VTV24 có chữ tiếng Việt chạy trên màn hình (trẻ em dùng điện thoại, động đất Colombia, nhà ở xã hội) thay vì cảnh xe máy. Độ phân tách đỉnh (Margin $\Delta$) của CLIP giảm hơn 5 lần (`1.55%` → `0.30%`), đồng thời thời gian mã hóa câu tăng đáng kể do chuỗi tiếng Việt bị bẻ thành số lượng token lớn hơn nhiều.

![Kết quả TN2 — Ablation tắt dịch tự động, truy vấn tiếng Việt gốc](./02_vi_raw_ablation_motorbike.png)

---

### Thực nghiệm 3 (TN3): Sự Kiện Khẩn Cấp (Phà Cháy Trên Biển) — Phân Tích Lệch Nghĩa Bộ Dịch Ngoại Tuyến

- **Truy vấn gốc:** `Phà chở khách bốc cháy nghi ngút khói đen trên biển`
- **Cấu hình:** Auto-Translate `ON` → `"All passengers are on fire"` (`Opus-MT Offline • 854.78 ms`), Dedup = `Video Max-Pool (1/video)`
- **Telemetry:** CLIP `127.04 ms` | SigLIP `368.85 ms` | Top-1 `32.2%` vs `12.3%` | Margin $\Delta$ `1.52%` vs `0.93%` | Top-5 Video Match `2/5`

| Hạng | OpenAI CLIP ViT-B/32 (512D) | Thời điểm / Frame | Điểm | Google SigLIP ViT-B/16-224 (768D) | Thời điểm / Frame | Điểm |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **#1** | *How the war is being brought to Russian consumers* | `02:03` (`#3086`, Peak/6f) | 32.2% | *How a catering truck helped Trump secretly switch planes amid threat from Iran* | `01:33` (`#2811`, Peak/4f) | 12.3% |
| **#2** | *How a catering truck helped Trump secretly switch planes amid threat from Iran* | `03:10` (`#5697`, Peak/2f) | 30.8% | *Huge fire breaks out at industrial estate* | `01:57` (`#2943`, Peak/28f) | 11.7% |
| **#3** | *Colombia earthquake kills over 160 people \| Trump vaccine overhaul \| North Korea troops for Russia* | `09:00` (`#13509`, Peak/19f) | 30.8% | *The full timeline: How double murderer Simon Levy was caught after years of crimes* | `03:44` (`#5618`, Peak/2f) | 11.3% |

- **Phát hiện quan trọng về sai số tầng dịch (Error Analysis):** Trong phiên chạy không gọi được dịch trực tuyến, hệ thống tự động hạ tầng sang `Opus-MT Offline` (MarianMT nhẹ), dẫn tới bản dịch bị mất các từ khóa thị giác cốt lõi (*ferry / black smoke / sea* bị rút gọn thành `"All passengers are on fire"`). Hệ quả là cả hai mô hình không kéo được video phà cháy lên Top-3, dù **SigLIP vẫn bám được khái niệm hỏa hoạn lớn** ở vị trí **#2** (*Huge fire breaks out at industrial estate*, `Peak/28f`). Đây là bằng chứng thực nghiệm rõ nét về sự phụ thuộc chất lượng truy vấn vào độ chính xác của tầng dịch máy.

![Kết quả TN3 — Truy vấn phà cháy trên biển (phân tích lệch nghĩa Opus-MT Offline)](./03_vi_translated_ferry_fire.png)

---

### Thực nghiệm 4 (TN4): Tìm Kiếm Đa Video Cứu Hộ Động Đất (Multi-Positive / AVS)

- **Truy vấn gốc:** `Đội cứu hộ đào bới đống đổ nát sau động đất`
- **Cấu hình:** Auto-Translate `ON` → `"Rescue team dug into the debris after the earthquake"` (`Opus-MT Offline • 1001.61 ms`), Dedup = `Video Max-Pool (1/video)`
- **Telemetry:** CLIP `144.54 ms` | SigLIP `362.89 ms` | Top-1 `35.4%` vs `17.4%` | Margin $\Delta$ `0.99%` vs `0.67%` | Top-5 Video Match `0/5`

| Hạng | OpenAI CLIP ViT-B/32 (512D) | Thời điểm / Frame | Điểm | Google SigLIP ViT-B/16-224 (768D) | Thời điểm / Frame | Điểm |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **#1** | *At least 240 killed in Colombia's biggest earthquake in years* | `01:07` (`#1692`, Peak/6f) | **35.3%** | *At least 132 people killed following powerful quake in Colombia* | `01:00` (`#1500`, Peak/9f) | **17.4%** |
| **#2** | *Latest news bulletin \| August 12th, 2026 – Morning* | `08:52` (`#13314`, Peak/5f) | 35.1% | *Rescuers race against time to find Colombia quake survivors \| ABC NEWS* | `00:12` (`#320`, Peak/12f) | **17.0%** |
| **#3** | *MORNING NEWS: Suspect charged for child abuse at Bau Pagoda, Phu Tho \| VTV24* *(nhiễu)* | `04:29` (`#8086`, Peak/5f) | 34.2% | *Colombia earthquake death toll rises above 200 as rescuers race to find survivors* | `01:03` (`#1581`, Peak/9f) | **16.9%** |

- **Phân tích nổi bật:** Khi bản dịch giữ trọn ngữ nghĩa (`Rescue team dug into the debris after the earthquake`), **SigLIP đạt độ chính xác tuyệt đối 3/3 video cứu hộ động đất Colombia ngay ở Top-3** (đều là các video khác nhau cùng sự kiện — minh họa trực tiếp ưu thế xử lý đa mẫu dương **Multi-Positive** của Pairwise Sigmoid Loss), trong khi CLIP tìm đúng ở #1 nhưng bị lọt 1 video tin tức không liên quan (VTV24) ngay ở #3.

![Kết quả TN4 — Truy vấn cứu hộ động đất, SigLIP đạt 3/3 chính xác ở Top-3](./04_vi_translated_earthquake_rescue.png)

---

### Thực nghiệm 5 (TN5): Đối Chiếu Chế Độ Khử Trùng Lặp `Temporal NMS (≥ 5s)`

- **Truy vấn gốc:** `Người đi xe máy trên đường phố đông đúc`
- **Cấu hình:** Auto-Translate `ON` → `"The biker on the crowded street"` (`Cache • 0.06 ms`), Dedup = **`Temporal NMS (≥ 5s)`**
- **Telemetry:** CLIP `123.59 ms` | SigLIP `358.98 ms` | Top-1 `31.2%` vs `13.8%` | Margin $\Delta$ `0.66%` vs `0.42%` | Top-5 Agreement `1/5`

| Hạng | OpenAI CLIP ViT-B/32 (512D) | Thời điểm / Frame | Điểm | Google SigLIP ViT-B/16-224 (768D) | Thời điểm / Frame | Điểm |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **#1** | *Inside a Changing Nation \| Vietnam: Looking for Home...* | `08:30` (`#15307`) | **31.2%** | *Why Lebanon is divided over the war with Israel \| On The Ground* | `14:06` (`#21159`) | **13.7%** |
| **#2** | *Inside a Changing Nation \| Vietnam: Looking for Home...* | `12:58` (`#23330`) | **31.2%** | *When shame changes sides - The case of Gisèle Pelicot \| DW Documentary* | `51:17` (`#76940`) | 13.6% |
| **#3** | *Inside a Changing Nation \| Vietnam: Looking for Home...* | `08:24` (`#15131`) | 30.6% | *Illegal dolphin hunting \| DW Documentary* | `18:22` (`#27558`) | 13.6% |

- **Tác dụng của `Temporal NMS (≥ 5s)` so với `Video Max-Pool` (TN1):** Trong khi `Video Max-Pool` chỉ giữ đúng 1 khung hình đại diện cho mỗi video để tối đa hóa sự đa dạng video (6 video khác nhau), `Temporal NMS (≥ 5s)` cho phép người dùng **nhảy thẳng đến nhiều khoảnh khắc cao trào cách nhau tối thiểu 5 giây trong cùng một video dài**: CLIP tìm ra 5 phân đoạn khác nhau trong phim tài liệu Việt Nam (`08:30`, `12:58`, `08:24`, `11:52`, `12:23`), còn SigLIP tách riêng 3 phân đoạn tại #4–#6 (`12:58`, `08:29`, `12:46`).

![Kết quả TN5 — Chế độ Temporal NMS (>=5s) tách các khoảnh khắc đỉnh trong cùng video](./05_vi_translated_motorbike_temporal_nms.png)

---

## 3. Thực Nghiệm 6: Bảng Đối Chuẩn Định Lượng Trên Benchmark Dashboard

### 6a. NewsSeek Multilingual Video Keyframes (698 Video / 164,476 Keyframes)

| Chỉ số Đánh giá | CLIP (ViT-B/32, 512D) | SigLIP (ViT-B/16, 768D) | Chênh lệch ($\Delta$) | Vượt trội |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1 (Video Max-Pool) ↑** | 38.40% | **40.54%** | `+2.14% (+5.6% Relative)` | **SigLIP** |
| **Recall@5 (Video Max-Pool) ↑** | 63.47% | **64.61%** | `+1.14%` | **SigLIP** |
| **Recall@10 (Video Max-Pool) ↑** | **75.64%** | 73.78% | `-1.86%` | **CLIP** |
| **Mean Recall (mR) ↑** | 59.17% | **59.64%** | `+0.47%` | **SigLIP** |
| **Mean Reciprocal Rank (MRR) ↑** | 0.5009 | **0.5159** | `+0.0150` | **SigLIP** |
| **R@1 English (615 Videos) ↑** | 39.19% | **42.28%** | `+3.09%` | **SigLIP** |
| **R@1 Non-English (83 Videos) ↑** | **32.53%** | 27.71% | `-4.82%` | **CLIP** |
| **Encoding Throughput (Colab GPU) ↑** | 57.3 fps | 57.3 fps | `47.8 min (FP16 Streaming)` | Tie |
| **Modality Gap ↓** | **0.8230** | 1.0622 | `+0.2392` | **CLIP** |
| **Patch Resolution Grid** | 32×32 (49 patches) | **16×16 (196 patches)** | `4x Spatial Density` | **SigLIP** |
| **Embedding Dimension** | 512D Float32 | **768D Float32** | `+256D Semantic Richness` | **SigLIP** |

![Benchmark Dashboard — NewsSeek 698 video / 164,476 keyframes](./06_benchmark_newsseek.png)

---

### 6b. MS COCO Karpathy Test Split (5,000 Ảnh / 25,010 Captions)

| Chỉ số Đánh giá | CLIP (ViT-B/32, 512D) | SigLIP (ViT-B/16, 768D) | Chênh lệch ($\Delta$) | Vượt trội |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1 (R@1) ↑** | 30.51% | **47.81%** | `+17.30% (Bứt phá)` | **SigLIP** |
| **Recall@5 (R@5) ↑** | 55.96% | **72.45%** | `+16.49%` | **SigLIP** |
| **Recall@10 (R@10) ↑** | 66.82% | **80.98%** | `+14.16%` | **SigLIP** |
| **Mean Recall (mR) ↑** | 51.10% | **67.08%** | `+15.98%` | **SigLIP** |
| **Mean Reciprocal Rank (MRR) ↑** | 0.4262 | **0.5908** | `+0.1646` | **SigLIP** |
| **Image Encoding Time (logged)** | 888.07s (5.6 img/s) | 50.46s (99.1 img/s) | `Khác điều kiện I/O & cache` | Tie |
| **Modality Gap** | **0.8269** | 1.0524 | `+0.2255` | **CLIP** |
| **Patch Resolution Grid** | 32×32 (49 patches) | **16×16 (196 patches)** | `4x Spatial Resolution` | **SigLIP** |
| **Embedding Dimension** | 512D Float32 | **768D Float32** | `+256D` | **SigLIP** |

![Benchmark Dashboard — MS COCO Karpathy Test 5K](./07_benchmark_coco.png)

---

## 4. Tổng Kết Các Rút Ra Chính Từ Đợt Thực Nghiệm UI

1. **Hiệu năng truy vấn thời gian thực trên CPU rất khả thi:** Quét toàn bộ 164,476 keyframes bằng FAISS `IndexFlatIP` + mã hóa câu truy vấn chỉ mất trung bình **`117–145 ms`** với CLIP và **`297–369 ms`** với SigLIP (sau khi đã dịch VI→EN).
2. **Tầng dịch VI→EN là bắt buộc cho truy vấn tiếng Việt (TN1 vs TN2):** Tắt dịch khiến cả CLIP và SigLIP bị lệch sang các bản tin có phụ đề/chữ Việt (VTV24), làm Margin $\Delta$ của CLIP giảm hơn 5 lần (`1.55%` → `0.30%`) và độ trễ tăng 40%–85%.
3. **Chất lượng bộ dịch ảnh hưởng trực tiếp tới kết quả truy xuất (TN3 vs TN4):** Khi `Opus-MT Offline` dịch chuẩn (TN4 — cứu hộ động đất), SigLIP đạt độ chính xác 3/3 ở Top-3; ngược lại khi bị mất từ khóa đặc thù (TN3 — phà cháy), độ chính xác giảm mạnh → khẳng định cần ưu tiên bộ dịch chất lượng cao (Google NMT / Taxonomy Bank) và giữ `Opus-MT Offline` làm tầng dự phòng.
4. **Tính bổ trợ rõ ràng của 2 chế độ khử trùng lặp:** `Video Max-Pool` phù hợp cho bài toán khám phá rộng nhiều video (AVS), còn `Temporal NMS (≥ 5s)` giúp khoanh vùng nhiều phân đoạn quan trọng bên trong cùng một phóng sự dài (KIS / Moment Localization).

# Báo cáo Thống kê Dữ liệu Huấn luyện SPAI (First Report)

Báo cáo này tổng hợp thông tin về tập dữ liệu tại thư mục: `/home/hoangnv/Frauddetection/spai/datasets/document_train_normalized`

## 1. Tổng quan Phân bổ Tập dữ liệu (Train/Val)
Dựa trên file `document_train_val.csv`, tập dữ liệu được chia như sau:

| Tập dữ liệu | Số lượng ảnh | Tỷ lệ |
| :--- | :--- | :--- |
| **Huấn luyện (Train)** | 5,280 | 80% |
| **Kiểm thử (Validation)** | 1,322 | 20% |
| **Tổng cộng** | **6,602** | **100%** |

---

## 2. Thống kê theo Nhãn (Label)
Sự cân bằng giữa ảnh Thật (Real) và ảnh Giả (Fake):

| Nhãn | Số lượng ảnh | Tỷ lệ |
| :--- | :--- | :--- |
| **Fake (AI-Generated)** | 6,326 | 95.8% |
| **Real (Authentic)** | 276 | 4.2% |

> [!WARNING]
> Tập dữ liệu đang bị lệch (imbalance) khá lớn giữa ảnh Real và Fake. Điều này có thể ảnh hưởng đến khả năng nhận diện ảnh Real của mô hình nếu không sử dụng các kỹ thuật cân bằng dữ liệu hoặc Loss function phù hợp.

---

## 3. Chi tiết Nguồn dữ liệu (Source Tags)
Thống kê chi tiết các nguồn ảnh được sử dụng để tạo tập dữ liệu:

### Nhãn Fake (AI-Generated)
| Nguồn (Source Tag) | Số lượng | Mô tả |
| :--- | :--- | :--- |
| `benchmark_dalle2` | 400 | DALL-E 2 |
| `benchmark_dalle3` | 400 | DALL-E 3 |
| `benchmark_firefly` | 400 | Adobe Firefly |
| `benchmark_glide` | 400 | GLIDE |
| `benchmark_mjv5` | 400 | Midjourney v5 |
| `benchmark_mjv61` | 400 | Midjourney v6.1 |
| `benchmark_sd13` | 400 | Stable Diffusion v1.3 |
| `benchmark_sd14` | 400 | Stable Diffusion v1.4 |
| `benchmark_sd2` | 400 | Stable Diffusion v2 |
| `benchmark_sd3` | 400 | Stable Diffusion v3 |
| `benchmark_sdxl` | 400 | Stable Diffusion XL |
| `benchmark_flux` | 400 | Flux.1 |
| `benchmark_gigagan` | 400 | GigaGAN |
| `fake_genai` | 683 | Dữ liệu GenAI bổ sung |
| `fake_img` | 443 | Dữ liệu Fake ThaiANH |
| **Tổng Fake** | **6,326** | |

### Nhãn Real (Authentic)
| Nguồn (Source Tag) | Số lượng | Mô tả |
| :--- | :--- | :--- |
| `real_docs` | 276 | Ảnh tài liệu thật |
| **Tổng Real** | **276** | |

---

## 4. Nhận xét sơ bộ
1.  **Độ đa dạng của Fake:** Bạn có một tập ảnh Fake rất đa dạng từ nhiều Generator khác nhau (SD, Midjourney, DALL-E, Flux, v.v.), điều này giúp mô hình có khả năng tổng quát hóa tốt hơn đối với nhiều loại ảnh AI.
2.  **Hạn chế của Real:** Lượng ảnh Real (`276`) là khá ít so với Fake. Để mô hình đạt hiệu quả tốt nhất, bạn có thể cân nhắc bổ sung thêm ảnh tài liệu thật từ các nguồn khác trong tương lai.

---

## 5. Cấu hình Huấn luyện (Training Configuration)
Dưới đây là các siêu tham số (hyperparameters) đã được tối ưu để đảm bảo quá trình huấn luyện ổn định:

### Thông số cốt lõi
| Tham số | Giá trị | Ghi chú |
| :--- | :--- | :--- |
| **Model Type** | ViT (Vision Transformer) | Kiến trúc dựa trên bài báo CVPR 2025 |
| **Epochs** | 15 | Phù hợp với kích thước dữ liệu hiện tại |
| **Batch Size** | 16 | Đã tối ưu cho bộ nhớ GPU |
| **Base Learning Rate** | 1e-4 | Giúp mô hình hội tụ ổn định hơn |
| **Warmup Epochs** | 5 | Khởi động chậm để tránh vọt gradient đầu chu kỳ |
| **Layer Decay** | 0.8 | Giảm tốc độ học ở các tầng thấp (Fine-tuning) |
| **Clip Grad** | 1.0 | **Đã bật** để ngăn chặn lỗi mất ổn định (noisy loss) |

### Cấu hình Dữ liệu & Augmentation
*   **Input Patch Size:** 224x224 (Mô hình xử lý từng mảnh ảnh 224x224)
*   **Normalization:** `positive_0_1`
*   **Mixup:** 0.8
*   **Cutmix:** 1.0
*   **AMP (Mixed Precision):** Disabled (`O0`) để đảm bảo độ ổn định tối đa.

### Lệnh chạy (Command Line)
```bash
python -m spai train \
  --cfg configs/spai.yaml \
  --amp-opt-level O0 \
  --batch-size 16 \
  --output ./output/document_train \
  --tag document_mix \
  --data-path ./datasets/document_train_normalized/document_train_val.csv \
  --opt "DATA.NUM_WORKERS" "4" \
  --opt "DATA.VAL_BATCH_SIZE" "8" \
  --opt "MODEL.FEATURE_EXTRACTION_BATCH" "64"
```

---

## 6. Hướng dẫn tạo file CSV cho dữ liệu mới
Để bổ sung dữ liệu vào mô hình SPAI, bạn cần chuẩn bị một file CSV với các cột sau:

| Tên cột | Giá trị | Mô tả |
| :--- | :--- | :--- |
| **`image`** | `path/to/image.png` | Đường dẫn tương đối từ thư mục gốc dữ liệu tới file ảnh. |
| **`class`** | `0` hoặc `1` | **0**: Ảnh Thật (Real), **1**: Ảnh Giả (Fake). |
| **`split`** | `train`, `val`, `test` | Phân loại ảnh dùng để Huấn luyện, Xác thực hoặc Kiểm thử. |
| **`source_tag`** | `string` | Nhãn nguồn (ví dụ: `benchmark_sdxl`, `real_docs`). |

### Ví dụ nội dung file CSV:
```csv
image,class,split,source_tag
fake/image_001.png,1,train,benchmark_sdxl
real/doc_001.jpg,0,train,real_docs
```

**Lưu ý khi tạo file:**
1.  Đảm bảo cột `class` khớp với thực tế (0 cho Real, 1 cho Fake).
2.  Đường dẫn trong cột `image` phải chính xác so với thư mục bạn truyền vào tham số `--data-path`.
3.  Nên giữ tỷ lệ Train/Val khoảng 80/20 hoặc 90/10 để mô hình có đủ dữ liệu kiểm chứng.

### Mẹo: Lệnh tạo nhanh CSV từ thư mục (Bash)
### Quy trình tạo file CSV (Theo source code của dự án)
Để tạo file `document_train_val.csv` chuẩn như hiện tại, quy trình gồm 2 bước sử dụng các script trong thư mục `scripts/`:

#### Bước 1: Chuẩn hóa dữ liệu gốc
Sử dụng script `scripts/normalize_document_dataset.py`. Script này sẽ quét các thư mục ảnh gốc, đổi tên ảnh theo định dạng `{label}__{source_tag}__...` và tạo file `manifest.csv`.

*   **Lệnh chạy:** `python scripts/normalize_document_dataset.py`
*   **Kết quả:** Tạo ra thư mục `datasets/document_train_normalized/` chứa ảnh đã chuẩn hóa và file `manifest.csv`.

#### Bước 2: Phân chia tập Train/Val
Sử dụng script `scripts/create_document_train_val_csv.py`. Script này đọc `manifest.csv`, xáo trộn dữ liệu và chia tỷ lệ 80% cho Train, 20% cho Val cho từng nguồn dữ liệu (`source_tag`).

*   **Lệnh chạy:** `python scripts/create_document_train_val_csv.py`
*   **Kết quả:** Tạo ra file `document_train_val.csv` dùng để huấn luyện.

**Lưu ý:** Nếu bạn thêm nguồn dữ liệu mới, hãy cập nhật danh sách `groups` trong file `scripts/normalize_document_dataset.py` trước khi chạy lại quy trình.

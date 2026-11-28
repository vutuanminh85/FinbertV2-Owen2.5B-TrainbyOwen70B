# VN30 Financial News Scraper & Groq Distillation Pipeline

Bộ công cụ tự động hóa gồm 2 script Python phục vụ việc **thu thập tin tức tài chính - chứng khoán Việt Nam (rổ VN30)** và **chưng cất tri thức (Knowledge Distillation)** bằng mô hình lớn `llama-3.3-70b-versatile` thông qua Groq API, tạo ra tập dữ liệu chuẩn **ChatML** sẵn sàng cho quá trình Fine-tuning mô hình `Qwen2.5-3B-Instruct` (Unsloth / Ollama).

---

## 1. Cấu trúc thư mục dự án

```text
project/
├── 01_scrape_rss.py          # Bước 1: Cào tin tức từ RSS báo chí & Google News (VN30)
├── 02_distill_groq.py        # Bước 2: Dùng Groq API (70B) dán nhãn cảm xúc ra JSONL
├── README.md                 # Tài liệu hướng dẫn sử dụng
└── data/                     # Tự động tạo khi chạy script
    ├── raw_scraped.json      # Dữ liệu bài báo thô sau Bước 1 (~1.000 bài)
    ├── processed_links.txt   # Checkpoint lưu các bài đã dán nhãn thành công
    └── dataset_qwen.jsonl    # Dữ liệu chuẩn ChatML sẵn sàng đưa lên Google Colab
```

---

## 2. Yêu cầu hệ thống & Cài đặt

### Yêu cầu
* **Python:** Phiên bản `3.10` trở lên.
* **Groq API Key:** Đăng ký miễn phí hoặc dùng tài khoản tại [console.groq.com](https://console.groq.com).

### Cài đặt thư viện
Mở Terminal / PowerShell tại thư mục chứa mã nguồn và chạy lệnh:

```bash
pip install beautifulsoup4 openai tqdm
```

*(Khuyến nghị sử dụng môi trường ảo `venv` hoặc `conda` để tránh xung đột thư viện.)*

---

## 3. Hướng dẫn sử dụng từng bước

### Bước 1: Thu thập tin tức tài chính (`01_scrape_rss.py`)

Script này tự động cào tin từ các kênh RSS chính thống (**CafeF, VnEconomy, Vietstock**) kết hợp với **Google News RSS** theo 30 mã cổ phiếu thuộc rổ **VN30**, tự động làm sạch thẻ HTML, khử trùng lặp theo tiêu đề/đường dẫn và lưu lũy tiến.

**Cách chạy:**
```bash
python 01_scrape_rss.py
```

**Kết quả đầu ra:**
* File `data/raw_scraped.json` chứa danh sách các bài báo (mặc định mục tiêu `TARGET_ARTICLES = 1000`).
* Nếu bị ngắt mạng giữa chừng, bạn chỉ cần chạy lại lệnh trên; script sẽ tự đọc dữ liệu đã lưu và cào bổ sung tiếp cho đủ số lượng.

**Tùy chỉnh nhanh (nếu cần):**
Mở file `01_scrape_rss.py` và chỉnh các hằng số đầu file:
* `TARGET_ARTICLES`: Thay đổi số lượng bài báo mục tiêu (ví dụ: `500`, `1000`, `2000`).
* `RSS_FEEDS` / `VN30_TICKERS`: Thêm hoặc bớt nguồn tin và mã cổ phiếu mục tiêu.

---

### Bước 2: Dán nhãn cảm xúc tự động qua Groq API (`02_distill_groq.py`)

Script này đọc từng bài báo trong `data/raw_scraped.json`, gửi tiêu đề cùng đoạn tóm tắt lên Groq API (`llama-3.3-70b-versatile`) để phân tích cảm xúc, kiểm tra chặt chẽ định dạng 5 trường JSON và ghi lũy tiến từng dòng vào `data/dataset_qwen.jsonl`.

#### 2.1. Thiết lập biến môi trường `GROQ_API_KEY`

**Trên Windows PowerShell:**
```powershell
$env:GROQ_API_KEY="gsk_nhap_api_key_cua_ban_vao_day"
```

**Trên Windows Command Prompt (CMD):**
```cmd
set GROQ_API_KEY=gsk_nhap_api_key_cua_ban_vao_day
```

**Trên macOS / Linux:**
```bash
export GROQ_API_KEY="gsk_nhap_api_key_cua_ban_vao_day"
```

#### 2.2. Chạy script dán nhãn
```bash
python 02_distill_groq.py
```

**Cơ chế bảo vệ dữ liệu & chạy tiếp (Resume):**
* Mỗi bài báo sau khi dán nhãn hợp lệ sẽ được ghi ngay (`flush`) vào `data/dataset_qwen.jsonl` và đánh dấu vào `data/processed_links.txt`.
* Nếu hết hạn mức gọi API trong ngày hoặc tắt máy đột ngột, lần sau bạn chỉ cần thiết lập lại `GROQ_API_KEY` và chạy lại `python 02_distill_groq.py` — chương trình sẽ tự bỏ qua các bài đã xong và xử lý tiếp từ đúng vị trí đang dừng.

---

## 4. Cấu trúc dữ liệu đầu ra

### Đầu ra Bước 1 (`data/raw_scraped.json`)
```json
[
  {
    "source": "CafeF - Chứng khoán",
    "ticker_hint": "",
    "title": "FPT báo lãi trước thuế tăng trưởng 21% nhờ mảng AI và chuyển đổi số",
    "summary": "Doanh thu khối công nghệ thông tin nước ngoài đạt mức kỷ lục mới...",
    "link": "https://cafef.vn/...",
    "published": "Sat, 28 Nov 2026 09:30:00 +0700",
    "scraped_at": "2026-11-28T10:15:00"
  }
]
```

### Đầu ra Bước 2 (`data/dataset_qwen.jsonl`)
Mỗi dòng là một đối tượng ChatML chuẩn gồm 3 vai trò (`system`, `user`, `assistant`), trong đó phản hồi của `assistant` là chuỗi JSON hợp lệ gồm đúng 5 trường:

| Trường JSON | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `target_entity` | `string` | Mã cổ phiếu viết hoa (`FPT`, `VCB`, `HPG`...) hoặc `VN30` / `VN-Index` |
| `sentiment_score` | `float` | Điểm cảm xúc trong đoạn `[-1.0, 1.0]` |
| `classification` | `string` | Một trong 3 nhãn: `Positive`, `Negative`, `Neutral` |
| `confidence` | `float` | Độ tin cậy dự đoán trong đoạn `[0.0, 1.0]` |
| `reasoning_vi` | `string` | 1 câu giải thích ngắn gọn bằng tiếng Việt |

---

## 5. Xử lý các lỗi thường gặp (Troubleshooting)

1. **Lỗi `Thiếu biến môi trường GROQ_API_KEY`:**
   * Bạn chưa chạy lệnh gán biến môi trường ở cùng cửa sổ Terminal đang chạy Python. Lưu ý: biến môi trường gán bằng `$env:` chỉ có hiệu lực trong phiên PowerShell hiện tại.
2. **Lỗi `Rate Limit 429` liên tục:**
   * Script đã có sẵn cơ chế tự chờ (exponential backoff). Nếu vẫn bị chặn nhiều lần, hãy tăng giá trị `SLEEP_BETWEEN_CALLS` trong `02_distill_groq.py` từ `2.2` lên `3.5` giây.
3. **Lỗi không truy cập được model `llama-3.3-70b-versatile` (403 / 404 Model Not Found):**
   * Một số gói tài khoản Groq có thể thay đổi danh sách model khả dụng. Bạn có thể kiểm tra danh sách model hiện hỗ trợ trên tài khoản của mình tại `https://api.groq.com/openai/v1/models` rồi cập nhật lại tên vào dòng `GROQ_MODEL = "..."` trong `02_distill_groq.py`.
4. **Muốn chạy dán nhãn lại từ đầu:**
   * Xóa hai file `data/dataset_qwen.jsonl` và `data/processed_links.txt` rồi chạy lại `python 02_distill_groq.py`.

---

## 6. Bước tiếp theo: Fine-tuning trên Google Colab

Sau khi hoàn tất Bước 2 và có file `data/dataset_qwen.jsonl`:
1. Tải `dataset_qwen.jsonl` lên Google Drive (ví dụ: `MyDrive/FineTune_Qwen/dataset_qwen.jsonl`).
2. Mở Google Colab với GPU **T4** và chạy notebook fine-tuning `Qwen2.5-3B-Instruct` bằng **Unsloth**.
3. **Lưu ý quan trọng:** Giữ nguyên nội dung `SYSTEM_PROMPT` giữa `02_distill_groq.py`, bước kiểm thử trên Colab và file `Modelfile` khi triển khai bằng Ollama để mô hình xuất JSON ổn định nhất.
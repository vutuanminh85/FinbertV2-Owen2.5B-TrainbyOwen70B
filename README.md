# Building AI-Powered Financial Sentiment Analysis with Hugging Face & FinBERT

Hệ thống phân tích cảm xúc tin tức tài chính và cổ phiếu theo thời gian thực (Real-time Financial Sentiment Analysis), được xây dựng chuẩn xác theo kiến trúc hệ thống 3 tầng từ bài báo kỹ thuật **Eqra AI** (`Topic 1 - SLM.pdf`) của tác giả **Mohamed Hendawy**.

Hệ thống sử dụng mô hình chuyên biệt **[ProsusAI/finBERT](https://github.com/ProsusAI/finBERT)** (110 triệu tham số) được tinh chỉnh trên tập dữ liệu *Financial PhraseBank*, nạp trực tiếp vào GPU **NVIDIA GeForce RTX 3050 Laptop** (`cuda:0`).

---

## 1. Kiến Trúc Luồng Hoạt Động (Theo Đúng Sơ Đồ Bài Báo)

### A. Sequence Diagram: Stock Sentiment Request (Section 3 của bài báo)
```text
Sequence Diagram Flow:
1. User -> Mobile App: Mở thông tin chi tiết mã cổ phiếu (Open stock details)
2. Mobile App -> Backend API: Gửi request 'GET sentiment?symbol=COMI'
3. Backend API -> EODHD: Cào tin tức doanh nghiệp (Fetch micro news)
4. EODHD --> Backend API: Trả về danh sách tiêu đề tin (Headlines)
5. Backend API -> BBC RSS: Cào tin tức kinh tế vĩ mô (Fetch macro news)
6. BBC RSS --> Backend API: Trả về danh sách tiêu đề vĩ mô (Headlines)
7. Backend API: Gộp và lọc khử trùng lặp (Merge and dedupe Jaccard similarity, lấy top 10-15)
8. Backend API -> Hugging Face / FinBERT: Đưa vào FinBERT GPU với top_k: 3 và softmax
9. Hugging Face / FinBERT --> Backend API: Trả về xác suất Softmax cho từng tiêu đề
10. Backend API: Tính toán phân bổ xác suất Bullish %, Bearish %, Neutral % & điểm Gauge (0-100)
11. Backend API --> Mobile App: Trả về kết quả JSON chuẩn REST API
12. Mobile App --> User: Hiển thị đồng hồ cảm xúc (Render SentimentGauge)
```

### B. News Aggregation Flowchart (Section 4 của bài báo)
- **Micro News (Doanh nghiệp):** Gọi `EODHD API` $\rightarrow$ nếu lỗi/không có tin: Fallback sang `Google News RSS` $\rightarrow$ Fallback sang `Curated Wire`.
- **Macro News (Vĩ mô):** Gọi `EODHD Egypt` $\rightarrow$ nếu lỗi: Gọi `BBC RSS` (`feeds.bbci.co.uk/news/business/rss.xml`) $\rightarrow$ Fallback sang `Google News Economy` $\rightarrow$ Fallback sang `Market Vitals Feed`.
- **Merge & Deduplicate:** Dùng thuật toán Jaccard word-overlap (ngưỡng 0.65) để loại bỏ các tin trùng lặp nội dung, lấy top 10–15 tin đại diện nhất.

### C. FinBERT Inference & Softmax Normalization (Section 5 của bài báo)
- **Tham số `top_k: 3`:** Trả về đầy đủ xác suất của cả 3 nhãn: `positive`, `negative`, `neutral`.
- **Hàm `function_to_apply: "softmax"`:** Chuẩn hóa logits sao cho tổng xác suất cả 3 nhãn luôn bằng chính xác $1.0$ ($100\%$):
  $$P(\text{positive}) + P(\text{negative}) + P(\text{neutral}) = 1.0$$
  Tránh hiện tượng sai lệch khi cả Bullish và Bearish đều đồng thời quá cao.

### D. Portfolio Sentiment: Aggregating Multiple Symbols (Section 6 của bài báo)
- Đánh giá danh mục đầu tư (tối đa 5 mã: ví dụ ca nghiên cứu `COMI, ETEL, FWRY` hoặc `AAPL, NVDA, TSLA`).
- Thu thập **4 tin vĩ mô (Macro items)** kết hợp với **1–2 tin tức doanh nghiệp cho mỗi mã nắm giữ**, sau đó chạy đồng loạt qua FinBERT để đo lường sức khỏe toàn danh mục.

---

## 2. Hướng Dẫn Khởi Chạy

### A. Giao Diện Web Dashboard (Streamlit)
```powershell
.\venv\Scripts\streamlit.exe run app_dashboard.py
```
> Trình duyệt sẽ mở tại `http://localhost:8501`.
> - **Tab 1 - Single Stock Sentiment Flow:** Chọn mã cổ phiếu (sàn Ai Cập EGX: `COMI`, `ETEL`, `FWRY` hoặc Mỹ: `AAPL`, `NVDA`, `TSLA`), theo dõi trực tiếp từng bước thực thi của Sequence Diagram và xem đồng hồ SentimentGauge (0–100).
> - **Tab 2 - Portfolio Sentiment Aggregation:** Đánh giá danh mục đa mã theo Section 6 của bài báo.
> - **Tab 3 - System Architecture & Sequence Diagram:** Xem tài liệu đặc tả sơ đồ chi tiết.
> - **Tab 4 - Custom Financial Text Tester:** Kiểm tra dự đoán FinBERT trên các câu tài chính tùy ý.

---

### B. Chạy Demo Toàn Bộ Pipeline Qua Dòng Lệnh (Console)
```powershell
.\venv\Scripts\python.exe run_pipeline_demo.py
```

---

### C. Khởi Động Backend REST API (FastAPI)
```powershell
.\venv\Scripts\python.exe api_server.py
```
* **Tài liệu Swagger UI tương tác:** `http://localhost:8000/docs`
* **Endpoint chuẩn theo Sequence Diagram:** `GET /sentiment?symbol=COMI` hoặc `GET /api/v1/sentiment/stock?symbol=COMI`
* **Endpoint đánh giá danh mục:** `POST /api/v1/sentiment/portfolio`

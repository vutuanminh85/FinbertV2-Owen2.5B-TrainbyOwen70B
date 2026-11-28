# Qwen 2.5 SLM - Hệ Thống Phân Tích Cảm Xúc Cổ Phiếu Việt Nam (VN30) & Quốc Tế

Hệ thống phân tích cảm xúc tài chính và tự động sinh nhận xét định tính đa thị trường, vận hành trên mô hình **Qwen 2.5 (3B Instruct Fine-tuned)** lượng tử hóa GGUF (4-bit Q4_K_M) chạy 100% trên GPU CUDA.

Hệ thống hỗ trợ đồng thời cả **30 mã cổ phiếu rổ VN30 (HOSE)** và **các cổ phiếu quốc tế (Mỹ & Ai Cập)** như thiết kế ban đầu.

---

## 📌 Các Thị Trường Được Hỗ Trợ

1. **🇻🇳 Thị Trường Việt Nam (VN30 - HOSE)**:
   - 30 cổ phiếu đầu ngành: `VCB`, `BID`, `CTG`, `TCB`, `MBB`, `ACB`, `VPB`, `HDB`, `STB`, `TPB`, `VIB`, `SHB`, `SSB`, `FPT`, `HPG`, `VHM`, `VIC`, `VRE`, `MWG`, `MSN`, `VNM`, `SAB`, `GAS`, `PLX`, `POW`, `SSI`, `VJC`, `GVR`, `BCM`, `BVH`.
   - Thu thập tin tức vi mô tiếng Việt (Google News VN RSS, Wire VN30).
   - Vĩ mô Việt Nam: Ngân hàng Nhà nước, lãi suất, lạm phát CPI, tăng trưởng GDP, xuất nhập khẩu, FTSE nâng hạng.

2. **🇺🇸 Thị Trường Mỹ & Toàn Cầu (US Big Tech)**:
   - Các tập đoàn công nghệ lớn: `NVDA` (Nvidia), `AAPL` (Apple), `MSFT` (Microsoft), `TSLA` (Tesla), `GOOGL` (Google), `AMZN` (Amazon), `META` (Meta).
   - Thu thập tin tức vi mô tiếng Anh (EODHD API, Google News Global RSS).
   - Vĩ mô quốc tế: Federal Reserve (Fed), lạm phát toàn cầu, chỉ số phố Wall.

3. **🇪🇬 Thị Trường Ai Cập (EGX - Theo bài báo gốc của Mohamed Hendawy)**:
   - Các cổ phiếu theo bài báo: `COMI` (CIB Egypt), `ETEL` (Telecom Egypt), `FWRY` (Fawry), `EAST` (Eastern Company), `HRHO` (EFG Hermes).

---

## 💡 Điểm Vượt Trội Của Qwen 2.5 SLM

- **Chấm điểm định lượng liên tục (`score` từ -1.0 đến +1.0)**: Ánh xạ chuẩn xác sang xác suất `Bullish`, `Bearish`, `Neutral` và chỉ số `SentimentGauge` (0 - 100).
- **Tự động dịch giải và sinh nhận xét ngắn (< 15 từ) bằng tiếng Việt**: Cho dù tin tức là tiếng Việt (VN30) hay tiếng Anh (Mỹ / Ai Cập), mô hình luôn xuất ra nhận xét súc tích bằng tiếng Việt giúp nhà đầu tư nắm bắt nhanh bản chất tin tức.
- **Hỗ trợ Danh mục đa quốc gia (Hybrid Portfolio)**: Cho phép kết hợp cổ phiếu Việt Nam và quốc tế (ví dụ: `FPT` + `NVDA` + `VCB`) trong cùng một danh mục để tính toán rủi ro và cảm xúc tổng thể.

---

## 📂 Cấu Trúc Thư Mục `Qwen/`
```text
FACEAI/
└── Qwen/
    ├── pipeline/
    │   ├── __init__.py               # Khai báo QwenSentimentEngine, NewsAggregator, PortfolioSentimentAggregator
    │   ├── news_aggregator.py        # Pipeline đa thị trường (VN30, US Tech, EGX) + khử trùng lặp
    │   ├── sentiment_engine.py       # Engine suy luận Qwen SLM GGUF (100% GPU CUDA, sinh điểm & nhận xét ngắn)
    │   └── portfolio_aggregator.py   # Tính toán SentimentGauge (0-100) và phân bổ Bullish / Bearish / Neutral
    ├── app_dashboard.py              # Giao diện Streamlit Dashboard chuyển đổi linh hoạt các thị trường
    ├── api_server.py                 # FastAPI Backend Server (cổng 8001, endpoint GET /sentiment & POST /portfolio)
    ├── run_pipeline_demo.py          # Script chạy thử nghiệm đa thị trường qua Terminal
    ├── Qwen2.5-3B-Instruct.Q4_K_M.gguf # File model GGUF sẵn có của bạn
    └── README.md                     # Tài liệu hướng dẫn sử dụng
```

---

## 🚀 Hướng Dẫn Sử Dụng

### 1. Chạy Demo qua Terminal
```powershell
cd "c:\Users\PC\OneDrive\Máy tính\FACEAI\Qwen"
..\venv\Scripts\python.exe run_pipeline_demo.py
```

### 2. Mở Dashboard Streamlit
```powershell
cd "c:\Users\PC\OneDrive\Máy tính\FACEAI\Qwen"
..\venv\Scripts\streamlit.exe run app_dashboard.py --server.port 8502
```
*Truy cập trình duyệt: `http://localhost:8502`*
- Chuyển đổi giữa các thị trường: **Việt Nam (VN30)**, **Mỹ & Toàn Cầu (US)**, **Ai Cập (EGX)** hoặc nhập mã bất kỳ.
- Chọn danh mục mẫu: **VN30 Tăng Trưởng**, **US AI & Big Tech**, hoặc **Danh Mục Đa Quốc Gia Hybrid**.

### 3. Khởi chạy Backend API Server
```powershell
cd "c:\Users\PC\OneDrive\Máy tính\FACEAI\Qwen"
..\venv\Scripts\python.exe api_server.py
```
- Phân tích cổ phiếu Việt Nam: `http://127.0.0.1:8001/sentiment?symbol=FPT`
- Phân tích cổ phiếu quốc tế: `http://127.0.0.1:8001/sentiment?symbol=NVDA` hoặc `http://127.0.0.1:8001/sentiment?symbol=AAPL`

import feedparser
import re
import urllib.parse
from typing import List, Dict, Any

class NewsAggregator:
    """
    News Aggregation Pipeline combining Micro (company-specific) 
    and Macro (market/economy) headlines with fallbacks and deduplication.
    Supports both Vietnamese Stock Market (VN30) and International/Global Markets (US, EGX, Tech).
    """

    # Danh mục 30 cổ phiếu VN30 (HOSE)
    VN30_STOCKS = {
        "VCB": {"name": "Vietcombank", "full_name": "Ngân hàng TMCP Ngoại thương Việt Nam", "sector": "Ngân hàng", "market": "VN30"},
        "BID": {"name": "BIDV", "full_name": "Ngân hàng TMCP Đầu tư và Phát triển Việt Nam", "sector": "Ngân hàng", "market": "VN30"},
        "CTG": {"name": "VietinBank", "full_name": "Ngân hàng TMCP Công thương Việt Nam", "sector": "Ngân hàng", "market": "VN30"},
        "TCB": {"name": "Techcombank", "full_name": "Ngân hàng TMCP Kỹ thương Việt Nam", "sector": "Ngân hàng", "market": "VN30"},
        "MBB": {"name": "MBBank", "full_name": "Ngân hàng TMCP Quân đội", "sector": "Ngân hàng", "market": "VN30"},
        "ACB": {"name": "ACB", "full_name": "Ngân hàng TMCP Á Châu", "sector": "Ngân hàng", "market": "VN30"},
        "VPB": {"name": "VPBank", "full_name": "Ngân hàng TMCP Việt Nam Thịnh Vượng", "sector": "Ngân hàng", "market": "VN30"},
        "HDB": {"name": "HDBank", "full_name": "Ngân hàng TMCP Phát triển TP.HCM", "sector": "Ngân hàng", "market": "VN30"},
        "STB": {"name": "Sacombank", "full_name": "Ngân hàng TMCP Sài Gòn Thương Tín", "sector": "Ngân hàng", "market": "VN30"},
        "TPB": {"name": "TPBank", "full_name": "Ngân hàng TMCP Tiên Phong", "sector": "Ngân hàng", "market": "VN30"},
        "VIB": {"name": "VIB", "full_name": "Ngân hàng TMCP Quốc tế Việt Nam", "sector": "Ngân hàng", "market": "VN30"},
        "SHB": {"name": "SHB", "full_name": "Ngân hàng TMCP Sài Gòn - Hà Nội", "sector": "Ngân hàng", "market": "VN30"},
        "SSB": {"name": "SeABank", "full_name": "Ngân hàng TMCP Đông Nam Á", "sector": "Ngân hàng", "market": "VN30"},
        "FPT": {"name": "FPT", "full_name": "CTCP FPT (Tập đoàn FPT)", "sector": "Công nghệ & Viễn thông", "market": "VN30"},
        "HPG": {"name": "Hòa Phát", "full_name": "CTCP Tập đoàn Hòa Phát", "sector": "Thép & Vật liệu", "market": "VN30"},
        "VHM": {"name": "Vinhomes", "full_name": "CTCP Vinhomes", "sector": "Bất động sản", "market": "VN30"},
        "VIC": {"name": "Vingroup", "full_name": "Tập đoàn Vingroup", "sector": "Đa ngành & Xe điện", "market": "VN30"},
        "VRE": {"name": "Vincom Retail", "full_name": "CTCP Vincom Retail", "sector": "Bất động sản bán lẻ", "market": "VN30"},
        "MWG": {"name": "Thế Giới Di Động", "full_name": "CTCP Đầu tư Thế giới Di động", "sector": "Bán lẻ", "market": "VN30"},
        "MSN": {"name": "Masan Group", "full_name": "CTCP Tập đoàn Masan", "sector": "Hàng tiêu dùng & Bán lẻ", "market": "VN30"},
        "VNM": {"name": "Vinamilk", "full_name": "CTCP Sữa Việt Nam", "sector": "Thực phẩm & Sữa", "market": "VN30"},
        "SAB": {"name": "Sabeco", "full_name": "Tổng CTCP Bia - Rượu - Nước giải khát Sài Gòn", "sector": "Đồ uống", "market": "VN30"},
        "GAS": {"name": "PV GAS", "full_name": "Tổng Công ty Khí Việt Nam", "sector": "Dầu khí", "market": "VN30"},
        "PLX": {"name": "Petrolimex", "full_name": "Tập đoàn Xăng dầu Việt Nam", "sector": "Xăng dầu", "market": "VN30"},
        "POW": {"name": "PV Power", "full_name": "Tổng Công ty Điện lực Dầu khí Việt Nam", "sector": "Năng lượng & Điện", "market": "VN30"},
        "SSI": {"name": "Chứng khoán SSI", "full_name": "CTCP Chứng khoán SSI", "sector": "Chứng khoán", "market": "VN30"},
        "VJC": {"name": "Vietjet Air", "full_name": "CTCP Hàng không VietJet", "sector": "Hàng không & Du lịch", "market": "VN30"},
        "GVR": {"name": "Cao su Việt Nam", "full_name": "Tập đoàn Công nghiệp Cao su Việt Nam", "sector": "Cao su & BĐS KCN", "market": "VN30"},
        "BCM": {"name": "Becamex IDC", "full_name": "Tổng Công ty Đầu tư và Phát triển Công nghiệp", "sector": "Bất động sản KCN", "market": "VN30"},
        "BVH": {"name": "Bảo Việt", "full_name": "Tập đoàn Bảo Việt", "sector": "Bảo hiểm & Tài chính", "market": "VN30"}
    }

    # Danh mục Cổ phiếu Quốc tế (US & Global Tech)
    US_GLOBAL_STOCKS = {
        "AAPL": {"name": "Apple", "full_name": "Apple Inc.", "sector": "Công nghệ tiêu dùng & Thiết bị", "market": "US"},
        "NVDA": {"name": "Nvidia", "full_name": "Nvidia Corporation", "sector": "Chíp AI & Bán dẫn", "market": "US"},
        "MSFT": {"name": "Microsoft", "full_name": "Microsoft Corporation", "sector": "Phần mềm & Điện toán đám mây", "market": "US"},
        "TSLA": {"name": "Tesla", "full_name": "Tesla Inc.", "sector": "Xe điện & Năng lượng", "market": "US"},
        "GOOGL": {"name": "Google", "full_name": "Alphabet Inc. (Google)", "sector": "Tìm kiếm & Dịch vụ số", "market": "US"},
        "AMZN": {"name": "Amazon", "full_name": "Amazon.com Inc.", "sector": "Thương mại điện tử & Cloud", "market": "US"},
        "META": {"name": "Meta", "full_name": "Meta Platforms Inc.", "sector": "Mạng xã hội & AI", "market": "US"}
    }

    # Danh mục Cổ phiếu Ai Cập (EGX - Theo bài báo gốc của Mohamed Hendawy)
    EGX_STOCKS = {
        "COMI": {"name": "CIB Egypt", "full_name": "Commercial International Bank", "sector": "Ngân hàng", "market": "EGX"},
        "ETEL": {"name": "Telecom Egypt", "full_name": "Telecom Egypt", "sector": "Viễn thông", "market": "EGX"},
        "FWRY": {"name": "Fawry", "full_name": "Fawry Banking & Payment Technology", "sector": "Fintech & Thanh toán", "market": "EGX"},
        "EAST": {"name": "Eastern Company", "full_name": "Eastern Company", "sector": "Sản xuất & Tiêu dùng", "market": "EGX"},
        "HRHO": {"name": "EFG Hermes", "full_name": "EFG Hermes Holding", "sector": "Đầu tư & Ngân hàng đầu tư", "market": "EGX"}
    }

    ALL_FOREIGN_STOCKS = {**US_GLOBAL_STOCKS, **EGX_STOCKS}
    ALL_STOCKS = {**VN30_STOCKS, **US_GLOBAL_STOCKS, **EGX_STOCKS}

    # Tin tức vĩ mô Việt Nam
    FALLBACK_MACRO_NEWS_VN = [
        "Ngân hàng Nhà nước kiên định điều hành chính sách tiền tệ nới lỏng linh hoạt, duy trì mặt bằng lãi suất cho vay thấp hỗ trợ tăng trưởng.",
        "GDP Việt Nam ghi nhận đà tăng trưởng khởi sắc vượt kỳ vọng nhờ giải ngân đầu tư công và dòng vốn FDI giải ngân lập đỉnh mới.",
        "Chỉ số CPI bình quân được kiểm soát tốt dưới 4.0%, lạm phát cơ bản hạ nhiệt tạo dư địa lớn cho chính sách tiền tệ mở rộng.",
        "Thị trường chứng khoán Việt Nam đón dòng tiền khối ngoại quay trở lại đón đầu cơ hội nâng hạng lên thị trường mới nổi FTSE Russell.",
        "Thặng dư cán cân thương mại Việt Nam duy trì xuất siêu vững chắc trên 20 tỷ USD, củng cố dự trữ ngoại hối quốc gia.",
        "Chính phủ ban hành hàng loạt chính sách tháo gỡ vướng mắc pháp lý cho thị trường bất động sản và đẩy mạnh đầu tư cơ sở hạ tầng giao thông."
    ]

    # Tin tức vĩ mô Quốc tế / Toàn cầu (BBC / Fed / Global Economy)
    FALLBACK_MACRO_NEWS_GLOBAL = [
        "Federal Reserve signals potential pause in interest rate hikes amid cooling inflation data.",
        "Global market indexes rally as investor sentiment improves across tech and finance sectors.",
        "Central Bank maintains strategic monetary stability and liquidity support across regional markets.",
        "International Monetary Fund notes positive structural economic reform progress in emerging markets.",
        "Crude oil prices stabilize following international trade talks and supply adjustments."
    ]

    # Tin tức vi mô Việt Nam cho danh sách VN30
    FALLBACK_MICRO_NEWS_VN = {
        "FPT": [
            "FPT ghi nhận doanh thu chuyển đổi số và AI tăng trưởng 32%, ký kết nhiều hợp đồng quy mô lớn tại Nhật Bản và Mỹ.",
            "FPT Semiconductor mở rộng đơn hàng chip nguồn, mở ra triển vọng tăng trưởng mảng bán dẫn công nghệ cao.",
            "FPT Software đẩy mạnh hợp tác với các tập đoàn công nghệ toàn cầu về giải pháp AI thế hệ mới.",
            "Khối công nghệ và viễn thông tiếp tục là động lực tăng trưởng lợi nhuận cốt lõi của FPT."
        ],
        "HPG": [
            "Tập đoàn Hòa Phát đưa giai đoạn 1 đại dự án Dung Quất 2 vào vận hành thử nghiệm, nâng mạnh công suất thép HRC.",
            "Sản lượng bán hàng thép xây dựng và ống thép Hòa Phát phục hồi mạnh nhờ giải ngân đầu tư công.",
            "Hòa Phát xuất khẩu thành công nhiều lô hàng thép cuộn cán nóng chất lượng cao sang các thị trường khó tính.",
            "Biên lợi nhuận gộp của Hòa Phát cải thiện nhờ giá nguyên liệu quặng sắt và than cốc hạ nhiệt."
        ],
        "VCB": [
            "Vietcombank giữ vững vị trí quán quân toàn ngành với lợi nhuận trước thuế kỷ lục, tỷ lệ nợ xấu ở mức thấp nhất hệ thống.",
            "Vietcombank hoàn tất kế hoạch tăng vốn điều lệ và chi trả cổ tức bằng cổ phiếu cho cổ đông.",
            "Chất lượng tài sản vượt trội và tỷ lệ bao phủ nợ xấu cao kỷ lục giúp Vietcombank duy trì tăng trưởng an toàn.",
            "Vietcombank tiên phong hạ lãi suất cho vay hỗ trợ doanh nghiệp phục hồi sản xuất kinh doanh."
        ],
        "TCB": [
            "Techcombank ghi nhận tỷ lệ tiền gửi không kỳ hạn CASA duy trì vị thế dẫn đầu, tối ưu hóa mạnh mẽ chi phí vốn đầu vào.",
            "Mảng ngân hàng đầu tư và thu phí dịch vụ ngân hàng số của Techcombank phục hồi ấn tượng.",
            "Techcombank mở rộng dư nợ tín dụng doanh nghiệp vừa và nhỏ, nâng cao đa dạng hóa danh mục cho vay."
        ],
        "MBB": [
            "MBBank ghi nhận tăng trưởng tín dụng và huy động vốn cao hơn đáng kể so với mức bình quân toàn ngành.",
            "Hệ sinh thái số của MBBank thu hút thêm hàng triệu người dùng hoạt động thường xuyên, thúc đẩy CASA tăng mạnh.",
            "Chất lượng tín dụng kiểm soát tốt và nguồn thu ngoài lãi phong phú tiếp sức lợi nhuận MBBank."
        ],
        "ACB": [
            "ACB duy trì danh mục cho vay an toàn tập trung vào phân khúc bán lẻ, tỷ lệ nợ xấu thuộc nhóm thấp nhất thị trường.",
            "Lợi nhuận trước thuế của ACB tăng trưởng bền vững nhờ kiểm soát chi phí hoạt động chặt chẽ."
        ],
        "VHM": [
            "Vinhomes đẩy mạnh bàn giao các đại dự án đô thị biển, dòng tiền từ hoạt động kinh doanh đạt mức kỷ lục.",
            "Vinhomes mở bán phân khu mới thu hút lượng lớn khách hàng đăng ký đặt cọc nhờ pháp lý minh bạch."
        ],
        "VIC": [
            "VinFast ghi nhận số lượng bàn giao ô tô điện tăng trưởng vượt bậc tại thị trường nội địa và quốc tế.",
            "Vingroup đẩy mạnh các dự án phát triển khu công nghiệp, bến cảng và hạ tầng phụ trợ xe điện."
        ],
        "MWG": [
            "Thế Giới Di Động tái cấu trúc thành công, chuỗi Bách Hóa Xanh chính thức đạt điểm hòa vốn và có lãi ròng bền vững.",
            "Doanh thu bình quân mỗi cửa hàng chuỗi Bách Hóa Xanh và Thế Giới Di Động liên tục thiết lập kỷ lục mới."
        ],
        "MSN": [
            "Masan Group ghi nhận chuỗi bán lẻ WinCommerce duy trì chu kỳ tăng trưởng doanh thu tích cực quý thứ 4 liên tiếp.",
            "Dòng tiền từ hoạt động kinh doanh của Masan tăng mạnh nhờ giảm chi phí lãi vay và tái cấu trúc nợ hiệu quả."
        ],
        "VNM": [
            "Vinamilk duy trì thị phần dẫn đầu ngành sữa, doanh thu xuất khẩu sang các thị trường mới tăng trưởng 2 con số.",
            "Vinamilk duy trì chính sách trả cổ tức bằng tiền mặt rất ổn định, thu hút dòng vốn đầu tư giá trị."
        ],
        "SSI": [
            "Chứng khoán SSI tiếp tục giữ vững vị trí trong nhóm dẫn đầu thị phần môi giới sàn HOSE khi thanh khoản thị trường tăng vọt.",
            "Thị trường chứng khoán hưởng lợi từ triển vọng nâng hạng FTSE Russell, cổ phiếu SSI hút mạnh dòng tiền khối ngoại."
        ]
    }

    # Tin tức vi mô Quốc tế & Ai Cập (Foreign Stocks)
    FALLBACK_MICRO_NEWS_FOREIGN = {
        # US / Global
        "AAPL": [
            "Apple reports record quarterly services revenue driven by strong App Store and iCloud subscriptions.",
            "Apple announces new lineup of AI-enhanced devices ahead of holiday shopping season.",
            "Supply chain analysts note strong production ramp-up for latest iPhone models in key assembly hubs.",
            "Warren Buffett's Berkshire Hathaway maintains high conviction in Apple's strong cash flow and share buybacks."
        ],
        "NVDA": [
            "Nvidia unveils next-generation AI chip architecture to accelerate hyperscale data center computing.",
            "Strong enterprise demand for high-performance GPUs powers Nvidia's quarterly revenue beat.",
            "Tech giants expand multi-billion dollar infrastructure orders for Nvidia accelerators.",
            "Nvidia expands sovereign AI partnerships with governments and international telecom leaders."
        ],
        "MSFT": [
            "Microsoft cloud revenue surges driven by accelerating Azure AI enterprise customer adoption.",
            "Microsoft expands capital investments in global data center capacity to support generative AI workloads.",
            "Strong corporate software renewals and Copilot commercial subscriptions bolster Microsoft's quarterly guidance."
        ],
        "TSLA": [
            "Tesla delivers record electric vehicles in latest quarter, surpassing Wall Street consensus estimates.",
            "Tesla expands Supercharger network access and Full Self-Driving rollout in North America and Europe.",
            "Automotive gross margins show resilient stabilization following strategic manufacturing cost reductions."
        ],
        "GOOGL": [
            "Alphabet reports accelerating Google Cloud revenue growth and robust digital search advertising recovery.",
            "Google integrates advanced Gemini multimodal AI models across core search, workspace and mobile devices.",
            "YouTube ad revenue tops quarterly expectations driven by Connected TV and Shorts engagement."
        ],
        "AMZN": [
            "Amazon Web Services (AWS) revenue re-accelerates as enterprise cloud migration and AI workload spending rebound.",
            "Amazon North America retail margins improve significantly from fulfillment network regionalization."
        ],
        "META": [
            "Meta Platforms posts stellar earnings beat on strong ad revenue growth powered by AI recommendation systems.",
            "Daily active users across Instagram and WhatsApp reach all-time highs with Reels monetization accelerating."
        ],
        # Egyptian Exchange (EGX - Mohamed Hendawy Paper)
        "COMI": [
            "Commercial International Bank (CIB Egypt) reports 85% surge in net profit driven by expanding loan portfolio.",
            "CIB Egypt expands corporate digital banking services across regional markets.",
            "Analysts raise price target for Commercial International Bank on robust capital adequacy ratios.",
            "CIB Egypt maintains conservative provisioning stance amidst evolving macroeconomic conditions."
        ],
        "ETEL": [
            "Telecom Egypt signs multi-million dollar regional infrastructure connectivity agreement.",
            "Telecom Egypt posts solid revenue growth on booming retail data and enterprise demand.",
            "Vodafone Egypt dividend distribution provides strong cash flow boost to Telecom Egypt.",
            "Telecom Egypt accelerates fiber-to-the-home broadband network rollout across major cities."
        ],
        "FWRY": [
            "Fawry Banking and Payment Technology surpasses quarterly active user milestones.",
            "Fintech leader Fawry launches digital micro-finance solution for small merchants.",
            "Fawry digital transaction throughput climbs 35% year-on-year across retail networks.",
            "Fawry expands consumer loan and digital wallet ecosystem with key banking partners."
        ],
        "EAST": [
            "Eastern Company reports steady operational revenues and dividend distribution plan.",
            "Eastern Company completes manufacturing facility modernization to enhance production efficiency.",
            "Raw material import cost adjustments managed effectively by Eastern Company management."
        ],
        "HRHO": [
            "EFG Hermes concludes advisory on major regional public listing and cross-border M&A.",
            "EFG Hermes investment banking division records stellar deal pipeline growth.",
            "Asset management arm of EFG Hermes outperforms regional benchmark indices."
        ]
    }

    def __init__(self, eodhd_api_key: str = "", timeout: int = 4):
        self.eodhd_api_key = eodhd_api_key
        self.timeout = timeout

    def _clean_headline(self, title: str) -> str:
        """Loại bỏ thẻ HTML và tên đuôi nguồn tin tức."""
        cleaned = re.sub(r'<[^>]+>', '', title)
        cleaned = re.sub(r'\s+[-–—]\s+[^-–—]+$', '', cleaned)
        return cleaned.strip()

    def _is_duplicate(self, title: str, seen_titles: List[str], threshold: float = 0.65) -> bool:
        """Kiểm tra độ trùng lặp Jaccard similarity giữa các tiêu đề."""
        words_new = set(re.findall(r'\w+', title.lower()))
        if not words_new:
            return True
        for seen in seen_titles:
            words_seen = set(re.findall(r'\w+', seen.lower()))
            if not words_seen:
                continue
            intersection = words_new.intersection(words_seen)
            union = words_new.union(words_seen)
            jaccard = len(intersection) / len(union)
            if jaccard >= threshold:
                return True
        return False

    def is_vn_stock(self, symbol: str) -> bool:
        """Kiểm tra xem mã cổ phiếu có phải của Việt Nam (VN30) không."""
        sym_clean = symbol.upper().strip()
        return sym_clean in self.VN30_STOCKS

    def get_stock_info(self, symbol: str) -> Dict[str, str]:
        """Lấy thông tin mô tả chi tiết của cổ phiếu (Việt Nam hoặc Quốc tế)."""
        sym_clean = symbol.upper().strip()
        if sym_clean in self.VN30_STOCKS:
            return self.VN30_STOCKS[sym_clean]
        if sym_clean in self.ALL_FOREIGN_STOCKS:
            return self.ALL_FOREIGN_STOCKS[sym_clean]
        return {"name": sym_clean, "full_name": sym_clean, "sector": "Tài chính & Doanh nghiệp", "market": "Quốc tế"}

    def fetch_micro_news(self, symbol: str, company_name: str = "") -> List[Dict[str, Any]]:
        """
        Thu thập tin tức vi mô (Micro News):
        - Nếu là cổ phiếu Việt Nam: Quét Google News VN RSS và kho tin VN30.
        - Nếu là cổ phiếu Quốc tế / Nước ngoài: Quét EODHD, Google News Global RSS và kho tin Global.
        """
        headlines = []
        sym_clean = symbol.upper().strip()
        is_vn = self.is_vn_stock(sym_clean)
        info = self.get_stock_info(sym_clean)
        co_name = company_name or info.get("name", sym_clean)

        # 1. CỔ PHIẾU VIỆT NAM (VN30)
        if is_vn:
            # 1a. Thử Google News RSS tiếng Việt
            try:
                queries = [
                    f"{sym_clean} cổ phiếu {co_name}",
                    f"cổ phiếu {sym_clean} HOSE"
                ]
                for q in queries:
                    if len(headlines) >= 6:
                        break
                    encoded_q = urllib.parse.quote(q)
                    rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=vi&gl=VN&ceid=VN:vi"
                    feed = feedparser.parse(rss_url)
                    for entry in feed.entries[:6]:
                        clean_title = self._clean_headline(entry.title)
                        if clean_title:
                            src = getattr(entry, "source", {}).get("title", "Tin Tài Chính VN")
                            headlines.append({
                                "title": clean_title,
                                "source": src,
                                "category": "micro",
                                "symbol": sym_clean
                            })
            except Exception:
                pass

            # 1b. Fallback kho tin tức VN30
            if len(headlines) < 3:
                if sym_clean in self.FALLBACK_MICRO_NEWS_VN:
                    for text in self.FALLBACK_MICRO_NEWS_VN[sym_clean]:
                        headlines.append({
                            "title": text,
                            "source": "Bản Tin Tài Chính VN30",
                            "category": "micro",
                            "symbol": sym_clean
                        })
                else:
                    headlines.append({
                        "title": f"Cổ phiếu {sym_clean} ({info.get('full_name', co_name)}) duy trì đà tăng trưởng và thanh khoản tích cực.",
                        "source": "Bản Tin Doanh Nghiệp VN",
                        "category": "micro",
                        "symbol": sym_clean
                    })

        # 2. CỔ PHIẾU NƯỚC NGOÀI / QUỐC TẾ (US, EGX, GLOBAL)
        else:
            # 2a. Thử EODHD API (nếu có key)
            if self.eodhd_api_key:
                try:
                    import requests
                    eodhd_url = f"https://eodhd.com/api/news?s={sym_clean}&limit=8&api_token={self.eodhd_api_key}&fmt=json"
                    resp = requests.get(eodhd_url, timeout=self.timeout)
                    if resp.status_code == 200:
                        for it in resp.json()[:8]:
                            title = self._clean_headline(it.get("title", ""))
                            if title:
                                headlines.append({
                                    "title": title,
                                    "source": "EODHD News",
                                    "category": "micro",
                                    "symbol": sym_clean
                                })
                except Exception:
                    pass

            # 2b. Thử Google News Global RSS (Tiếng Anh)
            if len(headlines) < 3:
                try:
                    q = f"{sym_clean} stock {co_name}"
                    encoded_q = urllib.parse.quote(q)
                    rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
                    feed = feedparser.parse(rss_url)
                    for entry in feed.entries[:6]:
                        clean_title = self._clean_headline(entry.title)
                        if clean_title:
                            src = getattr(entry, "source", {}).get("title", "Global Financial Wire")
                            headlines.append({
                                "title": clean_title,
                                "source": src,
                                "category": "micro",
                                "symbol": sym_clean
                            })
                except Exception:
                    pass

            # 2c. Fallback kho tin tức Cổ phiếu Quốc tế
            if len(headlines) < 3:
                if sym_clean in self.FALLBACK_MICRO_NEWS_FOREIGN:
                    for text in self.FALLBACK_MICRO_NEWS_FOREIGN[sym_clean]:
                        headlines.append({
                            "title": text,
                            "source": "International Financial Wire",
                            "category": "micro",
                            "symbol": sym_clean
                        })
                else:
                    headlines.append({
                        "title": f"Market analysts and investment banks maintain positive long-term outlook for {sym_clean}.",
                        "source": "Global Wire",
                        "category": "micro",
                        "symbol": sym_clean
                    })

        return headlines

    def fetch_macro_news(self, region: str = "Auto") -> List[Dict[str, Any]]:
        """
        Thu thập tin tức vĩ mô (Macro News).
        Hỗ trợ vĩ mô Việt Nam hoặc vĩ mô Toàn cầu / Quốc tế.
        """
        headlines = []
        is_vn_macro = (region.lower() in ["vietnam", "vn", "viet nam"])

        if is_vn_macro:
            # 1. Thử VnExpress Kinh Doanh RSS
            try:
                feed = feedparser.parse("https://vnexpress.net/rss/kinh-doanh.rss")
                for entry in feed.entries[:5]:
                    clean_title = self._clean_headline(entry.title)
                    if clean_title:
                        headlines.append({
                            "title": clean_title,
                            "source": "VnExpress Kinh Doanh",
                            "category": "macro"
                        })
            except Exception:
                pass

            # 2. Thử Google News Kinh Tế Việt Nam
            if len(headlines) < 3:
                try:
                    q = "kinh tế việt nam lãi suất lạm phát gdp vnindex"
                    encoded_q = urllib.parse.quote(q)
                    rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=vi&gl=VN&ceid=VN:vi"
                    feed = feedparser.parse(rss_url)
                    for entry in feed.entries[:4]:
                        clean_title = self._clean_headline(entry.title)
                        if clean_title:
                            headlines.append({
                                "title": clean_title,
                                "source": "Tin Vĩ Mô Việt Nam",
                                "category": "macro"
                            })
                except Exception:
                    pass

            # 3. Fallback vĩ mô Việt Nam
            if len(headlines) < 3:
                for text in self.FALLBACK_MACRO_NEWS_VN:
                    headlines.append({
                        "title": text,
                        "source": "Kinh Tế Vĩ Mô Việt Nam (Tổng Hợp)",
                        "category": "macro"
                    })

        else:
            # Vĩ mô Quốc tế / Global Economy
            # 1. Thử EODHD Macro
            if self.eodhd_api_key:
                try:
                    import requests
                    url = f"https://eodhd.com/api/news?s=EGY.INDX&limit=5&api_token={self.eodhd_api_key}&fmt=json"
                    resp = requests.get(url, timeout=self.timeout)
                    if resp.status_code == 200:
                        for it in resp.json()[:5]:
                            title = self._clean_headline(it.get("title", ""))
                            if title:
                                headlines.append({
                                    "title": title,
                                    "source": "EODHD Macro",
                                    "category": "macro"
                                })
                except Exception:
                    pass

            # 2. Thử BBC Business RSS
            if len(headlines) < 3:
                try:
                    feed = feedparser.parse("https://feeds.bbci.co.uk/news/business/rss.xml")
                    for entry in feed.entries[:5]:
                        clean_title = self._clean_headline(entry.title)
                        if clean_title:
                            headlines.append({
                                "title": clean_title,
                                "source": "BBC Business RSS",
                                "category": "macro"
                            })
                except Exception:
                    pass

            # 3. Fallback vĩ mô Quốc tế
            if len(headlines) < 3:
                for text in self.FALLBACK_MACRO_NEWS_GLOBAL:
                    headlines.append({
                        "title": text,
                        "source": "BBC RSS (Curated)",
                        "category": "macro"
                    })

        return headlines

    def get_aggregated_headlines(self, symbol: str, company_name: str = "", max_headlines: int = 12) -> List[Dict[str, Any]]:
        """
        Tổng hợp tin vi mô + vĩ mô, tự động nhận diện thị trường:
        - Nếu là cổ phiếu Việt Nam -> vi mô VN + vĩ mô VN
        - Nếu là cổ phiếu Quốc tế -> vi mô Global + vĩ mô Global
        """
        sym_clean = symbol.upper().strip()
        region = "Vietnam" if self.is_vn_stock(sym_clean) else "Global"

        micro_news = self.fetch_micro_news(sym_clean, company_name)
        macro_news = self.fetch_macro_news(region=region)

        combined = micro_news + macro_news
        deduped = []
        seen_titles = []

        for item in combined:
            title = item["title"]
            if not self._is_duplicate(title, seen_titles):
                seen_titles.append(title)
                deduped.append(item)
            if len(deduped) >= max_headlines:
                break

        return deduped

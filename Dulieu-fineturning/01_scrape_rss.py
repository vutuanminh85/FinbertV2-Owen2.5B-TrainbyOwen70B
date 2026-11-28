import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from bs4 import BeautifulSoup

# ==================== CẤU HÌNH ====================
OUTPUT_FILE = "data/raw_scraped.json"
TARGET_ARTICLES = 1000
REQUEST_TIMEOUT = 15
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

# Các luồng RSS tài chính - chứng khoán Việt Nam
RSS_FEEDS = [
    ("CafeF - Chứng khoán", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("CafeF - Doanh nghiệp", "https://cafef.vn/doanh-nghiep.rss"),
    ("CafeF - Tài chính Ngân hàng", "https://cafef.vn/tai-chinh-ngan-hang.rss"),
    ("CafeF - Vĩ mô Đầu tư", "https://cafef.vn/vi-mo-dau-tu.rss"),
    ("VnEconomy - Chứng khoán", "https://vneconomy.vn/chung-khoan.rss"),
    ("VnEconomy - Tài chính", "https://vneconomy.vn/tai-chinh.rss"),
    ("VnEconomy - Doanh nghiệp", "https://vneconomy.vn/doanh-nghiep.rss"),
    ("Vietstock - Cổ phiếu", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
    ("Vietstock - Hoạt động DN", "https://vietstock.vn/737/doanh-nghiep/hoat-dong-kinh-doanh.rss"),
    ("Vietstock - Ngân hàng", "https://vietstock.vn/757/tai-chinh/ngan-hang.rss"),
]

# Rổ cổ phiếu VN30 để mở rộng nguồn tin qua Google News RSS
VN30_TICKERS = [
    "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
]


def clean_html(raw_text: str) -> str:
    """Loại bỏ thẻ HTML và khoảng trắng thừa bằng BeautifulSoup."""
    if not raw_text:
        return ""
    soup = BeautifulSoup(raw_text, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def normalize_title(title: str) -> str:
    """Chuẩn hóa tiêu đề để lọc trùng lặp chính xác."""
    return re.sub(r"\W+", "", title.lower())


def load_existing_data(filepath: str) -> list:
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_data(filepath: str, data: list) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def fetch_rss_items(url: str, source_name: str, ticker_hint: str = "") -> list:
    """Tải và phân tích cú pháp XML từ một URL RSS."""
    items = []
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            xml_bytes = resp.read()
    except Exception as e:
        print(f"  [LỖI MẠNG] {source_name}: {e}")
        return items

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        # Dự phòng dùng BeautifulSoup nếu XML có ký tự lỗi
        soup = BeautifulSoup(xml_bytes, "xml")
        for item in soup.find_all("item"):
            title = clean_html(item.title.text if item.title else "")
            summary = clean_html(item.description.text if item.description else "")
            link = item.link.text.strip() if item.link else ""
            pub_date = item.pubDate.text.strip() if item.pubDate else ""
            if title and len(title) >= 15:
                items.append({
                    "source": source_name,
                    "ticker_hint": ticker_hint,
                    "title": title,
                    "summary": summary if summary else title,
                    "link": link,
                    "published": pub_date,
                    "scraped_at": datetime.now().isoformat(),
                })
        return items

    for item in root.findall(".//item"):
        title = clean_html(item.findtext("title", default=""))
        summary = clean_html(item.findtext("description", default=""))
        link = (item.findtext("link", default="") or "").strip()
        pub_date = (item.findtext("pubDate", default="") or "").strip()

        if title and len(title) >= 15:
            items.append({
                "source": source_name,
                "ticker_hint": ticker_hint,
                "title": title,
                "summary": summary if summary else title,
                "link": link,
                "published": pub_date,
                "scraped_at": datetime.now().isoformat(),
            })
    return items


def main():
    articles = load_existing_data(OUTPUT_FILE)
    seen_titles = {normalize_title(a["title"]) for a in articles if a.get("title")}
    seen_links = {a["link"] for a in articles if a.get("link")}

    print(f"Khởi chạy cào tin. Hiện có sẵn: {len(articles)} bài trong {OUTPUT_FILE}")

    # 1. Cào từ các kênh RSS tài chính chính thống
    for source_name, url in RSS_FEEDS:
        if len(articles) >= TARGET_ARTICLES:
            break
        print(f"-> Đang cào: {source_name}")
        fetched = fetch_rss_items(url, source_name)
        added = 0
        for art in fetched:
            norm_t = normalize_title(art["title"])
            if norm_t not in seen_titles and art["link"] not in seen_links:
                seen_titles.add(norm_t)
                seen_links.add(art["link"])
                articles.append(art)
                added += 1
        save_data(OUTPUT_FILE, articles)
        print(f"   +{added} bài mới (Tổng: {len(articles)}/{TARGET_ARTICLES})")
        time.sleep(1.0)

    # 2. Bổ sung tin theo từng mã VN30 qua Google News RSS cho đủ 1.000 bài
    for ticker in VN30_TICKERS:
        if len(articles) >= TARGET_ARTICLES:
            break
        query = urllib.parse.quote(f"cổ phiếu {ticker} chứng khoán")
        gnews_url = f"https://news.google.com/rss/search?q={query}&hl=vi&gl=VN&ceid=VN:vi"
        source_name = f"GoogleNews - {ticker}"
        print(f"-> Đang cào: {source_name}")

        fetched = fetch_rss_items(gnews_url, source_name, ticker_hint=ticker)
        added = 0
        for art in fetched:
            if len(articles) >= TARGET_ARTICLES:
                break
            norm_t = normalize_title(art["title"])
            if norm_t not in seen_titles and art["link"] not in seen_links:
                seen_titles.add(norm_t)
                seen_links.add(art["link"])
                articles.append(art)
                added += 1
        save_data(OUTPUT_FILE, articles)
        print(f"   +{added} bài mới (Tổng: {len(articles)}/{TARGET_ARTICLES})")
        time.sleep(1.2)

    print(f"\nHOÀN TẤT! Đã lưu tổng cộng {len(articles)} bài báo sạch vào '{OUTPUT_FILE}'.")


if __name__ == "__main__":
    main()
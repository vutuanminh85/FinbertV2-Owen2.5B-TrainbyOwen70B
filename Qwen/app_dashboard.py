import streamlit as st
import plotly.graph_objects as go
import sys
from pathlib import Path

# Fix UTF-8 encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add current folder to sys.path so pipeline imports work seamlessly
curr_dir = str(Path(__file__).resolve().parent)
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

from pipeline.portfolio_aggregator import PortfolioSentimentAggregator
from pipeline.news_aggregator import NewsAggregator

# Page Configuration
st.set_page_config(
    page_title="Qwen 2.5 SLM - Phân Tích Cảm Xúc Cổ Phiếu VN30 & Quốc Tế",
    page_icon="📈",
    layout="wide"
)

# Custom Styling (Dark modern theme)
st.markdown("""
<style>
    .metric-card {
        background-color: #1e222d;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid #2d3343;
    }
    .headline-card {
        background-color: #1a1e29;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
        border-left: 5px solid #4a5568;
    }
    .headline-card.positive {
        border-left-color: #22c55e;
    }
    .headline-card.negative {
        border-left-color: #ef4444;
    }
    .headline-card.neutral {
        border-left-color: #94a3b8;
    }
    .badge-pos {
        background-color: rgba(34, 197, 94, 0.2);
        color: #22c55e;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-neg {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-neu {
        background-color: rgba(148, 163, 184, 0.2);
        color: #94a3b8;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .comment-box {
        background-color: rgba(59, 130, 246, 0.1);
        border: 1px dashed rgba(59, 130, 246, 0.35);
        border-radius: 6px;
        padding: 8px 12px;
        margin-top: 8px;
        color: #93c5fd;
        font-size: 0.95rem;
    }
    .market-pill {
        font-size: 0.75rem;
        padding: 3px 8px;
        border-radius: 12px;
        font-weight: 600;
        text-transform: uppercase;
    }
    .market-vn { background-color: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
    .market-us { background-color: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid #3b82f6; }
    .market-egx { background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }
</style>
""", unsafe_allow_html=True)

# Cache the Qwen Aggregator so it stays in memory across interactions
@st.cache_resource
def get_aggregator():
    return PortfolioSentimentAggregator()

aggregator = get_aggregator()

VN30_DATA = NewsAggregator.VN30_STOCKS
US_DATA = NewsAggregator.US_GLOBAL_STOCKS
EGX_DATA = NewsAggregator.EGX_STOCKS
ALL_STOCKS = NewsAggregator.ALL_STOCKS

# Sidebar
st.sidebar.title("🧠 Qwen 2.5 SLM Engine")
st.sidebar.info(
    "**Mô hình**: Qwen 2.5-3B-Instruct (Fine-tuned)\n\n"
    "**Thị trường hỗ trợ**:\n"
    "- 🇻🇳 Việt Nam: 30 mã rổ VN30 (HOSE)\n"
    "- 🇺🇸 Quốc tế: Big Tech Mỹ (AAPL, NVDA, MSFT...)\n"
    "- 🇪🇬 Ai Cập: EGX (COMI, ETEL, FWRY...)\n\n"
    "**GPU CUDA**: 100% Offload\n\n"
    "**Khả năng**: Chấm điểm [-1, +1] & sinh nhận xét ngắn tiếng Việt."
)

analysis_mode = st.sidebar.radio("Chọn chế độ phân tích:", ["Cổ phiếu đơn lẻ", "Danh mục đầu tư (Portfolio)"])

def render_gauge_chart(gauge_val: float, sentiment_label: str):
    """Render Plotly Gauge Indicator (0 - 100)."""
    if gauge_val >= 60:
        bar_color = "#22c55e" # Xanh lá (Bullish)
    elif gauge_val <= 40:
        bar_color = "#ef4444" # Đỏ (Bearish)
    else:
        bar_color = "#eab308" # Vàng (Neutral)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=gauge_val,
        title={'text': f"Chỉ Số Tâm Lý: <b>{sentiment_label}</b>", 'font': {'size': 20, 'color': '#ffffff'}},
        number={'suffix': "/100", 'font': {'size': 32, 'color': '#ffffff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#888888"},
            'bar': {'color': bar_color, 'thickness': 0.3},
            'bgcolor': "#1e222d",
            'borderwidth': 1,
            'bordercolor': "#333333",
            'steps': [
                {'range': [0, 40], 'color': "rgba(239, 68, 68, 0.25)"},
                {'range': [40, 60], 'color': "rgba(148, 163, 184, 0.2)"},
                {'range': [60, 100], 'color': "rgba(34, 197, 94, 0.25)"}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 3},
                'thickness': 0.8,
                'value': gauge_val
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "#ffffff"}
    )
    return fig

# ----------------- 1. CHẾ ĐỘ CỔ PHIẾU ĐƠN LẺ -----------------
if analysis_mode == "Cổ phiếu đơn lẻ":
    st.title("📊 Phân Tích Cảm Xúc Cổ Phiếu Việt Nam & Quốc Tế")
    st.caption("Mô hình Qwen 2.5 SLM phân tích tin tức vi mô và vĩ mô của cả thị trường Việt Nam (VN30) và Quốc tế (Mỹ / Ai Cập), tự động sinh nhận xét định tính tiếng Việt")

    col_m, col_s, col_c = st.columns([1.2, 2, 1.2])

    with col_m:
        market_choice = st.selectbox(
            "Chọn thị trường:",
            ["🇻🇳 Việt Nam (VN30)", "🇺🇸 Mỹ & Toàn Cầu (US Tech)", "🇪🇬 Ai Cập (EGX Hendawy)"]
        )

    if "Việt Nam" in market_choice:
        curr_dataset = VN30_DATA
        default_sym = "FPT"
    elif "Mỹ" in market_choice:
        curr_dataset = US_DATA
        default_sym = "AAPL"
    else:
        curr_dataset = EGX_DATA
        default_sym = "COMI"

    with col_s:
        sym_list = list(curr_dataset.keys())
        idx_default = sym_list.index(default_sym) if default_sym in sym_list else 0
        selected_sym = st.selectbox(
            "Chọn mã cổ phiếu:",
            options=sym_list,
            index=idx_default,
            format_func=lambda s: f"{s} - {curr_dataset[s]['name']} ({curr_dataset[s]['sector']})"
        )

    with col_c:
        custom_sym = st.text_input("Hoặc nhập mã tự do:", "").upper().strip()
        if custom_sym:
            selected_sym = custom_sym

    stock_info = aggregator.news_aggregator.get_stock_info(selected_sym)
    m_name = stock_info.get("market", "Quốc tế")
    m_class = "market-vn" if m_name == "VN30" else ("market-us" if m_name == "US" else "market-egx")

    st.markdown(f"""
    <div style="margin-bottom: 15px;">
        <span class="market-pill {m_class}">{m_name}</span>
        <span style="font-size: 1.1rem; font-weight: 600; color: #f8fafc; margin-left: 8px;">
            {stock_info.get('full_name', selected_sym)}
        </span>
        <span style="color: #94a3b8; font-size: 0.95rem; margin-left: 8px;">| Nhóm ngành: {stock_info.get('sector', 'Tài chính')}</span>
    </div>
    """, unsafe_allow_html=True)

    max_news = st.slider("Số lượng tin tức tổng hợp tối đa:", min_value=3, max_value=12, value=6)

    if st.button("🚀 Bắt đầu Phân Tích với Qwen SLM", type="primary"):
        with st.spinner(f"Đang tổng hợp tin tức và suy luận Qwen 2.5 cho {selected_sym}..."):
            c_name = stock_info.get("name", "")
            res = aggregator.analyze_single_stock(selected_sym, company_name=c_name, max_headlines=max_news)

        gauge = res["gauge"]
        headlines = res["analyzed_headlines"]

        st.subheader(f"Kết quả phân tích: {selected_sym} ({stock_info.get('name', selected_sym)})")

        col_g, col_metric = st.columns([1, 1])
        with col_g:
            st.plotly_chart(render_gauge_chart(gauge["gauge_index_100"], gauge["sentiment_label"]), use_container_width=True)

        with col_metric:
            st.write("### Phân bổ cảm xúc & Điểm ròng")
            c1, c2, c3 = st.columns(3)
            c1.metric("🟢 Tích Cực (Bullish)", f"{gauge['breakdown']['bullish_pct']}%", f"{gauge['counts']['positive']} tin")
            c2.metric("⚪ Trung Lập (Neutral)", f"{gauge['breakdown']['neutral_pct']}%", f"{gauge['counts']['neutral']} tin")
            c3.metric("🔴 Tiêu Cực (Bearish)", f"{gauge['breakdown']['bearish_pct']}%", f"{gauge['counts']['negative']} tin")

            score_val = gauge["gauge_score"]
            st.metric("Điểm ròng (Net Score [-1.0 đến +1.0])", f"{score_val:+.4f}")

        st.write("---")
        st.subheader("📰 Danh sách tin tức & Nhận xét từ Qwen 2.5 SLM")

        for idx, item in enumerate(headlines, start=1):
            pred = item["prediction"]
            score = item["score"]
            conf = item["confidence"]
            comment = item["nhan_xet_ngan"]
            cat = "DOANH NGHIỆP" if item.get("category") == "micro" else "KINH TẾ VĨ MÔ"
            src = item.get("source", "Nguồn tin")

            badge_class = "badge-pos" if pred == "positive" else ("badge-neg" if pred == "negative" else "badge-neu")
            pred_text = "TÍCH CỰC" if pred == "positive" else ("TIÊU CỰC" if pred == "negative" else "TRUNG LẬP")

            st.markdown(f"""
            <div class="headline-card {pred}">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <div>
                        <span style="color: #64748b; font-size: 0.8rem; font-weight: bold;">#{idx} [{cat}]</span>
                        <span style="color: #94a3b8; font-size: 0.8rem; margin-left: 8px;">{src}</span>
                    </div>
                    <div>
                        <span class="{badge_class}">{pred_text}</span>
                        <span style="font-size: 0.85rem; color: #cbd5e1; margin-left: 8px;">Điểm: <b>{score:+.2f}</b> (Tin cậy: {conf:.0%})</span>
                    </div>
                </div>
                <div style="font-size: 1.05rem; font-weight: 500; color: #f8fafc; margin-bottom: 6px;">
                    {item['title']}
                </div>
                <div class="comment-box">
                    💡 <b>Qwen nhận xét:</b> {comment}
                </div>
            </div>
            """, unsafe_allow_html=True)

# ----------------- 2. CHẾ ĐỘ DANH MỤC PORTFOLIO -----------------
else:
    st.title("💼 Phân Tích Cảm Xúc Danh Mục Đa Thị Trường")
    st.caption("Tổng hợp cảm xúc vĩ mô kết hợp tin tức đại diện cho từng mã cổ phiếu trong danh mục (hỗ trợ cả VN30, US Tech và EGX)")

    preset = st.selectbox(
        "Gợi ý danh mục mẫu:",
        [
            "🇻🇳 VN30 Tăng Trưởng (FPT, HPG, MWG)",
            "🇻🇳 VN30 Ngân Hàng Lớn (VCB, TCB, MBB, ACB)",
            "🇺🇸 US AI & Big Tech (NVDA, MSFT, AAPL, GOOGL)",
            "🇪🇬 Ai Cập EGX Top (COMI, ETEL, FWRY)",
            "🌍 Danh mục Đa Quốc Gia Hybrid (FPT, NVDA, VCB, AAPL)",
            "Tùy chỉnh tự chọn"
        ]
    )

    if preset == "🇻🇳 VN30 Tăng Trưởng (FPT, HPG, MWG)":
        default_list = ["FPT", "HPG", "MWG"]
    elif preset == "🇻🇳 VN30 Ngân Hàng Lớn (VCB, TCB, MBB, ACB)":
        default_list = ["VCB", "TCB", "MBB", "ACB"]
    elif preset == "🇺🇸 US AI & Big Tech (NVDA, MSFT, AAPL, GOOGL)":
        default_list = ["NVDA", "MSFT", "AAPL", "GOOGL"]
    elif preset == "🇪🇬 Ai Cập EGX Top (COMI, ETEL, FWRY)":
        default_list = ["COMI", "ETEL", "FWRY"]
    elif preset == "🌍 Danh mục Đa Quốc Gia Hybrid (FPT, NVDA, VCB, AAPL)":
        default_list = ["FPT", "NVDA", "VCB", "AAPL"]
    else:
        default_list = ["FPT", "AAPL", "HPG"]

    selected_holdings = st.multiselect(
        "Chọn các mã cổ phiếu trong danh mục (tối đa 5 mã):",
        options=list(ALL_STOCKS.keys()),
        default=default_list,
        format_func=lambda s: f"{s} ({ALL_STOCKS.get(s, {}).get('market', '')} - {ALL_STOCKS.get(s, {}).get('name', '')})",
        max_selections=5
    )

    if st.button("🚀 Phân Tích Toàn Bộ Danh Mục", type="primary"):
        if not selected_holdings:
            st.warning("Vui lòng chọn ít nhất 1 mã cổ phiếu.")
        else:
            with st.spinner("Đang tính toán cảm xúc danh mục đầu tư bằng Qwen 2.5 SLM..."):
                port_res = aggregator.analyze_portfolio(selected_holdings, max_per_symbol=2)

            pgauge = port_res["overall_gauge"]

            st.subheader("Chỉ số cảm xúc danh mục tổng thể")
            col_pg, col_pm = st.columns([1, 1])
            with col_pg:
                st.plotly_chart(render_gauge_chart(pgauge["gauge_index_100"], pgauge["sentiment_label"]), use_container_width=True)

            with col_pm:
                st.write("### Chi tiết từng cổ phiếu trong danh mục")
                for s_sym, s_res in port_res["symbol_summaries"].items():
                    s_idx = s_res["gauge_index_100"]
                    s_lbl = s_res["sentiment_label"]
                    s_info = ALL_STOCKS.get(s_sym, {})
                    s_name = s_info.get("name", s_sym)
                    s_market = s_info.get("market", "")
                    st.write(f"- **{s_sym} [{s_market}] ({s_name})**: {s_lbl} (Gauge: `{s_idx:.1f}/100`)")

            st.write("---")
            st.subheader(f"Chi tiết tất cả {port_res['total_headlines_analyzed']} tin tức đã phân tích")
            for idx, item in enumerate(port_res["analyzed_headlines"], start=1):
                pred = item["prediction"]
                sym_badge = f"[{item.get('symbol', 'VĨ MÔ')}]" if item.get('symbol') else "[VĨ MÔ]"
                badge_class = "badge-pos" if pred == "positive" else ("badge-neg" if pred == "negative" else "badge-neu")
                pred_text = "TÍCH CỰC" if pred == "positive" else ("TIÊU CỰC" if pred == "negative" else "TRUNG LẬP")

                st.markdown(f"""
                <div class="headline-card {pred}">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                        <span style="color: #38bdf8; font-weight: bold; font-size: 0.85rem;">{sym_badge} #{idx}</span>
                        <span class="{badge_class}">{pred_text} (Điểm: {item['score']:+.2f})</span>
                    </div>
                    <div style="font-size: 1.0rem; color: #f8fafc;">{item['title']}</div>
                    <div class="comment-box">💡 <b>Qwen nhận xét:</b> {item['nhan_xet_ngan']}</div>
                </div>
                """, unsafe_allow_html=True)

import streamlit as st
import plotly.graph_objects as go
import time
import torch

from pipeline import PortfolioSentimentAggregator, NewsAggregator, FinBERTSentimentEngine

def render_styled_table(headers, rows):
    """
    Renders a responsive markdown table without requiring pandas or C-extension DLLs.
    Immune to Windows Defender Application Control policy blocks on pandas.
    """
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join([":---" if i <= 1 else ":---:" for i in range(len(headers))]) + " |"
    data_lines = []
    for row in rows:
        escaped_row = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        data_lines.append("| " + " | ".join(escaped_row) + " |")
    st.markdown("\n".join([header_line, sep_line] + data_lines))

st.set_page_config(
    page_title="AI Financial Sentiment Analysis (FinBERT)",
    page_icon="📈",
    layout="wide"
)

# Cache model engine to avoid reloading across streamlit reruns
@st.cache_resource
def get_pipeline():
    engine = FinBERTSentimentEngine()
    news = NewsAggregator()
    aggregator = PortfolioSentimentAggregator(news_aggregator=news, sentiment_engine=engine)
    return engine, aggregator

engine, aggregator = get_pipeline()

def create_gauge_chart(score_100, title="Sentiment Gauge"):
    """
    Renders a Plotly semi-circular speedometer gauge (0 - 100).
    < 40: Bearish (Red)
    40 - 60: Neutral (Slate/Gray)
    > 60: Bullish (Green)
    Conforms to Mohamed Hendawy's paper (Topic 1 - SLM.pdf Section 2 & 3).
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score_100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20, 'color': '#ffffff'}},
        number={'suffix': " / 100", 'font': {'size': 24, 'color': '#ffffff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#cbd5e1"},
            'bar': {'color': "#38bdf8", 'thickness': 0.28},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#475569",
            'steps': [
                {'range': [0, 40], 'color': "rgba(239, 68, 68, 0.45)"},    # Bearish
                {'range': [40, 60], 'color': "rgba(148, 163, 184, 0.35)"}, # Neutral
                {'range': [60, 100], 'color': "rgba(34, 197, 94, 0.45)"}   # Bullish
            ],
            'threshold': {
                'line': {'color': "#facc15", 'width': 4},
                'thickness': 0.75,
                'value': score_100
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=270,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

# Header
st.title("📈 Building AI-Powered Financial Sentiment Analysis with Hugging Face & FinBERT")
st.caption("A Technical & Architectural implementation of the 3-Tier Production Pipeline by **Mohamed Hendawy (Eqra AI)** using **ProsusAI/finbert** on local **NVIDIA RTX 3050 GPU**.")

# Sidebar Status
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
st.sidebar.header("⚙️ System Status")
st.sidebar.success(f"Compute Device: {device_name}")
st.sidebar.info("Model: ProsusAI/finbert (110M params, Softmax top_k=3)")
st.sidebar.markdown("---")
st.sidebar.markdown("### 🏛️ Architecture Specs (Paper)")
st.sidebar.markdown("- **Model:** `ProsusAI/finbert` (Financial PhraseBank fine-tuned)")
st.sidebar.markdown("- **Parameters:** `top_k: 3`, `function_to_apply: softmax`")
st.sidebar.markdown("- **Micro News:** EODHD API with Google News fallback")
st.sidebar.markdown("- **Macro News:** EODHD Egypt & BBC RSS")
st.sidebar.markdown("- **Merge & Dedupe:** Jaccard word-overlap (threshold 0.65)")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Single Stock Sentiment Flow", 
    "💼 Portfolio Sentiment Aggregation", 
    "🗺️ System Architecture & Sequence Diagram",
    "✍️ Custom Financial Text Tester"
])

# ================= TAB 1: SINGLE STOCK SENTIMENT FLOW =================
with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("1. Request Sentiment")
        market_preset = st.radio("Choose Market Preset:", [
            "🇪🇬 Egyptian Exchange (EGX - Paper Case Study)",
            "🇺🇸 US / Global Markets"
        ])

        if "EGX" in market_preset:
            egx_stocks = {
                "COMI - Commercial International Bank (CIB Egypt)": ("COMI", "Commercial International Bank"),
                "ETEL - Telecom Egypt": ("ETEL", "Telecom Egypt"),
                "FWRY - Fawry Banking & Payment Tech": ("FWRY", "Fawry Banking"),
                "EAST - Eastern Company": ("EAST", "Eastern Company"),
                "HRHO - EFG Hermes Holding": ("HRHO", "EFG Hermes")
            }
            selected_egx = st.selectbox("Stock Holding", list(egx_stocks.keys()))
            ticker, comp_name = egx_stocks[selected_egx]
        else:
            us_stocks = {
                "AAPL - Apple Inc": ("AAPL", "Apple Inc"),
                "NVDA - Nvidia Corporation": ("NVDA", "Nvidia Corporation"),
                "TSLA - Tesla Inc": ("TSLA", "Tesla Inc"),
                "MSFT - Microsoft Corporation": ("MSFT", "Microsoft Corporation")
            }
            selected_us = st.selectbox("Stock Holding", list(us_stocks.keys()))
            ticker, comp_name = us_stocks[selected_us]

        num_news = st.slider("Max Headlines to Merge & Dedupe", min_value=5, max_value=20, value=12)
        btn_analyze = st.button("🔍 Execute Sequence Flow", use_container_width=True, type="primary")

    if btn_analyze or ("last_ticker" in st.session_state and st.session_state["last_ticker"] == ticker):
        st.session_state["last_ticker"] = ticker
        
        # Sequence Diagram Trace
        with st.status("Executing Sequence Diagram: Stock Sentiment Request...", expanded=True) as status:
            st.write("1. 📱 `Mobile App` -> `Backend API`: `GET sentiment`")
            time.sleep(0.05)
            st.write(f"2. 🛰️ `Backend API` -> `EODHD`: `Fetch micro news` for **{ticker}**")
            t0 = time.time()
            micro = aggregator.news_aggregator.fetch_micro_news(ticker, comp_name)
            st.write(f"   -> Retrieved {len(micro)} micro headlines (Source: EODHD / Google News fallback)")

            st.write("3. 📰 `Backend API` -> `BBC RSS`: `Fetch macro news`")
            macro = aggregator.news_aggregator.fetch_macro_news()
            st.write(f"   -> Retrieved {len(macro)} macro headlines (Source: BBC RSS / Market Vitals)")

            st.write("4. 🔄 `Backend API`: `Merge and dedupe` (Jaccard similarity threshold: 0.65, top 10-15)")
            merged = aggregator.news_aggregator.get_aggregated_headlines(ticker, comp_name, max_headlines=num_news)
            st.write(f"   -> Successfully prepared {len(merged)} unique headlines")

            st.write("5. 🤖 `Backend API` -> `FinBERT (Inference Engine)`: `POST FinBERT with top_k 3 softmax` on GPU")
            analyzed = aggregator.sentiment_engine.analyze_batch(merged)
            
            st.write("6. 🧮 `Backend API`: `Compute Bullish Bearish Neutral` probabilities")
            gauge = aggregator._compute_sentiment_gauge(analyzed)
            latency = time.time() - t0

            st.write("7. 📈 `Mobile App`: `Render SentimentGauge`")
            status.update(label=f"Sequence Completed in {latency:.2f}s!", state="complete", expanded=False)

        with col2:
            st.plotly_chart(create_gauge_chart(gauge["gauge_index_100"], f"{ticker} SentimentGauge"), use_container_width=True)

        # Summary Metrics
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Overall Stance", gauge["sentiment_label"])
        m2.metric("Sentiment Score", f"{gauge['gauge_score']:+.4f}")
        m3.metric("Bullish Prob %", f"{gauge['breakdown']['bullish_pct']}%")
        m4.metric("Bearish Prob %", f"{gauge['breakdown']['bearish_pct']}%")
        m5.metric("Neutral Prob %", f"{gauge['breakdown']['neutral_pct']}%")

        st.markdown("---")
        st.subheader("📰 Analyzed Headlines & Softmax Probability Distribution (Sum = 1.0)")
        
        table_rows = []
        for it in analyzed:
            probs = it["probabilities"]
            p_badge = "🟢 POSITIVE" if it["prediction"] == "positive" else ("🔴 NEGATIVE" if it["prediction"] == "negative" else "⚪ NEUTRAL")
            table_rows.append([
                it["title"][:70] + ("..." if len(it["title"]) > 70 else ""),
                it.get("source", "Wire"),
                it.get("category", "news").upper(),
                p_badge,
                f"{it['sentiment_score']:+.4f}",
                f"{probs['positive']*100:.1f}%",
                f"{probs['negative']*100:.1f}%",
                f"{probs['neutral']*100:.1f}%"
            ])
        
        render_styled_table(
            ["Headline", "Source", "Type", "Prediction", "Score", "Positive %", "Negative %", "Neutral %"],
            table_rows
        )

# ================= TAB 2: PORTFOLIO SENTIMENT AGGREGATION =================
with tab2:
    st.subheader("💼 Portfolio Sentiment: Aggregating Multiple Symbols (PDF Section 6)")
    st.info("💡 **Architecture Concept:** For portfolio-level sentiment, the backend fetches macro news (4 items) plus 1–2 headlines per holding (up to 5 symbols) to avoid API overload. The same FinBERT pipeline runs on the combined set.")

    p_preset = st.radio("Portfolio Presets:", [
        "🇪🇬 Egyptian Exchange Portfolio: COMI, ETEL, FWRY (CIB Egypt, Telecom Egypt, Fawry)",
        "🇺🇸 US Tech Portfolio: AAPL, NVDA, TSLA",
        "Custom Input"
    ])

    if "Egyptian" in p_preset:
        p_symbols_default = "COMI, ETEL, FWRY"
    elif "US Tech" in p_preset:
        p_symbols_default = "AAPL, NVDA, TSLA"
    else:
        p_symbols_default = "COMI, AAPL, NVDA"

    p_input = st.text_input("Holdings Ticker Symbols (comma separated, max 5 symbols):", value=p_symbols_default)
    p_symbols = [s.strip().upper() for s in p_input.split(",") if s.strip()][:5]

    if st.button("🚀 Evaluate Portfolio Combined Sentiment", type="primary"):
        with st.spinner(f"Aggregating Macro news + Micro news across {p_symbols} and running FinBERT GPU..."):
            t0 = time.time()
            port_data = aggregator.analyze_portfolio(p_symbols, max_per_symbol=2)
            t_port = time.time() - t0

        p_gauge = port_data["overall_gauge"]
        p_c1, p_c2 = st.columns([1, 1])

        with p_c1:
            st.plotly_chart(create_gauge_chart(p_gauge["gauge_index_100"], "Portfolio Combined SentimentGauge"), use_container_width=True)
            st.metric("Portfolio Sentiment", p_gauge["sentiment_label"], f"Score: {p_gauge['gauge_score']:+.4f} (Evaluated in {t_port:.2f}s)")

        with p_c2:
            st.subheader("Holdings Sentiment Comparison")
            comp_rows = []
            for sym, s_data in port_data["symbol_summaries"].items():
                comp_rows.append([
                    sym,
                    s_data["sentiment_label"],
                    f"{s_data['gauge_index_100']:.1f}",
                    f"{s_data['breakdown']['bullish_pct']}%",
                    f"{s_data['breakdown']['bearish_pct']}%",
                    f"{s_data['breakdown']['neutral_pct']}%"
                ])
            render_styled_table(
                ["Ticker", "Sentiment Stance", "Gauge (0-100)", "Bullish %", "Bearish %", "Neutral %"],
                comp_rows
            )

        st.markdown("#### Combined Input Headlines Fed to FinBERT:")
        st.write(f"Total headlines evaluated: **{port_data['total_headlines_analyzed']}** (Macro 4 items + Holding micro items)")
        for h in port_data["analyzed_headlines"]:
            p = h["probabilities"]
            sym_tag = f"[{h.get('symbol', 'MACRO')}]"
            st.markdown(f"- **{sym_tag}** `{h['prediction'].upper()}` *\"{h['title']}\"* — (Pos: {p['positive']*100:.1f}%, Neg: {p['negative']*100:.1f}%, Neu: {p['neutral']*100:.1f}%)")

# ================= TAB 3: SYSTEM ARCHITECTURE & SEQUENCE DIAGRAM =================
with tab3:
    st.subheader("🗺️ Exact Technical Specifications from Mohamed Hendawy's Paper")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 1. Sequence Diagram: Stock Sentiment Request")
        st.code("""
Sequence Diagram Flow:
User -> Mobile App: Open stock details
Mobile App -> Backend API: GET sentiment
Backend API -> EODHD: Fetch micro news
EODHD --> Backend API: Headlines
Backend API -> BBC RSS: Fetch macro news
BBC RSS --> Backend API: Headlines
Backend API -> Backend API: Merge and dedupe
Backend API -> Hugging Face: POST FinBERT with top_k 3 softmax
Hugging Face --> Backend API: Scores per headline
Backend API -> Backend API: Compute Bullish Bearish Neutral
Backend API --> Mobile App: JSON result
Mobile App --> User: Render SentimentGauge
        """, language="text")

    with col_b:
        st.markdown("### 2. News Aggregation Flowchart (PDF Section 4)")
        st.code("""
Request Sentiment
   ├── Path A: Fetch Micro News -> EODHD OK?
   │            ├── Yes -> EODHD headlines
   │            └── No  -> Google News fallback
   └── Path B: Fetch Macro News -> EODHD Egypt?
                ├── Yes -> EODHD macro
                └── No  -> BBC RSS -> Any items?
                            ├── Yes -> BBC RSS headlines
                            └── No  -> Google News fallback
   ───> Merge and Deduplicate (Jaccard word-overlap)
   ───> Take top 10-15
   ───> FinBERT Analysis (top_k=3, softmax)
        """, language="text")

    st.markdown("---")
    st.markdown("### 3. Softmax Normalization Guarantee (PDF Section 1 & 5)")
    st.markdown(r"""
    FinBERT outputs raw logits for 3 classes: $\text{positive}, \text{negative}, \text{neutral}$.
    By applying `function_to_apply: "softmax"`:
    $$P(y = c) = \frac{e^{z_c}}{\sum_{j=1}^3 e^{z_j}} \implies P(\text{pos}) + P(\text{neg}) + P(\text{neu}) = 1.0$$
    This ensures that Bullish and Bearish probabilities never produce nonsensical values (e.g. 91% Bull and 91% Bear simultaneously).
    """)

# ================= TAB 4: CUSTOM TEXT TESTER =================
with tab4:
    st.subheader("✍️ Direct FinBERT GPU Classification")
    st.write("Type or paste financial sentences (one per line) to test FinBERT Softmax outputs:")
    sample_text = (
        "Operating profit surged by 45% to a record high driven by strong export sales.\n"
        "Company faces severe liquidity crisis and potential debt default.\n"
        "The board of directors declared a quarterly cash dividend of $0.50 per share."
    )
    custom_in = st.text_area("Input Sentences", value=sample_text, height=120)

    if st.button("⚡ Classify Sentences with FinBERT", type="primary"):
        lines = [l.strip() for l in custom_in.split("\n") if l.strip()]
        if lines:
            with st.spinner("Evaluating on GPU..."):
                res = engine.analyze_batch(lines)
            
            c_rows = []
            for r in res:
                p = r["probabilities"]
                c_rows.append([
                    r["title"],
                    r["prediction"].upper(),
                    f"{r['sentiment_score']:+.4f}",
                    f"{p['positive']*100:.2f}%",
                    f"{p['negative']*100:.2f}%",
                    f"{p['neutral']*100:.2f}%"
                ])
            render_styled_table(
                ["Sentence", "Prediction", "Score", "Positive %", "Negative %", "Neutral %"],
                c_rows
            )

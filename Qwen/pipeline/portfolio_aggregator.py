from typing import List, Dict, Any
from .news_aggregator import NewsAggregator
from .sentiment_engine import QwenSentimentEngine

class PortfolioSentimentAggregator:
    """
    Computes Stock Sentiment Gauge and Portfolio Sentiment Aggregation
    using fine-tuned Qwen 2.5 SLM scoring and short commentary.
    (Implements Sections 3, 5, and 6 from Topic 1 - SLM.pdf)
    """

    def __init__(self, news_aggregator: NewsAggregator = None, sentiment_engine: QwenSentimentEngine = None):
        self.news_aggregator = news_aggregator or NewsAggregator()
        self.sentiment_engine = sentiment_engine or QwenSentimentEngine()

    def _compute_sentiment_gauge(self, analyzed_headlines: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Computes the aggregate Bullish, Bearish, Neutral metrics and Sentiment Gauge reading.
        """
        if not analyzed_headlines:
            return {
                "gauge_score": 0.0,
                "gauge_index_100": 50.0,
                "sentiment_label": "NEUTRAL",
                "breakdown": {"bullish_pct": 33.3, "bearish_pct": 33.3, "neutral_pct": 33.4},
                "counts": {"positive": 0, "negative": 0, "neutral": 0, "total": 0}
            }

        n = len(analyzed_headlines)
        sum_pos = sum(h["probabilities"]["positive"] for h in analyzed_headlines)
        sum_neg = sum(h["probabilities"]["negative"] for h in analyzed_headlines)
        sum_neu = sum(h["probabilities"]["neutral"] for h in analyzed_headlines)

        bullish_pct = round((sum_pos / n) * 100, 2)
        bearish_pct = round((sum_neg / n) * 100, 2)
        neutral_pct = round((sum_neu / n) * 100, 2)

        # Gauge Score ranges from -1.0 (Extreme Bearish) to +1.0 (Extreme Bullish)
        gauge_score = round((sum_pos - sum_neg) / n, 4)
        
        # Mapped to [0, 100] standard gauge display (50 = Neutral, >50 = Bullish, <50 = Bearish)
        gauge_index_100 = round((gauge_score + 1.0) * 50.0, 2)

        if gauge_score > 0.15:
            sentiment_label = "BULLISH"
        elif gauge_score < -0.15:
            sentiment_label = "BEARISH"
        else:
            sentiment_label = "NEUTRAL"

        counts = {
            "positive": sum(1 for h in analyzed_headlines if h["prediction"] == "positive"),
            "negative": sum(1 for h in analyzed_headlines if h["prediction"] == "negative"),
            "neutral": sum(1 for h in analyzed_headlines if h["prediction"] == "neutral"),
            "total": n
        }

        return {
            "gauge_score": gauge_score,
            "gauge_index_100": gauge_index_100,
            "sentiment_label": sentiment_label,
            "breakdown": {
                "bullish_pct": bullish_pct,
                "bearish_pct": bearish_pct,
                "neutral_pct": neutral_pct
            },
            "counts": counts
        }

    def analyze_single_stock(self, symbol: str, company_name: str = "", max_headlines: int = 10) -> Dict[str, Any]:
        """
        End-to-End Single Stock Sentiment Request using Qwen:
        1. Aggregates micro & macro news with fallbacks
        2. Deduplicates & filters top N headlines
        3. Runs Qwen SLM inference for scoring and short comments
        4. Calculates Bullish/Bearish/Neutral scores and Sentiment Gauge
        """
        headlines = self.news_aggregator.get_aggregated_headlines(symbol, company_name, max_headlines=max_headlines)
        analyzed = self.sentiment_engine.analyze_batch(headlines)
        gauge_data = self._compute_sentiment_gauge(analyzed)

        return {
            "symbol": symbol.upper(),
            "company_name": company_name,
            "gauge": gauge_data,
            "analyzed_headlines": analyzed
        }

    def analyze_portfolio(self, symbols: List[str], max_per_symbol: int = 2) -> Dict[str, Any]:
        """
        Portfolio Sentiment: Aggregating Multiple Symbols (Ref: PDF Section 6)
        Fetches macro news plus 1-2 headlines per holding (up to 5 symbols).
        """
        symbols = symbols[:5] # Max 5 symbols as specified in PDF
        is_vn = any(self.news_aggregator.is_vn_stock(s) for s in symbols)
        region = "Vietnam" if is_vn else "Global"
        macro_news = self.news_aggregator.fetch_macro_news(region=region)[:4]

        all_headlines = list(macro_news)
        per_symbol_headlines = {}

        for sym in symbols:
            micro = self.news_aggregator.fetch_micro_news(sym)[:max_per_symbol]
            per_symbol_headlines[sym] = micro
            all_headlines.extend(micro)

        # Batch inference on combined headlines with Qwen
        analyzed_all = self.sentiment_engine.analyze_batch(all_headlines)
        overall_gauge = self._compute_sentiment_gauge(analyzed_all)

        # Per symbol breakdown
        symbol_summaries = {}
        for sym in symbols:
            sym_items = [item for item in analyzed_all if item.get("symbol") == sym]
            symbol_summaries[sym] = self._compute_sentiment_gauge(sym_items)

        return {
            "portfolio_symbols": symbols,
            "overall_gauge": overall_gauge,
            "symbol_summaries": symbol_summaries,
            "total_headlines_analyzed": len(analyzed_all),
            "analyzed_headlines": analyzed_all
        }


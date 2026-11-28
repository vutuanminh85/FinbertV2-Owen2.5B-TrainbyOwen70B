"""
Financial Sentiment Analysis Pipeline using ProsusAI/finbert
Inspired by Eqra AI Architecture (Topic 1 - SLM.pdf)
"""

from .news_aggregator import NewsAggregator
from .sentiment_engine import FinBERTSentimentEngine
from .portfolio_aggregator import PortfolioSentimentAggregator

__all__ = [
    "NewsAggregator",
    "FinBERTSentimentEngine",
    "PortfolioSentimentAggregator"
]


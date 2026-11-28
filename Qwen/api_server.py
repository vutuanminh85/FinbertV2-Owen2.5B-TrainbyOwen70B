"""
FastAPI Server exposing Qwen 2.5 SLM Financial Sentiment & Short Commentary API.
Based on Mohamed Hendawy's architecture adapted for Small Language Models.
"""

import sys
import uvicorn
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add local directory to path
curr_dir = str(Path(__file__).resolve().parent)
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

from pipeline.portfolio_aggregator import PortfolioSentimentAggregator

app = FastAPI(
    title="Qwen 2.5 SLM Financial Sentiment API",
    description="Stock & Portfolio Sentiment Analysis with SLM quantitative scoring and qualitative Vietnamese reasoning comments.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Aggregator
aggregator = PortfolioSentimentAggregator()

# Pydantic Schemas
class SingleStockRequest(BaseModel):
    symbol: str
    company_name: Optional[str] = ""
    max_headlines: Optional[int] = 8

class PortfolioRequest(BaseModel):
    symbols: List[str]
    max_per_symbol: Optional[int] = 2

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Qwen 2.5 SLM Financial Sentiment Engine",
        "model": "Qwen2.5-3B-Instruct.Q4_K_M.gguf",
        "endpoints": {
            "GET /sentiment": "Analyze single stock (e.g. /sentiment?symbol=COMI)",
            "POST /sentiment": "Analyze single stock via JSON body",
            "POST /portfolio": "Analyze multi-stock portfolio",
            "docs": "/docs"
        }
    }

@app.get("/sentiment")
def get_sentiment(
    symbol: str = Query(..., description="Stock ticker symbol (e.g. COMI, ETEL, AAPL)"),
    company_name: str = Query("", description="Optional company name"),
    max_headlines: int = Query(8, description="Max news items to analyze")
):
    """
    Direct GET Endpoint (matching Sequence Diagram: Backend API GET sentiment).
    Returns SentimentGauge, Bullish/Bearish/Neutral scores, and headline details with short comments.
    """
    try:
        result = aggregator.analyze_single_stock(symbol, company_name, max_headlines=max_headlines)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/sentiment")
def post_sentiment(req: SingleStockRequest):
    """Analyze single stock via POST request."""
    try:
        result = aggregator.analyze_single_stock(req.symbol, req.company_name, max_headlines=req.max_headlines)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/portfolio")
def post_portfolio(req: PortfolioRequest):
    """Analyze portfolio of up to 5 symbols."""
    try:
        if len(req.symbols) > 5:
            req.symbols = req.symbols[:5]
        result = aggregator.analyze_portfolio(req.symbols, max_per_symbol=req.max_per_symbol)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run by default on port 8001 to avoid conflicting with FinBERT on 8000
    uvicorn.run("api_server:app", host="127.0.0.1", port=8001, reload=False)


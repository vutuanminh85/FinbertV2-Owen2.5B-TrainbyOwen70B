import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding='utf-8')

import uvicorn
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import torch

from pipeline import PortfolioSentimentAggregator, NewsAggregator, FinBERTSentimentEngine

app = FastAPI(
    title="AI-Powered Financial Sentiment Analysis API",
    description="Production-grade Financial Sentiment Engine powered by ProsusAI/finBERT & GPU acceleration (Eqra AI Architecture).",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize singletons
sentiment_engine = FinBERTSentimentEngine()
news_aggregator = NewsAggregator()
aggregator = PortfolioSentimentAggregator(news_aggregator=news_aggregator, sentiment_engine=sentiment_engine)

class PortfolioRequest(BaseModel):
    symbols: List[str] = Field(..., example=["AAPL", "NVDA", "TSLA"], description="List of stock tickers (up to 5 symbols)")
    max_per_symbol: Optional[int] = Field(2, description="Max micro headlines per holding")

class TextAnalysisRequest(BaseModel):
    texts: List[str] = Field(..., example=[
        "Operating profit surged by 35% in the fourth quarter.",
        "Revenue dropped significantly due to supply chain disruption."
    ])

@app.get("/api/v1/health")
def health_check():
    cuda_avail = torch.cuda.is_available()
    return {
        "status": "healthy",
        "model": "ProsusAI/finbert",
        "device": str(sentiment_engine.device),
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else "CPU",
        "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2) if cuda_avail else 0
    }

@app.get("/sentiment")
@app.get("/api/v1/sentiment/stock")
def get_stock_sentiment(
    symbol: str = Query(..., description="Stock ticker symbol, e.g. COMI, ETEL, FWRY, AAPL, TSLA, NVDA"),
    company_name: Optional[str] = Query("", description="Company name for broader news search"),
    max_headlines: Optional[int] = Query(12, ge=1, le=25, description="Max headlines to process")
):
    """
    Direct endpoint implementing 'GET sentiment' from Sequence Diagram (Topic 1 - SLM.pdf Section 3).
    Flow: Mobile App -> GET sentiment -> Backend API orchestrates micro/macro news & FinBERT.
    """
    try:
        result = aggregator.analyze_single_stock(symbol, company_name, max_headlines=max_headlines)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/sentiment/portfolio")
def analyze_portfolio(req: PortfolioRequest):
    if not req.symbols:
        raise HTTPException(status_code=400, detail="Symbols list cannot be empty")
    try:
        result = aggregator.analyze_portfolio(req.symbols, max_per_symbol=req.max_per_symbol)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/sentiment/analyze-text")
def analyze_custom_texts(req: TextAnalysisRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    try:
        results = sentiment_engine.analyze_batch(req.texts)
        return {
            "total_items": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
def index_page():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>FinBERT Financial Sentiment Engine</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-slate-900 text-slate-100 min-h-screen flex flex-col items-center p-8 font-sans">
        <div class="max-w-4xl w-full bg-slate-800 rounded-2xl shadow-2xl p-8 border border-slate-700">
            <div class="flex items-center justify-between border-b border-slate-700 pb-4 mb-6">
                <div>
                    <h1 class="text-3xl font-extrabold text-blue-400">FinBERT Sentiment API</h1>
                    <p class="text-slate-400 text-sm mt-1">Local GPU Inference (ProsusAI/finbert) &bull; Eqra AI Architecture</p>
                </div>
                <span class="px-3 py-1 bg-emerald-900/60 text-emerald-300 border border-emerald-500/40 rounded-full text-xs font-semibold">
                    CUDA Active (RTX 3050)
                </span>
            </div>

            <div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-8">
                <a href="/docs" target="_blank" class="block p-5 bg-slate-700/50 hover:bg-slate-700 transition rounded-xl border border-slate-600">
                    <h3 class="text-lg font-bold text-blue-300 flex items-center justify-between">
                        Interactive Swagger API Docs
                        <span class="text-xs bg-blue-600 text-white px-2 py-0.5 rounded">/docs</span>
                    </h3>
                    <p class="text-slate-400 text-sm mt-2">Test REST endpoints directly in your browser: single stock, portfolio, and batch text inference.</p>
                </a>
                <div class="p-5 bg-slate-700/50 rounded-xl border border-slate-600">
                    <h3 class="text-lg font-bold text-amber-300">Streamlit Dashboard</h3>
                    <p class="text-slate-400 text-sm mt-2">Run <code class="text-pink-400 bg-slate-800 px-1 py-0.5 rounded">streamlit run app_dashboard.py</code> to launch the interactive Sentiment Gauge UI.</p>
                </div>
            </div>

            <div class="bg-slate-900/80 p-5 rounded-xl border border-slate-700">
                <h4 class="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-3">Quick REST Endpoints</h4>
                <ul class="space-y-2 text-sm font-mono">
                    <li class="bg-slate-800 p-2.5 rounded border border-slate-700/60 flex items-center justify-between">
                        <span class="text-emerald-400 font-bold">GET</span>
                        <span class="text-slate-300">/api/v1/sentiment/stock?symbol=AAPL</span>
                        <span class="text-slate-500 text-xs">Stock Sentiment</span>
                    </li>
                    <li class="bg-slate-800 p-2.5 rounded border border-slate-700/60 flex items-center justify-between">
                        <span class="text-blue-400 font-bold">POST</span>
                        <span class="text-slate-300">/api/v1/sentiment/portfolio</span>
                        <span class="text-slate-500 text-xs">Portfolio Multi-symbol</span>
                    </li>
                    <li class="bg-slate-800 p-2.5 rounded border border-slate-700/60 flex items-center justify-between">
                        <span class="text-purple-400 font-bold">POST</span>
                        <span class="text-slate-300">/api/v1/sentiment/analyze-text</span>
                        <span class="text-slate-500 text-xs">Custom Sentences</span>
                    </li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("FINBERT REST API SERVER IS STARTING...")
    print("Open in your Web Browser:")
    print("   - API Home:         http://localhost:8000")
    print("   - Swagger UI Docs:  http://localhost:8000/docs")
    print("   - Test Endpoint:    http://localhost:8000/sentiment?symbol=COMI")
    print("=" * 65 + "\n")
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)


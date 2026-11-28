import json
import time
from pipeline import PortfolioSentimentAggregator, NewsAggregator, FinBERTSentimentEngine

def main():
    print("=" * 70)
    print("END-TO-END FINANCIAL SENTIMENT ANALYSIS PIPELINE (Eqra AI Architecture)")
    print("=" * 70)

    # 1. Initialize
    print("[1/3] Loading Engine & Aggregators...")
    engine = FinBERTSentimentEngine()
    news = NewsAggregator()
    aggregator = PortfolioSentimentAggregator(news_aggregator=news, sentiment_engine=engine)

    # 2. Test Single Stock Sentiment Flow (Section 3 of PDF: Sequence Diagram Stock Sentiment Request)
    test_symbol = "COMI"  # Commercial International Bank Egypt (EGX Case Study from paper)
    print(f"\n[2/3] Running Single Stock Flow for '{test_symbol}' (CIB Egypt - Sequence Diagram)...")
    start_time = time.time()
    stock_result = aggregator.analyze_single_stock(test_symbol, company_name="Commercial International Bank", max_headlines=8)
    elapsed = time.time() - start_time

    gauge = stock_result["gauge"]
    print(f"\n>>> SINGLE STOCK SENTIMENT REPORT: {test_symbol} (Processed in {elapsed:.2f}s)")
    print("-" * 70)
    print(f"Overall Sentiment:   [{gauge['sentiment_label']}]")
    print(f"Gauge Index (0-100): {gauge['gauge_index_100']} / 100  (Score: {gauge['gauge_score']:+.4f})")
    print(f"Breakdown:           Bullish: {gauge['breakdown']['bullish_pct']}% | "
          f"Bearish: {gauge['breakdown']['bearish_pct']}% | "
          f"Neutral: {gauge['breakdown']['neutral_pct']}%")
    print(f"Headlines Count:     Total: {gauge['counts']['total']} "
          f"(+Pos: {gauge['counts']['positive']}, -Neg: {gauge['counts']['negative']}, ~Neu: {gauge['counts']['neutral']})")
    
    print("\nSample Analyzed Headlines (Softmax Normalized sum=1.0):")
    for idx, item in enumerate(stock_result["analyzed_headlines"][:4], 1):
        probs = item["probabilities"]
        print(f"  {idx}. [{item['prediction'].upper()}] (Score: {item['sentiment_score']:+.2f}) - {item['title'][:60]}... "
              f"[Pos: {probs['positive']*100:.1f}%, Neg: {probs['negative']*100:.1f}%, Neu: {probs['neutral']*100:.1f}%]")

    # 3. Test Portfolio Sentiment Flow (Section 6 of PDF: COMI, ETEL, FWRY as in Diagram Page 5)
    portfolio_symbols = ["COMI", "ETEL", "FWRY"]
    print(f"\n[3/3] Running Portfolio Sentiment Flow for {portfolio_symbols} (Macro 4 items + Holdings micro items)...")
    start_time = time.time()
    port_result = aggregator.analyze_portfolio(portfolio_symbols, max_per_symbol=2)
    elapsed = time.time() - start_time

    p_gauge = port_result["overall_gauge"]
    print(f"\n>>> PORTFOLIO SENTIMENT REPORT (Processed in {elapsed:.2f}s)")
    print("-" * 70)
    print(f"Portfolio Overall:   [{p_gauge['sentiment_label']}]")
    print(f"Portfolio Gauge:     {p_gauge['gauge_index_100']} / 100 (Score: {p_gauge['gauge_score']:+.4f})")
    print(f"Total Headlines:     {port_result['total_headlines_analyzed']}")
    
    print("\nPer-Symbol Sentiment Breakdown:")
    for sym, s_data in port_result["symbol_summaries"].items():
        print(f"  * {sym:5s}: [{s_data['sentiment_label']:7s}] "
              f"Gauge: {s_data['gauge_index_100']:5.1f} | "
              f"Bull: {s_data['breakdown']['bullish_pct']:4.1f}% | "
              f"Bear: {s_data['breakdown']['bearish_pct']:4.1f}% | "
              f"Neu: {s_data['breakdown']['neutral_pct']:4.1f}%")

    print("\n" + "=" * 70)
    print("Stage 3 Pipeline Execution Completed Successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()


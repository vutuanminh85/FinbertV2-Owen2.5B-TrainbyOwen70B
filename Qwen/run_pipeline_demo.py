"""
Console demo testing the Qwen 2.5 SLM Financial Sentiment Pipeline on both:
  1. Vietnamese stocks (VN30: FPT, VCB, HPG...)
  2. Foreign / International stocks (US: NVDA, AAPL; EGX: COMI...)
  3. Hybrid global portfolios
"""

import sys
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from pipeline.portfolio_aggregator import PortfolioSentimentAggregator

def main():
    print("=" * 75)
    print("   QWEN 2.5 SLM - DUAL MARKET (VN30 & FOREIGN STOCKS) PIPELINE DEMO   ")
    print("=" * 75)

    aggregator = PortfolioSentimentAggregator()

    # 1. Test VN30 Stock: FPT
    sym_vn = "FPT"
    print(f"\n>>> [1/3] Analyzing Vietnamese Stock (VN30): {sym_vn} (CTCP FPT) ...")
    t0 = time.time()
    res_vn = aggregator.analyze_single_stock(sym_vn, company_name="FPT", max_headlines=4)
    t_vn = time.time() - t0

    gauge_vn = res_vn["gauge"]
    print(f"=== Results for {sym_vn} [VN30] (Elapsed: {t_vn:.2f}s) ===")
    print(f"Label: {gauge_vn['sentiment_label']} | Gauge Index: {gauge_vn['gauge_index_100']:.1f}/100 | Net Score: {gauge_vn['gauge_score']:+.4f}")
    for idx, h in enumerate(res_vn["analyzed_headlines"][:3], start=1):
        print(f"  [{idx}] {h['title']}")
        print(f"      -> {h['prediction'].upper()} (Score: {h['score']:+.2f}) | Nhận xét: \"{h['nhan_xet_ngan']}\"")

    # 2. Test Foreign / US Stock: NVDA (Nvidia)
    sym_us = "NVDA"
    print(f"\n>>> [2/3] Analyzing Foreign / US Stock: {sym_us} (Nvidia Corporation) ...")
    t1 = time.time()
    res_us = aggregator.analyze_single_stock(sym_us, company_name="Nvidia", max_headlines=4)
    t_us = time.time() - t1

    gauge_us = res_us["gauge"]
    print(f"=== Results for {sym_us} [US Big Tech] (Elapsed: {t_us:.2f}s) ===")
    print(f"Label: {gauge_us['sentiment_label']} | Gauge Index: {gauge_us['gauge_index_100']:.1f}/100 | Net Score: {gauge_us['gauge_score']:+.4f}")
    for idx, h in enumerate(res_us["analyzed_headlines"][:3], start=1):
        print(f"  [{idx}] {h['title']}")
        print(f"      -> {h['prediction'].upper()} (Score: {h['score']:+.2f}) | Nhận xét: \"{h['nhan_xet_ngan']}\"")

    # 3. Test Hybrid Portfolio: VN30 + Foreign
    portfolio = ["FPT", "NVDA", "VCB"]
    print(f"\n>>> [3/3] Analyzing Hybrid Global Portfolio: {portfolio} ...")
    t2 = time.time()
    port_res = aggregator.analyze_portfolio(portfolio, max_per_symbol=2)
    t_port = time.time() - t2

    pgauge = port_res["overall_gauge"]
    print(f"=== Hybrid Portfolio Results (Elapsed: {t_port:.2f}s) ===")
    print(f"Overall Label: {pgauge['sentiment_label']} | Portfolio Gauge: {pgauge['gauge_index_100']:.1f}/100")
    print(f"Total Headlines Analyzed: {port_res['total_headlines_analyzed']}")
    for sym, s_data in port_res["symbol_summaries"].items():
        s_info = aggregator.news_aggregator.get_stock_info(sym)
        print(f"  * {sym} [{s_info.get('market', '')} - {s_info.get('name', '')}]: {s_data['sentiment_label']} (Gauge: {s_data['gauge_index_100']:.1f}/100)")

    print("\n" + "=" * 75)
    print("ALL TESTS (VN30 & FOREIGN STOCKS) COMPLETED SUCCESSFULLY!")
    print("=" * 75)

if __name__ == "__main__":
    main()

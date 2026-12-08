"""End-to-end: build market, fit forecast on existing stores, rank candidate sites, write report."""
from pathlib import Path

import pandas as pd

from data import make_market, simulate_store_sales
from geo import trade_area_features
from model import fit_forecast, screen_candidates, FEATURES


def main(out_dir="reports"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    blocks, stores, comp, cands = make_market()
    store_feat = trade_area_features(stores, blocks, comp, stores)
    sales = simulate_store_sales(store_feat)
    model, scores, best = fit_forecast(store_feat, sales)
    ranked = screen_candidates(blocks, stores, comp, cands, model)
    ranked.to_csv(out / "candidate_ranking.csv", index=False)
    cols = ["cand_id", "pop_3km", "competitors_3km", "nearest_own_store_km", "forecast_sales",
            "cannibalisation_rate", "npv", "payback_years"]
    lines = ["# Site selection screen", "",
             f"Forecast model chosen by 5-fold CV MAPE: **{best}** "
             f"({', '.join(f'{k} {v:.1%}' for k, v in scores.items())})", "",
             f"{(ranked['npv'] > 0).sum()} of {len(ranked)} candidate sites have positive 10-year NPV at 8%.", "",
             "## Top 10 candidates", "", ranked[cols].head(10).astype({"forecast_sales": int, "npv": int}).to_markdown(index=False)]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

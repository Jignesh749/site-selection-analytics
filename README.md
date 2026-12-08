# site-selection-analytics

Python toolkit for **restaurant site selection, trade-area analysis and sales forecasting** – the kind of work a development / real-estate analytics team does before approving a new location.

Everything runs on a **synthetic GTA-like market** (population blocks, existing stores, competitors, candidate sites). No real store data is used.

## What it does

| Step | File | Method |
|---|---|---|
| Market data | `data.py` | Simulated census blocks (population, income, daytime workers, QSR spend), own stores, competitors, candidate sites with capex |
| Trade areas | `geo.py` | Haversine distance matrix; population, income, daytime workers and competitor counts within a 3 km radius; distance to nearest competitor / own store |
| Market share | `geo.py` | **Huff gravity model** (attractiveness / distance^beta) to estimate where customers shop |
| Cannibalisation | `geo.py` | Huff before vs after opening a candidate → sales taken from existing stores and net-new sales |
| Sales forecast | `model.py` | Linear regression vs gradient boosting, chosen by 5-fold CV MAPE, trained on existing-store sales |
| ROI screen | `model.py` | Net-new sales × margin → 10-year NPV and payback per candidate |
| Report | `run.py` | `reports/candidate_ranking.csv` and `reports/report.md` (a copy is in `sample_report.md`) |

## Example result

On the default simulated market the linear model wins (CV MAPE ~8.5% vs 9.8% for GBM). Only 3 of 25 candidate sites clear a positive 10-year NPV at an 8% discount rate; sites close to existing stores lose 40–50% of forecast sales to cannibalisation, which is what pushes most of them negative.

## Run

```bash
pip install -r requirements.txt
python run.py          # writes reports/
pytest -q              # 5 tests
```

## Notes

* Swap `data.py` for real inputs (census dissemination areas, store P&L, competitor lists) – the rest of the pipeline only needs `lat`, `lon` and the listed columns.
* The 3 km radius is a simple proxy; drive-time polygons from a GIS tool (ArcGIS / QGIS) can replace it.

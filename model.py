"""Sales forecast for candidate sites, cannibalisation and a simple ROI screen."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

from geo import trade_area_features, cannibalisation

FEATURES = ["pop_3km", "avg_income", "daytime_3km", "competitors_3km", "nearest_competitor_km",
            "nearest_own_store_km", "drive_thru", "seats"]


def mape(y, p):
    return float(np.mean(np.abs(y - p) / y))


def fit_forecast(store_feat: pd.DataFrame, sales: pd.Series, seed: int = 0):
    X, y = store_feat[FEATURES].astype(float), sales.values
    cv = KFold(5, shuffle=True, random_state=seed)
    models = {"linear": LinearRegression(),
              "gbm": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                               subsample=0.8, random_state=seed)}
    scores = {k: mape(y, cross_val_predict(m, X, y, cv=cv)) for k, m in models.items()}
    best = min(scores, key=scores.get)
    model = models[best].fit(X, y)
    return model, scores, best


def npv(cash_flows, rate=0.08):
    return float(sum(cf / (1 + rate) ** t for t, cf in enumerate(cash_flows)))


def screen_candidates(blocks, stores, competitors, candidates, model, margin=0.18, years=10, rate=0.08):
    feat = trade_area_features(candidates, blocks, competitors, stores)
    feat["forecast_sales"] = model.predict(feat[FEATURES].astype(float)).round(-2)
    rows = []
    for i in range(len(candidates)):
        c = cannibalisation(blocks, stores, competitors, candidates.iloc[[i]])
        rate_c = c["cannibalisation_rate"]
        net_sales = feat["forecast_sales"].iat[i] * (1 - rate_c)
        cf = [-candidates["capex"].iat[i]] + [net_sales * margin] * years
        rows.append({"cannibalisation_rate": round(rate_c, 3), "net_new_sales": round(net_sales, -2),
                     "npv": round(npv(cf, rate), -2),
                     "payback_years": round(candidates["capex"].iat[i] / (net_sales * margin), 1)})
    out = pd.concat([feat.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return out.sort_values("npv", ascending=False).reset_index(drop=True)

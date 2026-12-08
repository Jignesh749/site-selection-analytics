"""Synthetic GTA-like market: census blocks, existing stores, competitors and candidate sites.
All data is simulated; no real store locations are used."""
import numpy as np
import pandas as pd

CENTRE = (43.70, -79.40)


def make_market(seed: int = 7, n_blocks: int = 1500, n_stores: int = 60, n_comp: int = 90,
                n_candidates: int = 25):
    rng = np.random.default_rng(seed)
    # population blocks clustered around a few "nodes" (downtown, suburbs)
    nodes = np.array([[43.65, -79.38], [43.77, -79.26], [43.77, -79.41], [43.59, -79.64], [43.86, -79.34]])
    which = rng.integers(0, len(nodes), n_blocks)
    lat = nodes[which, 0] + rng.normal(0, 0.035, n_blocks)
    lon = nodes[which, 1] + rng.normal(0, 0.05, n_blocks)
    pop = rng.lognormal(6.6, 0.5, n_blocks).round()
    income = rng.normal(82000, 18000, n_blocks).clip(35000, 200000).round(-2)
    daytime = (rng.lognormal(5.5, 1.0, n_blocks) * (which == 0) * 3 + rng.lognormal(4.5, 0.8, n_blocks)).round()
    blocks = pd.DataFrame({"block_id": range(n_blocks), "lat": lat, "lon": lon, "population": pop,
                           "median_income": income, "daytime_workers": daytime})
    blocks["qsr_spend"] = (blocks["population"] * 0.9 + blocks["daytime_workers"] * 0.6) * 260  # $/yr

    def pts(n, prefix):
        idx = rng.choice(n_blocks, n, replace=False)
        p = blocks.loc[idx, ["lat", "lon"]].reset_index(drop=True)
        p["lat"] += rng.normal(0, 0.004, n)
        p["lon"] += rng.normal(0, 0.004, n)
        p.insert(0, f"{prefix}_id", [f"{prefix[0].upper()}{i:03d}" for i in range(n)])
        return p

    stores = pts(n_stores, "store")
    stores["drive_thru"] = rng.random(n_stores) < 0.7
    stores["seats"] = rng.integers(0, 60, n_stores)
    stores["attractiveness"] = 1.0 + 0.4 * stores["drive_thru"] + stores["seats"] / 100
    competitors = pts(n_comp, "comp")
    competitors["attractiveness"] = rng.uniform(0.7, 1.3, n_comp)
    candidates = pts(n_candidates, "cand")
    candidates["drive_thru"] = rng.random(n_candidates) < 0.6
    candidates["seats"] = rng.integers(0, 60, n_candidates)
    candidates["attractiveness"] = 1.0 + 0.4 * candidates["drive_thru"] + candidates["seats"] / 100
    candidates["capex"] = rng.normal(1_400_000, 200_000, n_candidates).round(-3) + 300_000 * candidates["drive_thru"]
    return blocks, stores, competitors, candidates


def simulate_store_sales(feat: pd.DataFrame, seed: int = 7) -> pd.Series:
    """Ground-truth annual sales for existing stores (used to train the forecast model)."""
    rng = np.random.default_rng(seed + 1)
    s = (900_000 + 18 * feat["pop_3km"] + 9 * feat["daytime_3km"] + 3.0 * (feat["avg_income"] - 80000)
         - 45_000 * feat["competitors_3km"] + 280_000 * feat["drive_thru"] + 2_500 * feat["seats"]
         + 60_000 * np.minimum(feat["nearest_own_store_km"], 4))
    return (s * rng.lognormal(0, 0.08, len(feat))).clip(400_000).round(-2)

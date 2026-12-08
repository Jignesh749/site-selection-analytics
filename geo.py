"""Spatial helpers: haversine distance, trade-area aggregation and Huff gravity model."""
import numpy as np
import pandas as pd

R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


def distance_matrix(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Rows of a (lat, lon) x rows of b (lat, lon) distance matrix in km."""
    return haversine_km(a["lat"].values[:, None], a["lon"].values[:, None],
                        b["lat"].values[None, :], b["lon"].values[None, :])


def trade_area_features(sites: pd.DataFrame, blocks: pd.DataFrame, competitors: pd.DataFrame,
                        stores: pd.DataFrame, radius_km: float = 3.0) -> pd.DataFrame:
    """Population, households income and competition inside a radius around each site."""
    d_blocks = distance_matrix(sites, blocks)
    inside = d_blocks <= radius_km
    pop = inside @ blocks["population"].values
    inc = np.where(pop > 0, (inside * blocks["population"].values) @ blocks["median_income"].values
                   / np.maximum(pop, 1), 0)
    daytime = inside @ blocks["daytime_workers"].values
    d_comp = distance_matrix(sites, competitors)
    d_own = distance_matrix(sites, stores)
    d_own = np.where(d_own < 1e-6, np.inf, d_own)  # ignore self-distance
    out = sites.copy()
    out[f"pop_{radius_km:g}km"] = pop
    out["avg_income"] = inc.round(0)
    out[f"daytime_{radius_km:g}km"] = daytime
    out[f"competitors_{radius_km:g}km"] = (d_comp <= radius_km).sum(axis=1)
    out["nearest_competitor_km"] = d_comp.min(axis=1).round(2)
    out["nearest_own_store_km"] = d_own.min(axis=1).round(2)
    return out


def huff_probabilities(blocks: pd.DataFrame, outlets: pd.DataFrame, attractiveness: np.ndarray,
                       beta: float = 2.0) -> np.ndarray:
    """Huff model: P(block i shops at outlet j) = A_j / d_ij^beta normalised over j."""
    d = np.maximum(distance_matrix(blocks, outlets), 0.2)
    u = attractiveness[None, :] / d ** beta
    return u / u.sum(axis=1, keepdims=True)


def cannibalisation(blocks, stores, competitors, candidate, beta=2.0, spend_col="qsr_spend"):
    """Expected sales a candidate takes from existing own stores (Huff before vs after)."""
    comp = competitors[["lat", "lon"]].assign(attr=competitors["attractiveness"])
    own = stores[["lat", "lon"]].assign(attr=stores["attractiveness"])
    before = pd.concat([own, comp], ignore_index=True)
    after = pd.concat([own, comp, candidate[["lat", "lon"]].assign(attr=candidate["attractiveness"])],
                      ignore_index=True)
    p0 = huff_probabilities(blocks, before, before["attr"].values, beta)
    p1 = huff_probabilities(blocks, after, after["attr"].values, beta)
    spend = blocks[spend_col].values[:, None]
    n_own = len(stores)
    own_before = (p0[:, :n_own] * spend).sum(axis=0)
    own_after = (p1[:, :n_own] * spend).sum(axis=0)
    new_sales = (p1[:, -1] * spend[:, 0]).sum()
    lost = own_before - own_after
    return {"candidate_sales": float(new_sales), "own_store_loss": float(lost.sum()),
            "net_new": float(new_sales - lost.sum()),
            "cannibalisation_rate": float(lost.sum() / new_sales) if new_sales else 0.0,
            "loss_by_store": lost}

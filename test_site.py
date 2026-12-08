import numpy as np
import pandas as pd

from data import make_market, simulate_store_sales
from geo import haversine_km, huff_probabilities, trade_area_features, cannibalisation
from model import fit_forecast, npv


def test_haversine_known_distance():
    # Toronto Union Station to Pearson airport is roughly 22-23 km
    d = haversine_km(43.6453, -79.3806, 43.6777, -79.6248)
    assert 19 < d < 23


def test_huff_rows_sum_to_one():
    blocks, stores, comp, _ = make_market(n_blocks=50, n_stores=5, n_comp=5, n_candidates=2)
    p = huff_probabilities(blocks, stores, stores["attractiveness"].values)
    assert np.allclose(p.sum(axis=1), 1)


def test_cannibalisation_between_zero_and_one():
    blocks, stores, comp, cands = make_market(n_blocks=200, n_stores=10, n_comp=10, n_candidates=3)
    c = cannibalisation(blocks, stores, comp, cands.iloc[[0]])
    assert 0 <= c["cannibalisation_rate"] <= 1
    assert c["own_store_loss"] >= 0


def test_forecast_beats_naive_mean():
    blocks, stores, comp, _ = make_market()
    f = trade_area_features(stores, blocks, comp, stores)
    y = simulate_store_sales(f)
    _, scores, _ = fit_forecast(f, y)
    naive = float(np.mean(np.abs(y - y.mean()) / y))
    assert min(scores.values()) < naive


def test_npv_simple():
    assert abs(npv([-100, 110], rate=0.10)) < 1e-9

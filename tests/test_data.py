"""`data.py` sin red: el orden de las columnas es el pedido, no el alfabético de yfinance."""

import numpy as np
import pandas as pd

import data


def test_prices_come_back_in_the_requested_ticker_order(monkeypatch):
    index = pd.bdate_range("2026-01-05", periods=3)
    alphabetical = pd.DataFrame({"AIR.PA": [1.0, 2, 3], "IBE.MC": [10.0, 11, 12], "SAN.MC": [5.0, 6, 7]}, index=index)
    raw = pd.concat({"Close": alphabetical}, axis=1)
    monkeypatch.setattr(data.yf, "download", lambda *args, **kwargs: raw)

    prices = data.download_prices(["SAN.MC", "IBE.MC", "AIR.PA"])

    assert list(prices.columns) == ["SAN.MC", "IBE.MC", "AIR.PA"]
    assert prices["SAN.MC"].tolist() == [5.0, 6, 7]


def test_log_returns_keep_the_requested_order(monkeypatch):
    index = pd.bdate_range("2026-01-05", periods=3)
    raw = pd.concat({"Close": pd.DataFrame({"^GSPC": [100.0, 101, 102], "^IBEX": [50.0, 49, 51]}, index=index)}, axis=1)
    monkeypatch.setattr(data.yf, "download", lambda *args, **kwargs: raw)

    returns = data.get_returns(["^IBEX", "^GSPC"])

    assert list(returns.columns) == ["^IBEX", "^GSPC"]
    assert returns["^IBEX"].iloc[0] == np.log(49 / 50)

"""Prueba de humo: gráficos y dashboard se generan en una carpeta temporal con activos sintéticos."""

import numpy as np
import pytest

import dashboard
import visualize
from markowitz import (
    efficient_frontier,
    equal_weight_portfolio,
    max_sharpe_portfolio,
    min_variance_portfolio,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)

NAMES = ["Alfa", "Beta", "Gamma"]
MU = np.array([0.05, 0.08, 0.11])
SIGMA = np.diag([0.15, 0.20, 0.28]) @ (np.full((3, 3), 0.25) + 0.75 * np.eye(3)) @ np.diag([0.15, 0.20, 0.28])
BENCHMARKS = {"Índice de prueba": (0.17, 0.07)}


def _metrics(weights: np.ndarray) -> dict:
    return {
        "return": portfolio_return(weights, MU),
        "vol": portfolio_volatility(weights, SIGMA),
        "sharpe": sharpe_ratio(weights, MU, SIGMA),
    }


@pytest.fixture(scope="module")
def portfolios():
    return (
        efficient_frontier(MU, SIGMA, n_points=10),
        min_variance_portfolio(MU, SIGMA),
        max_sharpe_portfolio(MU, SIGMA),
        equal_weight_portfolio(3),
    )


def test_the_two_charts_are_written(portfolios, tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    frontier, min_var, max_sharpe, equal = portfolios

    visualize.plot_efficient_frontier(NAMES, MU, SIGMA, frontier, min_var, max_sharpe, equal, BENCHMARKS)
    visualize.plot_portfolio_weights(NAMES, min_var, max_sharpe, equal)

    assert len(list(tmp_path.glob("*.png"))) == 2


def test_the_dashboard_is_a_single_html_file(portfolios, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)
    frontier, min_var, max_sharpe, equal = portfolios

    path = dashboard.build_dashboard(
        NAMES, MU, SIGMA, frontier, min_var, max_sharpe, equal, BENCHMARKS,
        _metrics(min_var), _metrics(max_sharpe), _metrics(equal),
    )

    assert path == tmp_path / "dashboard.html"
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html>")

"""Tests de `markowitz.py`: cada cartera óptima contra su fórmula cerrada (cuando existe)
y contra miles de carteras aleatorias que nunca deben mejorarla."""

import numpy as np
import pandas as pd
import pytest

from markowitz import (
    annualize_mean_cov,
    efficient_frontier,
    equal_weight_portfolio,
    max_sharpe_portfolio,
    min_variance_portfolio,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)

RISK_FREE = 0.02

# Cinco activos sintéticos: volatilidades del 12% al 30% y correlación común de 0.3.
VOLS = np.array([0.12, 0.16, 0.20, 0.25, 0.30])
MU = np.array([0.05, 0.065, 0.08, 0.10, 0.12])
CORR = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
SIGMA = np.outer(VOLS, VOLS) * CORR


def _random_long_only_portfolios(n: int = 5_000, seed: int = 0) -> np.ndarray:
    """Carteras aleatorias sin posiciones cortas cuyos pesos suman 1."""
    return np.random.default_rng(seed).dirichlet(np.ones(len(MU)), size=n)


def _two_assets(rho: float) -> np.ndarray:
    s1, s2 = 0.20, 0.30
    return np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])


# ------------------------------------------------------ piezas básicas
def test_mean_and_covariance_are_those_of_simple_returns_scaled_by_252():
    log_returns = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.00], "B": [0.00, 0.01, -0.01, 0.02]})
    simple = np.exp(log_returns) - 1

    mu, sigma = annualize_mean_cov(log_returns)

    assert mu == pytest.approx(simple.mean().to_numpy() * 252)
    assert sigma == pytest.approx(simple.cov().to_numpy() * 252)
    assert np.allclose(sigma, sigma.T)


def test_the_portfolio_return_from_mu_is_the_mean_return_of_the_actual_portfolio():
    """O3: con mu de retornos simples, w' * mu es exactamente el retorno medio (x 252) de la
    cartera que rebalancea a w cada día. Con mu de retornos log no lo es."""
    rng = np.random.default_rng(3)
    log_returns = pd.DataFrame(rng.normal(0.0004, 0.02, size=(1_000, 3)), columns=list("ABC"))
    weights = np.array([0.5, 0.3, 0.2])
    portfolio = (np.exp(log_returns) - 1) @ weights

    mu, sigma = annualize_mean_cov(log_returns)

    assert portfolio_return(weights, mu) == pytest.approx(portfolio.mean() * 252, rel=1e-12)
    assert portfolio_volatility(weights, sigma) == pytest.approx(portfolio.std() * np.sqrt(252), rel=1e-12)
    log_mu = log_returns.mean().to_numpy() * 252
    assert abs(portfolio_return(weights, log_mu) - portfolio.mean() * 252) > 0.02


def test_portfolio_return_and_volatility_match_the_two_asset_formulas():
    weights, sigma = np.array([0.6, 0.4]), _two_assets(rho=0.4)

    # sigma_p^2 = w1^2 s1^2 + w2^2 s2^2 + 2 w1 w2 rho s1 s2
    variance = 0.6**2 * 0.20**2 + 0.4**2 * 0.30**2 + 2 * 0.6 * 0.4 * 0.4 * 0.20 * 0.30

    assert portfolio_return(weights, np.array([0.08, 0.12])) == pytest.approx(0.6 * 0.08 + 0.4 * 0.12)
    assert portfolio_volatility(weights, sigma) == pytest.approx(np.sqrt(variance))


def test_with_perfect_correlation_volatility_is_the_weighted_average_and_otherwise_lower():
    weights = np.array([0.5, 0.5])

    assert portfolio_volatility(weights, _two_assets(rho=1.0)) == pytest.approx(0.25)
    assert portfolio_volatility(weights, _two_assets(rho=0.3)) < 0.25  # diversificación


def test_equal_weight_portfolio_and_sharpe_ratio():
    weights = equal_weight_portfolio(5)
    expected = (portfolio_return(weights, MU) - RISK_FREE) / portfolio_volatility(weights, SIGMA)

    assert weights == pytest.approx([0.2] * 5)
    assert sharpe_ratio(weights, MU, SIGMA, RISK_FREE) == pytest.approx(expected)


# ------------------------------------------------------ mínima varianza
@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.4])
def test_min_variance_of_two_assets_matches_the_closed_form(rho):
    # Mismo contraste que el bloque __main__ de markowitz.py, para varias correlaciones.
    s1, s2 = 0.20, 0.30
    closed_form = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)

    weights = min_variance_portfolio(np.array([0.08, 0.12]), _two_assets(rho))

    assert weights == pytest.approx([closed_form, 1 - closed_form], abs=1e-6)


def test_min_variance_matches_the_matrix_closed_form_when_no_weight_is_negative():
    # Sin restricción de signo: w = Sigma^-1 1 / (1' Sigma^-1 1). Con correlación baja (0.1)
    # todos los pesos salen positivos, la restricción long-only no actúa y ambas soluciones
    # deben coincidir. (Con la correlación 0.3 de SIGMA la fórmula vendería el activo más volátil.)
    sigma = np.outer(VOLS, VOLS) * (np.full((5, 5), 0.1) + 0.9 * np.eye(5))
    inverse_times_ones = np.linalg.solve(sigma, np.ones(5))
    closed_form = inverse_times_ones / inverse_times_ones.sum()
    assert (closed_form > 0).all()

    weights = min_variance_portfolio(MU, sigma)

    # O2: con ftol = 1e-12 el optimizador llega a los pesos exactos, no solo a la volatilidad.
    assert portfolio_volatility(weights, sigma) == pytest.approx(portfolio_volatility(closed_form, sigma), rel=1e-9)
    assert weights == pytest.approx(closed_form, abs=1e-6)


def test_uncorrelated_assets_are_weighted_by_the_inverse_of_their_variance():
    sigma = np.diag(VOLS**2)
    expected = (1 / VOLS**2) / (1 / VOLS**2).sum()

    weights = min_variance_portfolio(MU, sigma)

    assert portfolio_volatility(weights, sigma) == pytest.approx(portfolio_volatility(expected, sigma), rel=1e-9)
    assert weights == pytest.approx(expected, abs=1e-5)  # antes, con la tolerancia por defecto: 0.015


def test_no_random_portfolio_has_less_volatility_than_the_min_variance_one():
    best = portfolio_volatility(min_variance_portfolio(MU, SIGMA), SIGMA)
    others = [portfolio_volatility(w, SIGMA) for w in _random_long_only_portfolios()]

    assert best <= min(others) + 1e-9
    assert best < VOLS.min()  # diversificar mejora incluso al activo menos volátil


def test_min_variance_ignores_expected_returns():
    assert min_variance_portfolio(MU, SIGMA) == pytest.approx(min_variance_portfolio(MU[::-1].copy(), SIGMA), abs=1e-6)


def test_the_long_only_constraint_binds_when_the_closed_form_would_go_short():
    # Dos activos casi idénticos salvo en volatilidad: la solución libre vendería el peor.
    sigma = np.array([[0.04, 0.059], [0.059, 0.09]])  # correlación 0.983
    unconstrained = np.linalg.solve(sigma, np.ones(2))
    unconstrained /= unconstrained.sum()
    assert unconstrained[1] < 0

    weights = min_variance_portfolio(np.array([0.08, 0.12]), sigma)

    assert weights == pytest.approx([1.0, 0.0], abs=1e-6)


# ----------------------------------------------------------- frontera
@pytest.fixture(scope="module")
def frontier() -> pd.DataFrame:
    return efficient_frontier(MU, SIGMA, n_points=25)


def _weights(frontier: pd.DataFrame) -> np.ndarray:
    return frontier[[f"w_{i}" for i in range(5)]].to_numpy()


def test_frontier_runs_from_the_min_variance_portfolio_to_the_best_single_asset(frontier):
    min_variance = min_variance_portfolio(MU, SIGMA)

    assert len(frontier) == 25
    assert frontier["target_return"].iloc[0] == pytest.approx(portfolio_return(min_variance, MU))
    assert frontier["volatility"].iloc[0] == pytest.approx(portfolio_volatility(min_variance, SIGMA), abs=1e-5)
    assert frontier["target_return"].iloc[-1] == pytest.approx(MU.max())
    assert _weights(frontier)[-1] == pytest.approx([0, 0, 0, 0, 1], abs=1e-5)  # todo en el de mayor retorno


def test_every_frontier_portfolio_is_valid_and_hits_its_target_return(frontier):
    weights = _weights(frontier)

    assert weights.sum(axis=1) == pytest.approx(1.0, abs=1e-6)
    assert (weights >= -1e-8).all() and (weights <= 1 + 1e-8).all()
    assert weights @ MU == pytest.approx(frontier["target_return"].to_numpy(), abs=1e-6)
    assert np.sqrt(np.einsum("ij,jk,ik->i", weights, SIGMA, weights)) == pytest.approx(
        frontier["volatility"].to_numpy(), abs=1e-9
    )


def test_more_return_always_costs_more_risk_along_the_frontier(frontier):
    assert (np.diff(frontier["volatility"]) > 0).all()


def test_no_random_portfolio_lies_above_the_frontier(frontier):
    # Para el retorno de cada cartera aleatoria, la frontera ofrece igual o menos riesgo.
    portfolios = _random_long_only_portfolios()
    returns = portfolios @ MU
    vols = np.sqrt(np.einsum("ij,jk,ik->i", portfolios, SIGMA, portfolios))
    on_range = returns >= frontier["target_return"].iloc[0]

    frontier_vol = np.interp(returns[on_range], frontier["target_return"], frontier["volatility"])

    assert (vols[on_range] >= frontier_vol - 1e-4).all()


# -------------------------------------------------------- máximo Sharpe
def test_max_sharpe_matches_the_tangency_closed_form_when_no_weight_is_negative():
    # Cartera tangente sin restricción de signo: w proporcional a Sigma^-1 (mu - rf).
    raw = np.linalg.solve(SIGMA, MU - RISK_FREE)
    closed_form = raw / raw.sum()
    assert (closed_form > 0).all()

    assert max_sharpe_portfolio(MU, SIGMA, RISK_FREE) == pytest.approx(closed_form, abs=1e-6)


def test_nothing_beats_the_sharpe_ratio_of_the_max_sharpe_portfolio(frontier):
    best = sharpe_ratio(max_sharpe_portfolio(MU, SIGMA, RISK_FREE), MU, SIGMA, RISK_FREE)
    random_best = max(sharpe_ratio(w, MU, SIGMA, RISK_FREE) for w in _random_long_only_portfolios())
    frontier_best = max(sharpe_ratio(w, MU, SIGMA, RISK_FREE) for w in _weights(frontier))

    assert best >= random_best - 1e-6
    assert best >= frontier_best - 1e-6
    assert best > sharpe_ratio(equal_weight_portfolio(5), MU, SIGMA, RISK_FREE)


def test_max_sharpe_weights_are_a_valid_long_only_portfolio():
    weights = max_sharpe_portfolio(MU, SIGMA, RISK_FREE)

    assert weights.sum() == pytest.approx(1.0, abs=1e-8)
    assert (weights >= -1e-8).all()


def test_a_higher_risk_free_rate_moves_the_tangency_portfolio_towards_riskier_assets():
    low = max_sharpe_portfolio(MU, SIGMA, 0.0)
    high = max_sharpe_portfolio(MU, SIGMA, 0.04)

    assert portfolio_volatility(high, SIGMA) > portfolio_volatility(low, SIGMA)

"""The rolling exposure charts: what they plot, and what a neutral book renders as."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from conftest import _benchmark, _returns

from quantstats.plotting.wrappers import rolling_exposure
from quantstats.reports import _exposure_window, html


def _dollar_neutral(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Demeaned weights, as a dollar-neutralizer leaves them: rows sum to residue."""
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(len(index), 300))
    raw -= raw.mean(axis=1, keepdims=True)
    raw /= np.abs(raw).sum(axis=1, keepdims=True)
    return pd.DataFrame(raw, index=index, columns=[f"T{i}" for i in range(300)])


def test_dollar_neutral_weights_sum_to_residue_not_zero():
    weights = _dollar_neutral(pd.date_range("2021-01-01", periods=200, freq="D"))
    sums = weights.sum(axis="columns")
    assert (sums != 0.0).any()
    assert sums.abs().max() < 1e-12


def test_a_dollar_neutral_book_has_exactly_zero_net_exposure():
    weights = _dollar_neutral(pd.date_range("2021-01-01", periods=200, freq="D"))
    exposure = rolling_exposure(weights, period=7, net_or_gross="net").dropna()
    assert (exposure == 0.0).all()


def test_a_real_net_exposure_survives_the_residue_snap():
    index = pd.date_range("2021-01-01", periods=30, freq="D")
    weights = pd.DataFrame({"A": 0.6, "B": -0.5}, index=index)
    exposure = rolling_exposure(weights, period=1, net_or_gross="net")
    np.testing.assert_allclose(exposure, 0.1)


def test_rolling_exposure_is_the_mean_over_its_period():
    index = pd.date_range("2021-01-01", periods=28, freq="D")
    net = np.tile([0.0, 1.0], 14)
    weights = pd.DataFrame({"A": net, "B": 0.0}, index=index)
    exposure = rolling_exposure(weights, period=7, net_or_gross="net")
    expected = pd.Series(net, index=index).rolling(7).mean()
    pd.testing.assert_series_equal(exposure, expected, check_names=False)


def test_gross_exposure_sums_absolute_weights():
    index = pd.date_range("2021-01-01", periods=10, freq="D")
    weights = pd.DataFrame({"A": 0.6, "B": -0.5}, index=index)
    exposure = rolling_exposure(weights, period=1, net_or_gross="gross")
    np.testing.assert_allclose(exposure, 1.1)


@pytest.mark.parametrize(
    ("periods_per_year", "expected"),
    [(365, 7), (24 * 365, 24 * 7), (12, 7)],
)
def test_the_exposure_window_is_a_week_of_rows(periods_per_year: int, expected: int):
    """The charts are sampled weekly: a shorter window plots one arbitrary day."""
    assert _exposure_window(periods_per_year) == expected


def _chart(page: str, div: str) -> str:
    start = page.index(f'<div id="{div}">')
    return page[start : page.index("</svg>", start)]


def test_a_neutral_book_renders_no_signed_zero_ticks(tmp_path: Path):
    """Autoscaled to float residue, every net-chart tick read "0.00" or "-0.00"."""
    returns = _returns()
    path = tmp_path / "neutral.html"
    html(
        returns=returns,
        benchmark=_benchmark(returns),
        weights=_dollar_neutral(returns.index),
        title="neutral",
        periods_per_year=365,
    ).write_html(str(path))
    chart = _chart(path.read_text(), "rolling_net_exposure")
    ticks = re.findall(r"<text[^>]*>([^<]+)</text>", chart)
    assert "-0.00" not in ticks
    assert len(ticks) == len(set(ticks))
    assert "(1 Week)" in chart

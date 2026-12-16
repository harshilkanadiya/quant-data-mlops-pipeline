"""
for this file we will make up tests where we klnow the fees the return 
everything and then we willl test the backtest
"""

import math
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from src.backtest.backtest import (
    add_positions, add_returns, max_drawdown, portfolio_returns, run_backtest, summarize, total_return,
)

FEE = 0.001
START = datetime(2024, 1, 1, tzinfo=timezone.utc)

def make_predictions(p_up: list[float], moves: list[float], symbol: str = "BTCUSDT") -> pl.DataFrame:
    """One coin, one model, one hour per value. moves are simple returns (0.01 = +1%)."""
    return pl.DataFrame({
        "window": "expanding",
        "model": "lightgbm",
        "symbol": symbol,
        "time": [START + timedelta(hours=h) for h in range(len(p_up))],
        "p_up": p_up,
        "future_return": [math.log(1 + m) for m in moves],
    })


def trade(p_up, moves, threshold=0.5, fee_rate=FEE):
    return add_returns(add_positions(make_predictions(p_up, moves), threshold), fee_rate)


# ---------- decisions and fees ----------

def test_position_needs_p_up_strictly_above_the_threshold():
    rows = add_positions(make_predictions([0.6, 0.5, 0.4], [0, 0, 0]), threshold=0.5)
    assert rows["position"].to_list() == [1, 0, 0]


def test_fee_is_paid_only_when_buying_or_selling():
    rows = trade([0.6, 0.6, 0.6, 0.4, 0.4], [0.0] * 5)        # buy, hold, hold, sell, stay out
    assert rows["fee"].to_list() == [FEE, 0, 0, FEE, 0]
    assert rows["entry"].to_list() == [True, False, False, False, False]


def test_holding_earns_the_market_move_minus_fees():
    rows = trade([0.6, 0.6, 0.4], [0.02, -0.01, 0.05])
    assert rows["market_return"].to_list() == pytest.approx([0.02, -0.01, 0.05])
    assert rows["strategy_return"].to_list() == pytest.approx([0.02 - FEE, -0.01, -FEE])  # sold before the +5%


def test_every_coin_starts_in_cash():
    btc = make_predictions([0.6, 0.6], [0, 0], "BTCUSDT")
    eth = make_predictions([0.6, 0.6], [0, 0], "ETHUSDT")
    rows = add_returns(add_positions(pl.concat([btc, eth]).sort("symbol", "time"), 0.5), FEE)
    assert rows.filter(pl.col("entry"))["symbol"].sort().to_list() == ["BTCUSDT", "ETHUSDT"]

# ---------- account and metrics ----------

def test_account_return_is_the_average_of_the_two_coins():
    btc = make_predictions([0.6], [0.02], "BTCUSDT")
    eth = make_predictions([0.4], [0.04], "ETHUSDT")
    account = portfolio_returns(add_returns(add_positions(pl.concat([btc, eth]), 0.5), FEE))
    row = account.row(0, named=True)
    assert row["strategy"] == pytest.approx((0.02 - FEE + 0.0) / 2)
    assert row["buy_and_hold"] == pytest.approx((0.02 + 0.04) / 2)
    assert row["exposure"] == 0.5


def test_total_return_compounds():
    returns = pl.DataFrame({"r": [0.10, -0.10, 0.05]})
    assert returns.select(total_return(pl.col("r"))).item() == pytest.approx(1.10 * 0.90 * 1.05 - 1)


def test_max_drawdown_is_the_worst_fall_from_a_peak():
    returns = pl.DataFrame({"r": [0.10, -0.20, 0.05, 0.30, -0.10]})
    assert returns.select(max_drawdown(pl.col("r"))).item() == pytest.approx(-0.20)


def test_a_strategy_that_never_trades_makes_nothing_and_pays_nothing():
    summary = run_backtest(make_predictions([0.1] * 24, [0.01] * 24), thresholds=[0.5])
    row = summary.row(0, named=True)
    assert row["total_return"] == 0.0
    assert row["trades"] == 0
    assert row["hold_return"] == pytest.approx(1.01 ** 24 - 1)


def test_fees_turn_a_small_edge_into_a_loss():
    p_up = [0.6, 0.4] * 50                      # buy and sell every other hour
    moves = [0.0015, 0.0] * 50                  # +0.15% while holding: right, but smaller than 0.2% fees
    with_fees = run_backtest(make_predictions(p_up, moves), thresholds=[0.5])
    no_fees = run_backtest(make_predictions(p_up, moves), thresholds=[0.5], fee_rate=0.0)
    assert no_fees["total_return"].item() > 0
    assert with_fees["total_return"].item() < 0
    assert with_fees["trades"].item() == 50



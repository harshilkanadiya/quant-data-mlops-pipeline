"""
for this file we are writing the backtest logic where we will add positions
,add returns, portfolio return, add fees, summarize and run our models
Rule (long-only Binance spot): at the start of each hour, hold the coin for
that hour if P(up) > threshold, otherwise stay in cash.
"""

import logging
import math

import polars as pl

from src.features.dataset import FEE_RATE
from src.models.evaluate import RESULTS_DIR

log = logging.getLogger("backtest")

PREDICTIONS_FILE = RESULTS_DIR / "walk_forward_predictions.parquet"
SUMMARY_FILE = RESULTS_DIR / "backtest_summary.csv"
THRESHOLDS = [0.40, 0.45, 0.50, 0.55]
HOURS_PER_YEAR = 24 * 365
RUN = ["window", "model", "threshold"]


def load_predictions(path=PREDICTIONS_FILE) -> pl.DataFrame:
    return pl.read_parquet(path).sort("window", "model", "symbol", "time")

def add_positions(predictions: pl.DataFrame, threshold: float) -> pl.DataFrame:
    return predictions.with_columns(
        pl.lit(threshold).alias("threshold"),
        (pl.col("p_up") > threshold).cast(pl.Int8).alias("position"),
    )

def add_returns(df: pl.DataFrame, fee_rate: float = FEE_RATE) -> pl.DataFrame:
    position = pl.col("position")
    previous = position.shift(1, fill_value=0).over(*RUN, "symbol")
    return df.with_columns(
        (pl.col("future_return").exp() - 1).alias("market_return"),
        ((position - previous).abs() * fee_rate).alias("fee"),
        ((position == 1) & (previous == 0)).alias("entry"),
    ).with_columns(
        (position * pl.col("market_return") - pl.col("fee")).alias("strategy_return"),
    )

def portfolio_returns(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by(*RUN, "time")
        .agg(
            pl.col("strategy_return").mean().alias("strategy"),
            pl.col("market_return").mean().alias("buy_and_hold"),
            pl.col("position").mean().alias("exposure"),
            pl.col("entry").sum().alias("entries"),
        )
        .sort(*RUN, "time")
    )

def total_return(r: pl.Expr) -> pl.Expr:
    return (1 + r).product() - 1


def sharpe(r: pl.Expr) -> pl.Expr:
    return r.mean() / r.std() * math.sqrt(HOURS_PER_YEAR)


def max_drawdown(r: pl.Expr) -> pl.Expr:
    equity = (1 + r).cum_prod()
    return (equity / equity.cum_max() - 1).min()


def summarize(portfolio: pl.DataFrame) -> pl.DataFrame:
    strategy, hold = pl.col("strategy"), pl.col("buy_and_hold")
    return (
        portfolio.group_by(RUN)
        .agg(
            total_return(strategy).alias("total_return"),
            sharpe(strategy).alias("sharpe"),
            max_drawdown(strategy).alias("max_drawdown"),
            pl.col("exposure").mean().alias("time_in_market"),
            pl.col("entries").sum().alias("trades"),
            total_return(hold).alias("hold_return"),
            sharpe(hold).alias("hold_sharpe"),
            max_drawdown(hold).alias("hold_drawdown"),
        )
        .sort(RUN)
    )

def run_backtest(predictions, thresholds=THRESHOLDS, fee_rate=FEE_RATE) -> pl.DataFrame:
    trades = pl.concat([add_returns(add_positions(predictions, t), fee_rate) for t in thresholds])
    return summarize(portfolio_returns(trades))


def main() -> None:
    predictions = load_predictions()
    with_fees = run_backtest(predictions)
    no_fees = run_backtest(predictions, fee_rate=0.0).select(
        *RUN, pl.col("total_return").alias("return_before_fees")
    )
    summary = with_fees.join(no_fees, on=RUN)
    summary.write_csv(SUMMARY_FILE)
    log.info("saved %d backtest runs to %s", summary.height, SUMMARY_FILE)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=220):
        print(summary.filter(pl.col("model").is_in(["logreg", "lightgbm", "xgboost"])).select(
            *RUN, "return_before_fees", "total_return", "hold_return",
            "sharpe", "max_drawdown", "time_in_market", "trades",
        ))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()

    


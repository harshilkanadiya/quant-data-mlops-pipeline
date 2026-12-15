"""
for this we use walk forward validation: where model is trained only on past
and tested on the period that follow, again and again like live

    fold 1: train 2017-08 .. 2021-12 | test 2022-01 .. 2022-06
    fold 2: train 2017-08 .. 2022-06 | test 2022-07 .. 2022-12

we also use purge where we cut a gap before test block so no training lable 
can see the test-period price, there is also a thing called emargo if i forget
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import polars as pl

from src.features.dataset import HORIZON_MINUTES

FIRST_TEST_START = datetime(2022, 1, 1, tzinfo=timezone.utc)
TEST_MONTHS = 6
PURGE = timedelta(minutes=HORIZON_MINUTES)

@dataclass(frozen=True)
class Fold:
    number: int
    train_start: datetime | None   # None = use all history (expanding window)
    train_end: datetime            # train rows: time < train_end
    test_start: datetime
    test_end: datetime             # test rows: test_start <= time < test_end


def add_months(moment: datetime, months: int) -> datetime:
    month_index = moment.month - 1 + months
    return moment.replace(year=moment.year + month_index // 12, month=month_index % 12 + 1)

def walk_forward_folds(
    df: pl.DataFrame,
    first_test_start: datetime = FIRST_TEST_START,
    test_months: int = TEST_MONTHS,
    train_years: int | None = None,
) -> list[Fold]:
    data_end = df["time"].max()
    folds = []
    test_start = first_test_start
    while test_start <= data_end:
        test_end = add_months(test_start, test_months)
        train_start = add_months(test_start, -12 * train_years) if train_years else None
        folds.append(Fold(len(folds) + 1, train_start, test_start - PURGE, test_start, test_end))
        test_start = test_end
    return folds


def split_fold(df: pl.DataFrame, fold: Fold) -> tuple[pl.DataFrame, pl.DataFrame]:
    time = pl.col("time")
    train = df.filter(time < fold.train_end)
    if fold.train_start is not None:
        train = train.filter(time >= fold.train_start)
    test = df.filter((time >= fold.test_start) & (time < fold.test_end))
    return train, test




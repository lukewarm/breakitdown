"""Each metric's own minimum sample, and withholding small groups of users with ``suppress_below``."""

import numpy as np
import pandas as pd
import pytest

from breakitdown import Binary, Count, Experiment, MeanRatio, MetricTable, Quantile, compare
from . import reference as ref

FLOOR = 50


@pytest.fixture(scope="module")
def events(spark):
    return spark.createDataFrame(ref.event_records(units=1200), ref.EVENT_SCHEMA)


@pytest.fixture(scope="module")
def results(events):
    """The same analysis without and with the floor."""
    experiment = Experiment("control", ["t1", "t2"], ref.START, ref.END, user_segments=["os", ("os", "country")],
                            expected_traffic={"control": 1, "t1": 1, "t2": 1})
    table = MetricTable(events, [Count("clicks"), Binary("clicks", name="clickers"),
                                 MeanRatio("clicks", "session_start"), Quantile("latency_ms", [0.5])], name="events")
    return experiment.analyze(table, hte_min_units=10), experiment.analyze(table, hte_min_units=10, suppress_below=FLOOR)


def small(n):
    return (n > 0) & (n < FLOOR)


def test_small_cells_are_withheld(results):
    plain, private = results[0].table, results[1].table
    small_control, small_treatment = small(plain["n_control"]), small(plain["n_treatment"])
    withheld = small_control | small_treatment
    assert withheld.any() and (~withheld).any()
    assert (private.loc[withheld, "outcome"] == "suppressed").all()
    assert private.loc[withheld, compare.SUPPRESSED_VALUES].isna().all().all()
    assert private.loc[small_control, "n_control"].isna().all()
    assert private.loc[small_treatment, "n_treatment"].isna().all()
    assert (private.loc[withheld & ~small_control, "n_control"] == plain.loc[withheld & ~small_control, "n_control"]).all()
    shown = ["n_control", "n_treatment", "value_control", "value_treatment", "diff", "pct_diff", "p_value"]
    pd.testing.assert_frame_equal(private.loc[~withheld, shown], plain.loc[~withheld, shown])
    assert (private.loc[~withheld, "outcome"] != "suppressed").all()


def test_population_and_raw_statistics_withhold_them_too(results):
    plain, private = results
    hidden = small(plain.population["n"])
    assert hidden.any()
    assert private.population.loc[hidden, "n"].isna().all()
    assert (private.population.loc[~hidden, "n"] == plain.population.loc[~hidden, "n"]).all()
    assert private.sufficient_stats == {}
    srm = private.srm()
    assert srm["p_value"].notna().any()
    assert srm.loc[srm["n_control"].isna() | srm["n_treatment"].isna(), "p_value"].isna().all()


def test_suppress_below_must_be_a_count(events):
    experiment = Experiment("control", ["t1"], ref.START, ref.END)
    with pytest.raises(ValueError, match="suppress_below"):
        experiment.analyze(MetricTable(events, [Count("clicks")]), suppress_below=0)


def test_each_metric_can_set_its_minimum_sample(events):
    experiment = Experiment("control", ["t1"], ref.START, ref.END)
    metrics = [Count("clicks"), Count("clicks", name="strict", min_units=10_000),
               Binary("clicks", name="clickers", min_events=10_000)]
    overall = experiment.analyze(MetricTable(events, metrics), daily=False).overall().set_index("metric")
    assert overall.loc["clicks", "sufficient_sample"] and not np.isnan(overall.loc["clicks", "p_value"])
    for name in ["strict", "clickers"]:
        assert not overall.loc[name, "sufficient_sample"] and np.isnan(overall.loc[name, "p_value"])
    with pytest.raises(ValueError, match="min_units"):
        Count("clicks", min_units=-1)

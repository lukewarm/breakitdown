# Changelog

## 0.4.1 (2026-12-01)

Fixed:

- With ANSI mode on, the default from Spark 4, a single value that doesn't parse (a time that isn't a
  date, or a metric value that isn't a number) failed the whole analysis. It is now NULL on every Spark
  version, as it always was without ANSI mode: such a time drops its row, and such a metric value counts
  as missing. `validate()` counts them, for string columns (and integer days). On Spark 3.3 and 3.4,
  which have no `try_to_timestamp`, a time that doesn't fit `time_format` still fails in ANSI mode.
- CI tests the oldest supported PySpark, 3.3. The job meant to cover it was installing the newest 3.x.

## 0.4.0 (2026-11-30)

Added (#2):

- `Columns(flight_resolution="first")`: a row that lists two of the experiment's flights counts in the
  one listed first, for logs where the first is the assignment. The default, `"all"`, counts it in both
  as before. `validate()` now counts the rows that list more than one of the flights.
- `Columns(flight_case_sensitive=False)`: flight names match whatever their case in the data. Results
  keep the names given to `Experiment`.
- `analyze(suppress_below=k)`: a small-cell floor. A result row where a flight has 1 to k − 1 users
  keeps only the other flight's user count; values, differences, variances and inference are withheld,
  and `outcome` is `"suppressed"`. `population` withholds such counts too, and `sufficient_stats` is
  left empty. It hides the small cells only, not what can be worked out from the others.
- Each metric's minimum sample is now a field, e.g. `Count("clicks", min_units=50)` or
  `Binary("clicks", min_events=5)`. The defaults are unchanged.

Changed:

- Lists of flights are faster to read: one substring test when the flight names share a long prefix,
  then plain string tests for each flight instead of splitting the list. Results are the same, except
  with a separator of several characters, where a flight right next to a stray one of its characters
  (`a:::b` with `::`) now matches.
- A flight name that contains `flight_separator` now raises an error. No list could name it, so it
  used to match nothing.

## 0.3.1 (2026-11-12)

Faster analyses (#1). Results don't change, apart from one edge case in flight lists, below.

- A pre-joined table is read once per analysis instead of two or three times. The population now comes
  from the cached rows, and each user's segment values are joined to the per-user rollups rather than to
  every row.
- Each per-user rollup is computed once for all user segment breakdowns, not once per breakdown.
- A flight list split on `flight_separator` runs the regex that drops spaces around flights only on
  rows that contain a space, which makes splitting several times faster. The edge case: in a row
  without a space, a tab or newline next to a separator is now kept, so that flight no longer matches.

## 0.3.0 (2026-11-10)

Added:

- `MeanRatio(numerator, denominator)`: the mean over users of each user's own numerator / denominator,
  over the users whose denominator isn't zero, tested with Welch's t-test. Its unit count is those
  users. `Ratio` stays the ratio of the totals.
- `Binary(col, min_sum=k)`: a user counts when `col` adds up to at least k, e.g. users active on two
  or more days. Without `min_sum`, `Binary` is unchanged (any positive value).
- `Experiment(exclude_multi_flight_units=...)`, see below.

Changed:

- Users seen in more than one of an experiment's flights, say in both control and treatment logs, are
  now left out of the population and the rows. Results change only for experiments that have such
  users, and `validate()` reports how many. `exclude_multi_flight_units=False` counts them in each
  flight, as before.
- A flight mapping is now filtered to exposures up to `end` before it's grouped, with a filter Spark
  can push down to the source, which matters for very large mapping tables. Users exposed before
  `start` still count. One edge case changes: a user whose mapping rows have no exposure time, apart
  from ones after `end`, now counts as exposed from the start, like a user with no exposure time at all.
- The README shows how to pass a SQL query as the mapping, to read it your own way.

## 0.2.0 (2026-11-10)

Added: one table for many experiments. A row's flight column can list every flight its user is in,
as many teams log it.

- Set `Columns(flight_separator=",")`, or any separator, for a string column. An array column is read
  as a list on its own. Spaces around each flight are ignored.
- Each experiment reads the rows that list one of its own flights and skips the rest. A row that lists
  two of them counts in both, and `Experiment.validate()` reports it.
- Rows that name none of the experiment's flights are dropped with a cheap text test before splitting.
- One flight per row stays the default: an exact match that Spark pushes down to the source, so it
  still skips other flights' files and partitions.

Also: the package metadata links to the author's homepage, https://maxhe.org/.

## 0.1.1 (2026-11-06)

Fixed: in pre-joined tables, a user whose segment value changed between rows (say, `os` recorded per
event for someone with two devices) was split into one unit per value. That also changed the overall
results, not just the breakdown.

- Every user now gets exactly one value per user segment column: the value on their earliest row, the
  one closest to exposure.
- Ties at the same time go to the smallest value. NULLs are skipped unless every row is NULL.
- Adding a breakdown never changes the overall numbers, and segment sizes add up to the overall size.
- `Experiment.validate()` still counts users whose values change.

## 0.1.0 (2026-11-06)

First release.

- `Experiment` and `MetricTable`: A/B analysis on Spark.
  - Tables that carry the flight on every row work out of the box.
  - Joining one `FlightMapping` to many metric tables is opt-in.
- Metrics: `Count`, `Binary`, `Ratio` and `Quantile`. Quantiles have `regular` and `density` methods.
- User segments and metric segments, in any combination, with cumulative and daily results.
- Inference:
  - Welch t-tests.
  - Delta-method ratio and relative-difference intervals.
  - Unit-clustered quantile variance.
  - Benjamini–Hochberg adjustment.
  - Pairwise sample-ratio-mismatch tests.
  - Cochran's Q test for heterogeneous effects.

"""Column conventions: which columns hold the unit id, the flight, the event time and the exposure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Columns:
    """Names of the columns breakitdown reads from metric tables and from a flight mapping.

    Set it once on the ``Experiment``; a ``MetricTable`` or ``FlightMapping`` with a different schema
    can override it with its own ``columns=``.

    Attributes
    ----------
    unit:
        Randomization unit id (ruid). Units are the independent observations of every test.
    flight:
        The flight (variant) the unit is assigned to, compared as a string. A row can also list every
        flight its unit is in, as in one table shared by many experiments: a string of flights (set
        ``flight_separator``) or an array (read as a list on its own). Each experiment then reads the
        rows that list one of its own flights and skips the rest, so flight names must be unique
        across experiments. A unit on a row that lists two of an experiment's flights is in both,
        and is left out like any unit in two flights (see ``Experiment``).
    time:
        Event time of a row: DATE, TIMESTAMP, string (parsed with ``time_format``, default ISO
        ``yyyy-MM-dd``) or ``yyyyMMdd`` integers. Rows are bucketed by the calendar day of this
        column and filtered to the experiment's date range; tables are never date-suffixed.
    exposure:
        Optional time of a unit's first exposure, with the same accepted types as ``time``. When
        set, rows before a unit's exposure are dropped and daily denominators count the unit from
        its exposure day on. If both ``time`` and ``exposure`` are timestamps the cut-off is exact,
        otherwise it is by day.
    time_format:
        Spark datetime pattern for string or integer ``time``/``exposure`` columns, e.g. ``"yyyyMMdd"``.
    flight_separator:
        Set it when a string ``flight`` column lists several flights, e.g. ``","`` for
        ``"search_c,feed_t1"``. Spaces around each flight are ignored, and rows that name none of the
        experiment's flights are dropped with a cheap test before anything else. Flight names must
        not contain the separator. The default, ``None``, reads one flight per row with an exact
        match, which Spark can push down to the source to skip files, partitions and row groups of
        other flights.
    flight_resolution:
        For a list of flights: ``"all"`` (default) puts a row that lists two of the experiment's
        flights in both, so its unit is in two flights; ``"first"`` puts it in the one listed first,
        for logs where the first listed flight is the assignment. ``validate()`` counts such rows.
    flight_case_sensitive:
        Set it to False to match flight names whatever their case in the data, e.g. ``T1`` and
        ``t1``. Results still use the names given to ``Experiment``. It lower-cases each list it
        reads, and with one flight per row Spark can no longer push the match down to the source.
    """

    unit: str = "ruid"
    flight: str = "flight"
    time: str = "event_time"
    exposure: Optional[str] = None
    time_format: Optional[str] = None
    flight_separator: Optional[str] = None
    flight_resolution: str = "all"
    flight_case_sensitive: bool = True

    def __post_init__(self) -> None:
        if self.flight_resolution not in ("all", "first"):
            raise ValueError(f"flight_resolution must be 'all' or 'first', got {self.flight_resolution!r}.")

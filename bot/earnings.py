"""US quarterly earnings season blackout calendar for broad market index ETFs."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

# Peak US corporate earnings reporting windows (month, day) inclusive:
#   Q4 earnings: Jan 15 - Feb 15
#   Q1 earnings: Apr 15 - May 15
#   Q2 earnings: Jul 15 - Aug 15
#   Q3 earnings: Oct 15 - Nov 15
DEFAULT_EARNINGS_WINDOWS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((1, 15), (2, 15)),
    ((4, 15), (5, 15)),
    ((7, 15), (8, 15)),
    ((10, 15), (11, 15)),
)


def is_in_earnings_season(dt: date | datetime | pd.Timestamp | str) -> bool:
    """Return True if `dt` falls inside one of the 4 quarterly US peak earnings windows."""
    if isinstance(dt, str):
        d = date.fromisoformat(dt[:10])
    elif isinstance(dt, pd.Timestamp):
        d = dt.date()
    elif isinstance(dt, datetime):
        d = dt.date()
    else:
        d = dt

    md = (d.month, d.day)
    for start_md, end_md in DEFAULT_EARNINGS_WINDOWS:
        if start_md <= md <= end_md:
            return True
    return False

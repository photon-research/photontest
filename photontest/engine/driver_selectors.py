from __future__ import annotations

from typing import Any

import pandas as pd


def normalize_date_key(value: Any) -> str:
    text = str(value)
    if len(text) <= 10:
        return text
    try:
        return str(pd.Timestamp(value))
    except (TypeError, ValueError, OverflowError):
        return text

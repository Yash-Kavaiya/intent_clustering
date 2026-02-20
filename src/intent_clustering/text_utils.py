from __future__ import annotations

import re
from typing import Union

import pandas as pd


def clean_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s\-_'/.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def slug(text: str, max_len: int = 64) -> str:
    out = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower()).strip("_")
    out = re.sub(r"_+", "_", out)
    return out[:max_len] or "unknown"


def parse_column_spec(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def resolve_col(df: pd.DataFrame, col: Union[int, str]) -> str:
    if isinstance(col, int):
        if col < 0 or col >= len(df.columns):
            raise ValueError(f"Column index out of range: {col}")
        return str(df.columns[col])
    if col not in df.columns:
        raise ValueError(f"Column not found: {col}")
    return str(col)


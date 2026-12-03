"""Shared parsing and finite arithmetic for measured summaries."""
import csv,json,math
from pathlib import Path

def atom(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def load_rows(root):
    rows = {}
    for path in sorted(root.glob("*/metrics.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for fields in csv.DictReader(stream):
                row = {key: atom(value) for key,value in fields.items()}
                rows[row["group"], row["name"], row["mode"]] = row
    for path in sorted(root.glob("*/*/*/summary.json")):
        data = json.loads(path.read_text())
        row = {**data.pop("conditions"), **data}
        rows[row["group"], row["name"], row["mode"]] = row
    return list(rows.values())


def number(row, key):
    value = row.get(key) if row and row["status"] == "ok" else None
    return value if isinstance(value, (int,float)) and math.isfinite(value) else None


def fmt(value, suffix=""):
    return f"{value:.4g}{suffix}" if value is not None else "unmeasured"


def range_text(values, suffix="%"):
    if not values:
        return "unmeasured"
    return f"{min(values):.4g} to {max(values):.4g}{suffix} (n={len(values)})"


def ratio(base, other):
    if base is None or other is None or other <= 0 or base <= 0:
        return None
    return base / other


def reduction(base, other):
    return (base - other) / base * 100 if base is not None and base > 0 and other is not None else None

from __future__ import annotations

import csv
import re
from pathlib import Path
from statistics import median
from typing import Any


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INPUT_FILE = DATA_DIR / "credit_score.csv"
OUTPUT_FILE = DATA_DIR / "credit_score_cleaned.csv"


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def normalize_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value)


def is_numeric(value: Any) -> bool:
    if is_blank(value):
        return False
    text = str(value).strip().replace(",", "")
    if text.lower() in {"nan", "none", "null", "na"}:
        return False
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", text))


def to_number(value: Any) -> Any:
    if is_blank(value):
        return ""
    text = str(value).strip().replace(",", "")
    if text.lower() in {"nan", "none", "null", "na"}:
        return ""
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for row in rows:
        normalized_row = {key: normalize_value(value) for key, value in row.items()}
        if not any(not is_blank(value) for value in normalized_row.values()):
            continue

        if "cust_id" in normalized_row:
            dedupe_key = (normalized_row.get("cust_id"),)
        else:
            dedupe_key = tuple(normalized_row.values())

        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        for key, value in list(normalized_row.items()):
            if is_blank(value):
                normalized_row[key] = ""
            elif is_numeric(value):
                normalized_row[key] = to_number(value)
            else:
                normalized_row[key] = normalize_value(value)

        cleaned.append(normalized_row)

    return cleaned


def fill_missing_values(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []

    columns = list(rows[0].keys())
    for column in columns:
        values = [row.get(column, "") for row in rows]
        non_empty = [value for value in values if not is_blank(value)]

        if not non_empty:
            continue

        if all(is_numeric(value) for value in non_empty):
            median_value = median(float(value) for value in non_empty if is_numeric(value))
            for row in rows:
                if is_blank(row.get(column, "")):
                    row[column] = median_value
        else:
            for row in rows:
                if is_blank(row.get(column, "")):
                    row[column] = "unknown"

    return rows


def clean_dataset(input_path: Path, output_path: Path) -> Path:
    with input_path.open("r", encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        headers = [header.strip().upper() for header in reader.fieldnames or []]
        raw_rows = []
        for row in reader:
            raw_rows.append({header: row.get(original_header, "") for original_header, header in zip(reader.fieldnames or [], headers)})

    cleaned = clean_rows(raw_rows)
    filled = fill_missing_values(cleaned)

    with output_path.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=headers)
        writer.writeheader()
        for row in filled:
            writer.writerow({header: row.get(header, "") for header in headers})

    return output_path


if __name__ == "__main__":
    output_path = clean_dataset(INPUT_FILE, OUTPUT_FILE)
    print(f"Cleaned data saved to {output_path}")

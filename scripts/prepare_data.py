"""Reproduce the approved BUAN/ECON 381 cleaned analysis datasets.

Usage (from the repository root):
    python3 scripts/prepare_data.py --raw-dir data --output-dir cleaned-check

The script uses only Python's standard library. It does not fit models, split
data, round predictors, impute values, or alter the original CSV files.
"""
import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

REAL_RAW = "real_estate_uci_raw.csv"
RAISIN_RAW = "raisin_uci_raw.csv"
REAL_CLEAN = "real_estate_uci_clean.csv"
RAISIN_CLEAN = "raisin_uci_clean.csv"

EXPECTED_HASHES = {
    REAL_RAW: "0730a5687ec285a3c2f9921a808855bd1bde21fc53e6377561cbdce2dda9cbb1",
    RAISIN_RAW: "175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab",
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path, expected_columns, expected_rows):
    if digest(path) != EXPECTED_HASHES[path.name]:
        raise ValueError(f"Raw file differs from the verified UCI CSV: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_columns:
            raise ValueError(f"Unexpected schema in {path.name}: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != expected_rows:
        raise ValueError(f"Unexpected row count in {path.name}")
    for i, row in enumerate(rows, 1):
        for col in expected_columns:
            if row[col] is None or row[col].strip().lower() in ("", "?", "na", "nan", "null"):
                raise ValueError(f"Missing value at row {i}, column {col}")
    return rows

def require(condition, message):
    if not condition:
        raise ValueError(message)

def number(row, key):
    """Check a numeric field without rewriting its original decimal string."""
    value = float(row[key])
    require(math.isfinite(value), f"Nonfinite numeric value in {key}")
    return value

def write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def clean_real(raw_dir, output_dir):
    cols = [
        "No", "X1 transaction date", "X2 house age",
        "X3 distance to the nearest MRT station",
        "X4 number of convenience stores", "X5 latitude", "X6 longitude",
        "Y house price of unit area",
    ]
    rows = load(raw_dir / REAL_RAW, cols, 414)
    cleaned = []
    for index, row in enumerate(rows, 1):
        for col in cols:
            number(row, col)
        require(int(row["No"]) == index, "Unexpected source row identifier/order")
        year = math.floor(number(row, "X1 transaction date"))
        require(year in (2012, 2013), "Unexpected transaction year")
        require(number(row, "X2 house age") >= 0, "Negative house age")
        require(number(row, "X3 distance to the nearest MRT station") >= 0, "Negative distance")
        count = number(row, "X4 number of convenience stores")
        require(count >= 0 and count.is_integer(), "Invalid convenience-store count")
        require(number(row, "Y house price of unit area") > 0, "Nonpositive price")
        cleaned.append({
            "row_id": row["No"],
            "transaction_year": str(year),
            "house_age_years": row["X2 house age"],
            "mrt_distance_m": row["X3 distance to the nearest MRT station"],
            "convenience_store_count": row["X4 number of convenience stores"],
            "price_per_ping_10k_ntd": row["Y house price of unit area"],
        })
    return cleaned

def clean_raisin(raw_dir, output_dir):
    cols = ["Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity",
            "ConvexArea", "Extent", "Perimeter", "Class"]
    rows = load(raw_dir / RAISIN_RAW, cols, 900)
    cleaned = []
    class_map = {"Kecimen": 0, "Besni": 1}
    for index, row in enumerate(rows, 1):
        for col in cols[:-1]:
            number(row, col)
        require(row["Class"] in class_map, "Unexpected raisin class")
        area = number(row, "Area")
        require(area > 0 and area.is_integer(), "Invalid area")
        require(0 <= number(row, "Eccentricity") <= 1, "Invalid eccentricity")
        require(0 <= number(row, "Extent") <= 1, "Invalid extent")
        cleaned.append({
            "row_id": index,  # stable 1-based original file position; not a predictor
            "area_px": row["Area"],
            "eccentricity": row["Eccentricity"],
            "extent": row["Extent"],
            "variety": class_map[row["Class"]],
        })
    require(Counter(r["variety"] for r in cleaned) == {0: 450, 1: 450},
            "Unexpected class balance")
    return cleaned

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    real = clean_real(args.raw_dir, args.output_dir)
    raisin = clean_raisin(args.raw_dir, args.output_dir)
    for filename, rows in [(REAL_CLEAN, real), (RAISIN_CLEAN, raisin)]:
        path = args.output_dir / filename
        write(path, list(rows[0]), rows)
        print(f"{path}: {len(rows)} rows, {len(rows[0])} columns; SHA-256 {digest(path)}")
    print("Years:", dict(sorted(Counter(r["transaction_year"] for r in real).items())))
    print("Raisin classes:", dict(sorted(Counter(r["variety"] for r in raisin).items())))
    for filename, rows in [(REAL_CLEAN, real), (RAISIN_CLEAN, raisin)]:
        payloads = [tuple(v for k, v in r.items() if k != "row_id") for r in rows]
        print(f"{filename}: {len(payloads)-len(set(payloads))} repeated analysis rows (retained)")
    for name, expected in EXPECTED_HASHES.items():
        require(digest(args.raw_dir / name) == expected, f"Raw file changed: {name}")

if __name__ == "__main__":
    main()

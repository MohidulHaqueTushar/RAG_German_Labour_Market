import json
from pathlib import Path

import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "zr-alo-bl-dwolr-0-xlsx.xlsx"
OUTPUT = ROOT / "data" / "processed"


# German month mapping
MONTHS = {
    "Januar": 1,
    "Februar": 2,
    "März": 3,
    "April": 4,
    "Mai": 5,
    "Juni": 6,
    "Juli": 7,
    "August": 8,
    "September": 9,
    "Oktober": 10,
    "November": 11,
    "Dezember": 12,
}

METRICS = [
    "unemployed_count",
    "unemployment_rate_all_civilian_pct",
    "unemployment_rate_dependent_civilian_pct",
]

REGION_TYPES = {
    "Deutschland": "national",
    "Westdeutschland": "macroregion",
    "Ostdeutschland": "macroregion",
}

MISSING_MARKERS = {"", ".", "...", "x", "-"}


def parse_month(value):
    """Convert German month names into standard dates."""

    parts = str(value).strip().split()

    if (
        len(parts) != 2
        or parts[0] not in MONTHS
        or not parts[1].isdigit()
    ):
        return None

    return pd.Timestamp(
        year=int(parts[1]),
        month=MONTHS[parts[0]],
        day=1,
    )


def parse_number(value):
    """Convert numeric values while preserving missing values."""

    if pd.isna(value) or str(value).strip() in MISSING_MARKERS:
        return None

    return pd.to_numeric(value, errors="raise")


def clean_data():

    # Load the relevant worksheet
    raw = pd.read_excel(INPUT, sheet_name="1.1", header=None)

    print("Raw worksheet shape:", raw.shape)

    # Validate worksheet structure
    if raw.iloc[5, 0] != "Berichtsmonat" or (raw.shape[1] - 1) % 3:
        raise ValueError("Unexpected worksheet structure.")

    # Identify geographic regions
    regions = []

    for col in range(1, raw.shape[1], 3):

        region = str(raw.iloc[5, col]).strip()

        regions.append((col, region))

    if len(regions) != 19 or len({region for _, region in regions}) != 19:
        raise ValueError("Expected 19 unique geographic regions.")

    # Convert wide format into long format
    records = []
    skipped_periods = []

    for _, row in raw.iloc[8:].iterrows():

        month = parse_month(row.iloc[0])

        if month is None:
            continue

        period_records = []

        for col, region in regions:

            count, rate_all, rate_dependent = [
                parse_number(row.iloc[col + offset])
                for offset in range(3)
            ]

            period_records.append({
                "report_month": month,
                "region": region,
                "region_type": REGION_TYPES.get(region, "state"),
                "unemployed_count": count,
                "unemployment_rate_all_civilian_pct": rate_all,
                "unemployment_rate_dependent_civilian_pct": rate_dependent,
            })

        # Exclude completely empty months
        if all(
            all(record[metric] is None for metric in METRICS)
            for record in period_records
        ):
            skipped_periods.append(month.strftime("%Y-%m"))
            continue

        records.extend(period_records)

    # Create cleaned DataFrame
    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No observations found.")

    # Standardize data types
    df["unemployed_count"] = df["unemployed_count"].astype("Int64")

    for metric in METRICS[1:]:
        df[metric] = df[metric].astype("Float64")

    # Check duplicate records
    if df.duplicated(["region", "report_month"]).any():
        raise ValueError("Duplicate records detected.")

    # Validate unemployment counts
    if (df["unemployed_count"].dropna() < 0).any():
        raise ValueError("Negative unemployment count detected.")

    # Validate unemployment rates
    for metric in METRICS[1:]:
        if not df[metric].dropna().between(0, 100).all():
            raise ValueError(f"Invalid percentage in {metric}.")

    # Validate geographical coverage
    if not df.groupby("report_month")["region"].nunique().eq(19).all():
        raise ValueError("Incomplete geographical coverage.")

    # Validate monthly coverage
    observed_months = pd.DatetimeIndex(
        df["report_month"].unique()
    ).sort_values()

    expected_months = pd.date_range(
        observed_months.min(),
        observed_months.max(),
        freq="MS",
    )

    if not observed_months.equals(expected_months):
        raise ValueError("Missing months in the time series.")

    # Sort cleaned records
    df = df.sort_values(
        ["report_month", "region"]
    ).reset_index(drop=True)

    # Save cleaned dataset
    OUTPUT.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT / "unemployment_monthly.csv"

    df.to_csv(
        csv_path,
        index=False,
        date_format="%Y-%m-%d",
        encoding="utf-8",
    )

    # Generate data quality report
    audit = {
        "source": (
            "Statistik der Bundesagentur für Arbeit, "
            "Arbeitslosigkeit im Zeitverlauf"
        ),
        "source_url": "https://statistik.arbeitsagentur.de",
        "source_file": INPUT.name,
        "source_sheet": "1.1",
        "first_month": df["report_month"].min().strftime("%Y-%m"),
        "last_month": df["report_month"].max().strftime("%Y-%m"),
        "observed_months": int(df["report_month"].nunique()),
        "regions": int(df["region"].nunique()),
        "federal_states": int(
            df.loc[df["region_type"] == "state", "region"].nunique()
        ),
        "rows": len(df),
        "missing_values": {
            metric: int(df[metric].isna().sum())
            for metric in METRICS
        },
        "duplicate_region_month_keys": 0,
        "excluded_empty_months": skipped_periods,
        "notes": [
            "Monthly registered unemployment, not seasonally adjusted.",
            "Unemployment rates are percentages.",
            "Missing values are preserved without imputation.",
            "National and regional aggregates must not be added to state totals.",
            "Historical methodological changes may affect comparability.",
        ],
    }

    report_path = OUTPUT / "data_quality_report.json"

    report_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Display results
    print("\nData Quality Report:")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print(f"\nCleaned dataset saved to: {csv_path}")
    print(f"Quality report saved to: {report_path}")


if __name__ == "__main__":
    clean_data()
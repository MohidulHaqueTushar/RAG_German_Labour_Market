
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader


# Project paths
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "data" / "reports"
OUTPUT = ROOT / "data" / "processed"


def german_int(value):
    """Convert German-formatted integers into Python integers."""

    return int(
        re.sub(r"\s+", "", value)
        .replace(".", "")
        .replace("–", "-")
        .replace("−", "-")
    )


def german_float(value):
    """Convert German decimal notation into Python floats."""

    return float(value.replace(",", "."))


def extract_national():
    """Extract national unemployment statistics and forecasts."""

    filename = "kb2026-17.pdf"
    reader = PdfReader(REPORTS / filename)

    # Extract page 6 and normalize whitespace.
    text = " ".join(
        reader.pages[5].extract_text().split()
    )

    # Identify the year range from the table title.
    header = re.search(
        r"Entwicklung\s+von\s+Wirtschaft\s+und\s+Arbeitsmarkt"
        r"\s+(\d{4})\s+bis\s+(\d{4})",
        text,
    )

    if not header:
        raise ValueError(
            "National forecast table header not found."
        )

    years = list(
        range(int(header[1]), int(header[2]) + 1)
    )

    # Extract unemployment counts, annual changes and rates.
    match = re.search(
        r"C\.\s*Die\s+Arbeitsmarktbilanz\s+"
        r"(?:Arbeitslose\s+)?"
        r"Jahresdurchschnitte\s+in\s*1\.000\s+(.*?)\s+"
        r"Veränderung\s+gegenüber\s+Vorjahr\s+in\s*1\.000\s+(.*?)\s+"
        r"Arbeitslosenquoten\s*\(\s*in\s*%\s*aller\s+"
        r"zivilen\s+Erwerbspersonen\s*\)\s+(.*?)\s+davon\s*:",
        text,
    )

    if not match:
        raise ValueError("Unemployment rows not found.")

    # Convert values reported in thousands into persons.
    counts = [
        german_int(v) * 1000
        for v in match[1].split()
    ]

    changes = [
        german_int(v) * 1000
        for v in re.findall(
            r"[+–−-]?\s*\d+(?:\.\d{3})*",
            match[2],
        )
    ]

    rates = [
        german_float(v)
        for v in match[3].split()
    ]

    # Validate extracted table dimensions.
    if not (
        len(years)
        == len(counts)
        == len(changes)
        == len(rates)
        == 8
    ):
        raise ValueError(
            "Unexpected national table dimensions."
        )

    records = []

    for year, count, change, rate in zip(
        years, counts, changes, rates
    ):
        records.append({
            "year": year,
            "region": "Deutschland",
            "status": (
                "forecast" if year >= 2026 else "historical"
            ),
            "annual_average_unemployed": count,
            "annual_change_persons": change,
            "unemployment_rate_pct": rate,
            "source": filename,
            "page": 6,
        })

    df = pd.DataFrame(records)

    # Additional data quality checks.
    if df["year"].duplicated().any():
        raise ValueError("Duplicate national reporting years.")

    if not df["unemployment_rate_pct"].between(0, 100).all():
        raise ValueError("Invalid unemployment rate.")

    return df


def extract_regional():
    """Extract regional unemployment forecasts."""

    filename = "Regionale_Arbeitsmarktprognosen_2602.pdf"

    # Extract page 12.
    text = PdfReader(
        REPORTS / filename
    ).pages[11].extract_text()

    normalized_text = " ".join(text.split())

    if (
        "Arbeitslose nach Bundesländern im Jahresdurchschnitt"
        not in normalized_text
    ):
        raise ValueError("Unexpected regional table.")

    records = []

    for line in text.splitlines():

        parts = line.strip().rsplit(maxsplit=7)

        if len(parts) != 8:
            continue

        name, *values = parts

        # Validate unemployment counts.
        if not all(
            re.fullmatch(r"\d{1,3}(?:\.\d{3})+", v)
            for v in values[:4]
        ):
            continue

        # Validate percentage growth values.
        if not all(
            re.fullmatch(r"-?\d+,\d+", v)
            for v in values[4:]
        ):
            continue

        records.append({
            "region": name,
            "forecast_2026": german_int(values[0]),
            "forecast_2027": german_int(values[1]),
            "lower_2027": german_int(values[2]),
            "upper_2027": german_int(values[3]),
            "growth_pct_2027": german_float(values[4]),
            "growth_lower_pct_2027": german_float(values[5]),
            "growth_upper_pct_2027": german_float(values[6]),
            "source": filename,
            "page": 12,
        })

    df = pd.DataFrame(records)

    # Expected: 16 federal states and 3 national/regional aggregates.
    if len(df) != 19 or df["region"].nunique() != 19:
        raise ValueError("Expected 19 unique regions.")

    # Validate forecast uncertainty bounds.
    valid_bounds = (
        (df["lower_2027"] <= df["forecast_2027"])
        & (df["forecast_2027"] <= df["upper_2027"])
    )

    if not valid_bounds.all():
        raise ValueError("Invalid regional forecast bounds.")

    return df


def main():
    """Extract, validate and save forecast tables."""

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Extracting national forecast table...")
    national = extract_national()

    print("Extracting regional forecast table...")
    regional = extract_regional()

    national_path = OUTPUT / "iab_national_forecast.csv"
    regional_path = OUTPUT / "iab_regional_forecast.csv"

    national.to_csv(
        national_path,
        index=False,
        encoding="utf-8-sig",
    )

    regional.to_csv(
        regional_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nForecast table extraction successful.")
    print(f"National records: {len(national)}")
    print(f"Regional records: {len(regional)}")

    print("\nNational forecast data:")
    print(national.to_string(index=False))

    print("\nGenerated files:")
    print(national_path)
    print(regional_path)


if __name__ == "__main__":
    main()

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL, MetaData, Table, text
from sqlalchemy.dialects.mysql import insert


# Project paths
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "processed" / "unemployment_monthly.csv"

# Load database credentials
load_dotenv(ROOT / ".env", interpolate=False)

# Create database connection
connection_url = URL.create(
    drivername="mysql+pymysql",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT", "3306")),
    database=os.getenv("DB_NAME"),
    query={"charset": "utf8mb4"},
)

engine = create_engine(connection_url)


def load_data():

    # Load cleaned dataset
    df = pd.read_csv(CSV_PATH)

    # Convert dates
    df["report_month"] = pd.to_datetime(
        df["report_month"]
    ).dt.date

    # Convert missing values to SQL NULL
    records = (
        df.astype(object)
        .where(pd.notna(df), None)
        .to_dict(orient="records")
    )

    # Access the existing database table
    table = Table(
        "unemployment_monthly",
        MetaData(),
        autoload_with=engine,
    )

    # Insert or update records
    stmt = insert(table)

    stmt = stmt.on_duplicate_key_update(
        region_type=stmt.inserted.region_type,
        unemployed_count=stmt.inserted.unemployed_count,
        unemployment_rate_all_civilian_pct=(
            stmt.inserted.unemployment_rate_all_civilian_pct
        ),
        unemployment_rate_dependent_civilian_pct=(
            stmt.inserted.unemployment_rate_dependent_civilian_pct
        ),
    )

    with engine.begin() as conn:

        conn.execute(stmt, records)

        total = conn.execute(
            text("SELECT COUNT(*) FROM unemployment_monthly")
        ).scalar()

    print("Data import successful.")
    print(f"CSV records: {len(df)}")
    print(f"Database records: {total}")

    engine.dispose()


if __name__ == "__main__":
    load_data()
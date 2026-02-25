import os
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def hf_to_sqlite(
    hf_repo: str,
    split: str,
    db_path: Path,
    table_name: str,
) -> None:
    """
    Load a HuggingFace dataset and write it into a SQLite table.

    This uses pandas to infer column types and SQLAlchemy to create the DB.
    """
    print(f"Loading dataset '{hf_repo}' (split='{split}')...")
    ds = load_dataset(hf_repo, split=split)

    print(f"Converting dataset '{hf_repo}' to pandas DataFrame...")
    df = ds.to_pandas()

    # Basic cleaning: strip column names and lower-case them for consistency.
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    print(f"Writing to SQLite: {db_path} (table='{table_name}')...")
    engine = create_engine(f"sqlite:///{db_path}")

    # if_exists="replace" to keep script idempotent
    df.to_sql(table_name, engine, if_exists="replace", index=False)

    print(f"Done: {db_path} (table='{table_name}', rows={len(df)})")


def build_institutions_db() -> None:
    hf_repo = "Mahadih534/Institutional-Information-of-Bangladesh"
    db_path = DATA_DIR / "institutions.db"
    table_name = "institutions"
    hf_to_sqlite(hf_repo, split="train", db_path=db_path, table_name=table_name)


def build_hospitals_db() -> None:
    hf_repo = "Mahadih534/all-bangladeshi-hospitals"
    db_path = DATA_DIR / "hospitals.db"
    table_name = "hospitals"
    hf_to_sqlite(hf_repo, split="train", db_path=db_path, table_name=table_name)


def build_restaurants_db() -> None:
    hf_repo = "Mahadih534/Bangladeshi-Restaurant-Data"
    db_path = DATA_DIR / "restaurants.db"
    table_name = "restaurants"
    hf_to_sqlite(hf_repo, split="train", db_path=db_path, table_name=table_name)


def main() -> None:
    ensure_data_dir()

    build_institutions_db()
    build_hospitals_db()
    build_restaurants_db()

    print("All databases built successfully.")


if __name__ == "__main__":
    main()


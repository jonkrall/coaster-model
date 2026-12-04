import sqlite3
import pandas as pd
import numpy as np

from typing import Any, Dict, List, Optional, Set

DATABASE_PATH = "data/coaster_database.db"

def _load_raw_data(db_path: str) -> Optional[pd.DataFrame]:
    """Load the raw data from the SQL table"""
    with sqlite3.connect(db_path) as conn:
        raw_data = pd.read_sql("SELECT * FROM coasters", conn)
        return raw_data
    return None

def _calculate_rating_average(df: pd.DataFrame) -> None:
    """Use the star ratings given to calculate an average star rating for each ride"""
    df["rating_average"] = 0
    df["rating_total"] = 0

    # TODO clean up dates

    rating_map = {
        "rating_0_5_stars": 0.5,
        "rating_1_0_stars": 1.0,
        "rating_1_5_stars": 1.5,
        "rating_2_0_stars": 2.0,
        "rating_2_5_stars": 2.5,
        "rating_3_0_stars": 3.0,
        "rating_3_5_stars": 3.5,
        "rating_4_0_stars": 4.0,
        "rating_4_5_stars": 4.5,
        "rating_5_0_stars": 5.0,
    }

    for rating_key in rating_map:
        df["rating_average"] += df[rating_key] * rating_map[rating_key]
        df["rating_total"] += df[rating_key]

    df["rating_average"] /= df["rating_total"]

def _remove_newlines(df: pd.DataFrame,
                     column: str
                     ) -> pd.Series:
    """Removes newline characters and just returns the string up to the newline point"""
    def remove_newlines_subfunction(x: str) -> str:
        if isinstance(x, str):
            return x.split("\n")[0]
        return x
    df[column] = df[column].map(remove_newlines_subfunction)

def _clean_date(date_input: str) -> float:
    if pd.isna(date_input):
        return pd.NA
    split_date = date_input.split("/")
    if len(split_date) == 3:
        # If date input is a specific day, get datetime for it
        month = int(split_date[0])
        day = int(split_date[1])
        year = int(split_date[2])
        if year > 27:
            year += 1900
        else:
            year += 2000
        return year + month / 12
    elif len(split_date) == 1:
        # If date input is just a year, return 1/1/XXXX
        return split_date[0]
    else:
        raise ValueError(f"{date_input} is an invalid date format")

def _clean_dates(df: pd.DataFrame,
                 column: str
                 ) -> None:
    df[column] = df[column].map(_clean_date)

def _flag_incomplete_entries(df: pd.DataFrame,
                             columns_to_consider: List[str]
                             ) -> Optional[pd.DataFrame]:
    """Removes any values that have a null or NA value in the given columns"""
    df["has data"] = True
    for column in columns_to_consider:
        df["has data"] = df["has data"] & df[column].notna()

def _convert_to_numeric(df: pd.DataFrame,
                        column: str,
                        max_value: int,
                        ) -> pd.Series:
    values = df[column].value_counts()
    print(values)
    mapping = dict()
    for i in range(len(values)):
        mapping[values.index[i]] = min(i, max_value)
    print(mapping)
    return df[column].map(lambda x: mapping[x])

def get_clean_data():
    data = _load_raw_data(DATABASE_PATH)
    _calculate_rating_average(data)
    _remove_newlines(data, "launch")
    _clean_dates(data, "opening_date")

    # Pseudo-binning of restraint styles based on how restrictive they are
    def get_restraint_restriction_level(r: str):
        match r:
            case "None" | "Seatbelt" | "Unknown":
                return 0
            case "Lap bar" | "Common lap bar":
                return 1
            case _:
                return 2
    data["restraint_restriction_level"] = data["restraint"].map(get_restraint_restriction_level)

    # Get a boolean value of whether a coaster is launched or not
    def coaster_is_launched(l: str):
        if isinstance(l, str) and "launch" in l.lower():
            return 1
        return 0

    data["is_launched"] = data["launch"].map(coaster_is_launched)

    def map_type(x: str):
        match x:
            case "Wood":
                return 0
            case "Hybrid":
                return 0.5
            case _:
                return 1
    data["type_n"] = data["type"].map(map_type)

    # List of features that should be relevant for models
    column_list = [
        "name", 
        "duels", 
        "rating_average",
        "height", 
        "length", 
        "top_speed", 
        "inversions", 
        "manufacturer", 
        "type", 
        "train", 
        "launch", 
        "restraint",
        "opening_date"
    ]

    _flag_incomplete_entries(data, column_list)
    data = data[data["has data"]]
    data["manufacturer_n"] = _convert_to_numeric(data, "manufacturer", max_value=42)
    data["train_n"] = _convert_to_numeric(data, "train", max_value = 20)
    return data

"""Tests for loading and cleaning in src/load_data.py, plus end-to-end checks
that run the real dataset through the metrics."""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data
from src.metrics import attrition_by_overtime, attrition_rate, satisfaction_summary

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


def make_raw_row(**overrides):
    """One valid raw employee row; pass keyword arguments to change fields."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 2,
        "overtime": "Yes",
        "travel_frequency": "Frequent",
        "years_at_company": 3,
        "attrition": "Yes",
    }
    row.update(overrides)
    return row


# ------------------------------------------------------------ clean_employee_data


def test_clean_raises_when_required_column_missing():
    df = pd.DataFrame([make_raw_row()]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_clean_standardises_attrition_text():
    df = pd.DataFrame([make_raw_row(attrition=" yes "), make_raw_row(employee_id=2, attrition="NO")])
    cleaned = clean_employee_data(df)
    assert list(cleaned["attrition"]) == ["Yes", "No"]


def test_clean_strips_whitespace_from_categories():
    df = pd.DataFrame([make_raw_row(department=" Sales ", overtime="Yes ", travel_frequency=" Rarely")])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "overtime"] == "Yes"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"


def test_clean_fills_missing_values_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_raw_row(department=None, overtime=None, travel_frequency=None, job_satisfaction=None),
            make_raw_row(employee_id=2),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"
    assert cleaned.loc[0, "job_satisfaction"] == 3


def test_clean_fills_missing_income_with_median():
    df = pd.DataFrame(
        [
            make_raw_row(employee_id=1, monthly_income=4000),
            make_raw_row(employee_id=2, monthly_income=6000),
            make_raw_row(employee_id=3, monthly_income=9000),
            make_raw_row(employee_id=4, monthly_income=None),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[3, "monthly_income"] == 6000


def test_clean_does_not_modify_original_dataframe():
    df = pd.DataFrame([make_raw_row(department=" Sales ")])
    clean_employee_data(df)
    assert df.loc[0, "department"] == " Sales "


# --------------------------------------------------------- real dataset (end to end)


@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_real_data_has_required_columns_and_unique_ids(real_df):
    assert all(col in real_df.columns for col in REQUIRED_COLUMNS)
    assert real_df["employee_id"].is_unique


def test_real_data_attrition_is_only_yes_or_no(real_df):
    assert set(real_df["attrition"]) <= {"Yes", "No"}


def test_real_data_job_satisfaction_in_range(real_df):
    assert real_df["job_satisfaction"].between(1, 4).all()


def test_real_data_headline_figures(real_df):
    # 13 of 30 employees left.
    assert attrition_rate(real_df) == 43.33

    overtime = attrition_by_overtime(real_df).set_index("overtime")
    assert overtime.loc["Yes", "attrition_rate"] == 100.0
    assert overtime.loc["No", "attrition_rate"] == 0.0

    satisfaction = satisfaction_summary(real_df).set_index("job_satisfaction")
    assert list(satisfaction["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]

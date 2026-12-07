"""Tests for the attrition metrics in src/metrics.py.

Each test uses a small, hand-made dataset where the right answer is easy to
work out by hand, so a wrong number in the HR report shows up as a failed test.
"""

import pandas as pd
import pytest

from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    """Ten employees with known outcomes.

    Department  | Employees | Leavers | Rate
    Sales       | 4         | 3       | 75%
    HR          | 4         | 1       | 25%
    IT          | 2         | 0       | 0%
    Overall     | 10        | 4       | 40%
    """
    return pd.DataFrame(
        {
            "employee_id": list(range(1, 11)),
            "department": ["Sales"] * 4 + ["HR"] * 4 + ["IT"] * 2,
            "overtime": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No", "No", "No"],
            "job_satisfaction": [1, 1, 2, 3, 2, 3, 4, 4, 3, 4],
            "monthly_income": [3000, 3000, 4000, 6000, 3500, 5000, 7000, 7000, 8000, 9000],
            "attrition": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------- attrition_rate


def test_attrition_rate_returns_expected_percent(sample_df):
    assert attrition_rate(sample_df) == 40.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_no_leavers_is_zero():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_everyone_left_is_100():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# ------------------------------------------------------- attrition_by_department


def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df).set_index("department")
    assert result.loc["Sales", "employees"] == 4
    assert result.loc["Sales", "leavers"] == 3
    assert result.loc["Sales", "attrition_rate"] == 75.0
    assert result.loc["HR", "attrition_rate"] == 25.0
    assert result.loc["IT", "attrition_rate"] == 0.0


def test_attrition_by_department_sorted_highest_rate_first(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result["department"]) == ["Sales", "HR", "IT"]


def test_attrition_by_department_totals_match_dataset(sample_df):
    result = attrition_by_department(sample_df)
    assert result["employees"].sum() == len(sample_df)
    assert result["leavers"].sum() == (sample_df["attrition"] == "Yes").sum()


# --------------------------------------------------------- attrition_by_overtime


def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df).set_index("overtime")
    # Overtime: 4 employees, all 4 left. No overtime: 6 employees, none left.
    assert result.loc["Yes", "employees"] == 4
    assert result.loc["Yes", "leavers"] == 4
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "employees"] == 6
    assert result.loc["No", "attrition_rate"] == 0.0


def test_attrition_by_overtime_returns_expected_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


# --------------------------------------------------- average_income_by_attrition


def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df).set_index("attrition")
    # Leavers: (3000 + 3000 + 4000 + 3500) / 4 = 3375
    # Stayers: (6000 + 5000 + 7000 + 7000 + 8000 + 9000) / 6 = 7000
    assert result.loc["Yes", "avg_monthly_income"] == 3375.0
    assert result.loc["No", "avg_monthly_income"] == 7000.0


def test_average_income_by_attrition_rounds_to_two_decimals():
    df = pd.DataFrame({"monthly_income": [1000, 1000, 1001], "attrition": ["No", "No", "No"]})
    result = average_income_by_attrition(df)
    assert result.loc[0, "avg_monthly_income"] == 1000.33


# ---------------------------------------------------------- satisfaction_summary


def test_satisfaction_summary_rate_uses_group_headcount():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 2, 2, 2, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    # Level 1: 2 of 2 left -> 100%; level 2: 1 of 3 left -> 33.33%; level 4: 0 of 1 -> 0%
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[2, "attrition_rate"] == 33.33
    assert result.loc[4, "attrition_rate"] == 0.0


def test_satisfaction_summary_counts(sample_df):
    result = satisfaction_summary(sample_df).set_index("job_satisfaction")
    assert result.loc[1, "total_employees"] == 2
    assert result.loc[1, "leavers"] == 2
    assert result.loc[3, "total_employees"] == 3
    assert result.loc[3, "leavers"] == 0


def test_satisfaction_summary_sorted_by_level(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# ------------------------------------------------------------ known open issues
# These describe the correct behaviour for bugs found in review but not fixed yet.
# They are marked "xfail" (expected to fail). strict=True means pytest will flag
# them as soon as the bug is fixed, as a reminder to remove the marker.


@pytest.mark.xfail(raises=ZeroDivisionError, strict=True, reason="Known bug: empty data crashes")
def test_attrition_rate_empty_data_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


@pytest.mark.xfail(strict=True, reason="Known bug: headcount skips rows with a blank employee_id")
def test_attrition_by_department_counts_rows_with_missing_id():
    df = pd.DataFrame(
        {"employee_id": [1, None, 3], "department": ["A", "A", "A"], "attrition": ["Yes", "Yes", "No"]}
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 3
    assert result.loc[0, "attrition_rate"] == 66.67

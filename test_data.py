from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_dataset_schema_and_ranges():
    df = pd.read_csv(ROOT / "data" / "student_performance.csv")
    expected = {
        "study_hours_per_day", "attendance_percent", "previous_score",
        "sleep_hours", "assignment_completion_percent", "final_score"
    }
    assert set(df.columns) == expected
    assert len(df) >= 1000
    assert df["final_score"].between(0, 100).all()
    assert df["attendance_percent"].between(0, 100).all()

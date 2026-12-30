"""Train and evaluate the student performance regression model."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "study_hours_per_day", "attendance_percent", "previous_score",
    "sleep_hours", "assignment_completion_percent"
]
TARGET = "final_score"

def main():
    data = pd.read_csv(DATA_PATH)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=250, max_depth=12, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(y_test))
    }
    joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "student_score_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(__import__("json").dumps(metrics, indent=2))
    print("Model saved to models/student_score_model.joblib")
    print("Evaluation:", metrics)

if __name__ == "__main__":
    main()

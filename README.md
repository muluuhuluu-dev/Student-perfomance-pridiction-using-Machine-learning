# Student Performance Prediction using Machine Learning

A small, reproducible regression project that estimates a student's final score (0–100) from five learning indicators. The included CSV is **synthetic demonstration data**, not a real student dataset.

## Features
- Random Forest regression model
- Train/test split and MAE, RMSE, and R² evaluation
- Streamlit form for interactive predictions
- Reproducible training with a fixed random seed

## Project structure
```text
student_performance_ml_project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── student_performance.csv
├── models/                 # generated after training
└── tests/
    └── test_data.py
```

## Setup
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Inputs
- `study_hours_per_day`
- `attendance_percent`
- `previous_score`
- `sleep_hours`
- `assignment_completion_percent`

Target: `final_score`.

## Method
The training script loads the CSV, separates features and target, creates an 80/20 train/test split, fits a RandomForestRegressor, reports MAE/RMSE/R², and saves the fitted model plus metrics in `models/`.

## Important limitations
The dataset is synthetically generated to demonstrate the workflow. Model scores do not establish real-world validity, fairness, or suitability for grading, admissions, or other high-impact decisions. A real deployment requires consented, representative data, privacy safeguards, bias checks, and validation by educators.

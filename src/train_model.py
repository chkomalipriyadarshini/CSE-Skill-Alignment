from pathlib import Path

import joblib
import pandas as pd

from feast import FeatureStore
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

FEATURE_REPO = ROOT / "feature_repo"
DATA_FILE = ROOT / "data" / "skill_alignment_features.parquet"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

store = FeatureStore(
    repo_path=str(FEATURE_REPO)
)

df = pd.read_parquet(DATA_FILE)

entity_df = df[
    [
        "record_id",
        "event_timestamp",
    ]
].copy()

features = [
    "student_skill_alignment_features:graduate_proficiency_score",
    "student_skill_alignment_features:industry_demand_score",
    "student_skill_alignment_features:graduate_skill_gap",
    "student_skill_alignment_features:curriculum_skill_gap",
    "student_skill_alignment_features:curriculum_industry_alignment_percentage",
    "student_skill_alignment_features:practical_experience_score",
    "student_skill_alignment_features:communication_score",
    "student_skill_alignment_features:problem_solving_score",
    "student_skill_alignment_features:teamwork_score",
    "student_skill_alignment_features:industry_relevance_score",
    "student_skill_alignment_features:learning_exposure_score",
    "student_skill_alignment_features:professional_skills_score",
    "student_skill_alignment_features:graduate_skill_gap_engineered",
    "student_skill_alignment_features:curriculum_skill_gap_engineered",
    "student_skill_alignment_features:employability_score",
]

print("Retrieving historical features...")

training_data = store.get_historical_features(
    entity_df=entity_df,
    features=features,
).to_df()

training_data.to_csv(
    RESULTS_DIR / "historical_features.csv",
    index=False,
)

print("\nHistorical feature retrieval successful")
print("Shape:", training_data.shape)

print("\nColumns:")
print(training_data.columns.tolist())

model_features = [
    "graduate_proficiency_score",
    "industry_demand_score",
    "graduate_skill_gap",
    "curriculum_skill_gap",
    "curriculum_industry_alignment_percentage",
    "practical_experience_score",
    "communication_score",
    "problem_solving_score",
    "teamwork_score",
    "industry_relevance_score",
    "learning_exposure_score",
    "professional_skills_score",
    "graduate_skill_gap_engineered",
    "curriculum_skill_gap_engineered",
]

X = training_data[model_features]

y = training_data["employability_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
)

joblib.dump(
    model,
    RESULTS_DIR / "model.joblib",
)

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions,
)

mse = mean_squared_error(
    y_test,
    predictions,
)

r2 = r2_score(
    y_test,
    predictions,
)

print("\nModel Performance")
print("-----------------")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

metrics = f"""Model: Random Forest Regressor
Target: Employability Score
Records: {len(training_data)}
Training Records: {len(X_train)}
Testing Records: {len(X_test)}
MAE: {mae:.4f}
MSE: {mse:.4f}
R2 Score: {r2:.4f}
"""

with open(
    RESULTS_DIR / "model_metrics.txt",
    "w",
) as file:
    file.write(metrics)

predictions_df = pd.DataFrame(
    {
        "actual_employability_score": y_test.values,
        "predicted_employability_score": predictions,
    }
)

predictions_df.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False,
)

print("\nResults saved to:")
print(RESULTS_DIR)
from pathlib import Path

import joblib
import pandas as pd

from feast import FeatureStore


ROOT = Path(__file__).resolve().parents[1]

FEATURE_REPO = ROOT / "feature_repo"
MODEL_FILE = ROOT / "results" / "model.joblib"
RESULTS_DIR = ROOT / "results"

store = FeatureStore(
    repo_path=str(FEATURE_REPO)
)

student_id = "DB_R00001"

feature_names = [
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
]

print(f"Retrieving online features for {student_id}...")

online_features = store.get_online_features(
    features=feature_names,
    entity_rows=[
        {
            "record_id": student_id
        }
    ],
).to_dict()

online_df = pd.DataFrame(online_features)

print("\nOnline Feature Output")
print("---------------------")
print(online_df.to_string(index=False))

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

X_online = online_df[model_features]

model = joblib.load(MODEL_FILE)

prediction = model.predict(X_online)[0]

print("\nFinal Prediction")
print("----------------")
print(f"Student: {student_id}")
print(f"Predicted Employability Score: {prediction:.2f}")

prediction_file = RESULTS_DIR / "online_prediction.txt"

with open(prediction_file, "w") as file:
    file.write(
        f"Student: {student_id}\n"
        f"Predicted Employability Score: {prediction:.2f}\n"
    )

print(f"\nPrediction saved to: {prediction_file}")
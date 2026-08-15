from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "4B18.csv"
OUTPUT_FILE = ROOT / "data" / "skill_alignment_features.parquet"

df = pd.read_csv(INPUT_FILE)

df["event_timestamp"] = pd.date_range(
    start="2026-01-01",
    periods=len(df),
    freq="min",
    tz="UTC"
)

df["industry_relevance_score"] = (
    df["Industry_Demand_Score"]
)

df["learning_exposure_score"] = (
    df["Curriculum_Coverage_Score"]
    + df["Practical_Experience_Score"]
) / 2

df["professional_skills_score"] = (
    df["Communication_Score"]
    + df["Problem_Solving_Score"]
    + df["Teamwork_Score"]
) / 3

df["graduate_skill_gap_engineered"] = (
    df["Industry_Demand_Score"]
    - df["Graduate_Proficiency_Score"]
)

df["curriculum_skill_gap_engineered"] = (
    df["Industry_Demand_Score"]
    - df["Curriculum_Coverage_Score"]
)

features = df[
    [
        "Record_ID",
        "event_timestamp",
        "Graduate_Proficiency_Score",
        "Industry_Demand_Score",
        "Graduate_Skill_Gap",
        "Curriculum_Skill_Gap",
        "Curriculum_Industry_Alignment_Percentage",
        "Practical_Experience_Score",
        "Communication_Score",
        "Problem_Solving_Score",
        "Teamwork_Score",
        "industry_relevance_score",
        "learning_exposure_score",
        "professional_skills_score",
        "graduate_skill_gap_engineered",
        "curriculum_skill_gap_engineered",
        "Employability_Score"
    ]
].copy()

features = features.rename(
    columns={
        "Record_ID": "record_id",
        "Graduate_Proficiency_Score": "graduate_proficiency_score",
        "Industry_Demand_Score": "industry_demand_score",
        "Graduate_Skill_Gap": "graduate_skill_gap",
        "Curriculum_Skill_Gap": "curriculum_skill_gap",
        "Curriculum_Industry_Alignment_Percentage": "curriculum_industry_alignment_percentage",
        "Practical_Experience_Score": "practical_experience_score",
        "Communication_Score": "communication_score",
        "Problem_Solving_Score": "problem_solving_score",
        "Teamwork_Score": "teamwork_score",
        "Employability_Score": "employability_score"
    }
)

features.to_parquet(
    OUTPUT_FILE,
    index=False
)

print("Feature engineering completed successfully")
print(f"Input file: {INPUT_FILE}")
print(f"Output file: {OUTPUT_FILE}")
print(f"Records: {len(features)}")

print("\nFeature columns:")
for column in features.columns:
    print(column)

print("\nFirst 5 records:")
print(features.head().to_string())
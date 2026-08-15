from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field
from feast.types import Float32
from feast.infra.offline_stores.file_source import FileSource


ROOT = Path(__file__).resolve().parents[1]

source = FileSource(
    path=str(ROOT / "data" / "skill_alignment_features.parquet"),
    timestamp_field="event_timestamp",
)

student = Entity(
    name="student",
    join_keys=["record_id"],
    description="CSE student skill alignment record",
)

student_skill_alignment_features = FeatureView(
    name="student_skill_alignment_features",
    entities=[student],
    ttl=timedelta(days=3650),
    schema=[
        Field(
            name="graduate_proficiency_score",
            dtype=Float32,
        ),
        Field(
            name="industry_demand_score",
            dtype=Float32,
        ),
        Field(
            name="graduate_skill_gap",
            dtype=Float32,
        ),
        Field(
            name="curriculum_skill_gap",
            dtype=Float32,
        ),
        Field(
            name="curriculum_industry_alignment_percentage",
            dtype=Float32,
        ),
        Field(
            name="practical_experience_score",
            dtype=Float32,
        ),
        Field(
            name="communication_score",
            dtype=Float32,
        ),
        Field(
            name="problem_solving_score",
            dtype=Float32,
        ),
        Field(
            name="teamwork_score",
            dtype=Float32,
        ),
        Field(
            name="industry_relevance_score",
            dtype=Float32,
        ),
        Field(
            name="learning_exposure_score",
            dtype=Float32,
        ),
        Field(
            name="professional_skills_score",
            dtype=Float32,
        ),
        Field(
            name="graduate_skill_gap_engineered",
            dtype=Float32,
        ),
        Field(
            name="curriculum_skill_gap_engineered",
            dtype=Float32,
        ),
        Field(
            name="employability_score",
            dtype=Float32,
        ),
    ],
    online=True,
    source=source,
)

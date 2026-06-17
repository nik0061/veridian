"""Pydantic output models for all VERIDIAN agents."""

from pydantic import BaseModel, Field


class EmployeeRecord(BaseModel):
    employee_id:     str
    employee_name:   str
    age:             int
    department:      str
    office_location: str
    email:           str


class IntelResult(BaseModel):
    query:                str
    retrieved_chunks:     list[str]
    source_urls:          list[str]
    locations_mentioned:  list[str]
    answer:               str
    retrieval_confidence: float = Field(ge=0.0, le=1.0, description="Top chunk cosine score")


class RecordsResult(BaseModel):
    query:         str
    sql_executed:  str
    rows_returned: int
    employees:     list[EmployeeRecord]
    answer:        str


class FusionResult(BaseModel):
    employee:                  EmployeeRecord
    weather_location_matched:  str
    weather_summary:           str
    location_match_confidence: float = Field(ge=0.0, le=1.0)
    answer:                    str
    sources:                   list[str]


class CriticVerdict(BaseModel):
    grounded:              bool
    confidence:            float = Field(ge=0.0, le=1.0)
    unsupported_claims:    list[str]
    suggested_correction:  str | None
    source_citations:      list[str]


class GuardrailOutput(BaseModel):
    is_relevant:     bool
    reason:          str
    detected_intent: str  # "weather_query"|"employee_query"|"fusion_query"|"off_topic"

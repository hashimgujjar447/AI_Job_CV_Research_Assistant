from pydantic import BaseModel, Field


class JobAnalysis(BaseModel):

    eligibility: str = Field(
        description="Eligible, Not Eligible, or Unclear"
    )

    matched_requirements: list[str] = Field(
        description="Requirements explicitly supported by the resume"
    )

    missing_requirements: list[str] = Field(
        description="Requirements not supported by the resume"
    )

    explanation: str = Field(
        description="Evidence-based explanation of the result"
    )
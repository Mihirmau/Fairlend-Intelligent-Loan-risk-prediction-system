from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class V2ApplicantInput(BaseModel):

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Age: int = Field(ge=18, le=69)
    Income: float = Field(ge=15000, le=149999)
    LoanAmount: float = Field(ge=5000, le=249999)
    CreditScore: int = Field(ge=300, le=849)
    MonthsEmployed: int = Field(ge=0, le=119)
    NumCreditLines: int = Field(ge=1, le=4)
    InterestRate: float = Field(ge=2.0, le=25.0)
    LoanTerm: int = Field(ge=12, le=60)
    DTIRatio: float = Field(ge=0.1, le=0.9)
    Education: Literal["Bachelor's", "High School", "Master's", "PhD"]
    EmploymentType: Literal["Full-time", "Part-time", "Self-employed", "Unemployed"]
    MaritalStatus: Literal["Divorced", "Married", "Single"]
    HasMortgage: Literal["No", "Yes"]
    HasDependents: Literal["No", "Yes"]
    LoanPurpose: Literal["Auto", "Business", "Education", "Home", "Other"]
    HasCoSigner: Literal["No", "Yes"]


class V2PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    applicant: V2ApplicantInput
    model_id: str = "xgboost"


class V2WhatIfRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    applicant: V2ApplicantInput
    model_id: str = "xgboost"


class V2CounterfactualRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    applicant: V2ApplicantInput
    model_id: str = "xgboost"
    num_counterfactuals: int = Field(default=3, ge=3, le=5)


class V2EbmLocalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    applicant: V2ApplicantInput
    model_id: str = "ebm"


class V2AssistantMessage(BaseModel):

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100000)


class V2AssistantRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    level: Literal["Beginner", "Advanced"] = "Beginner"
    prediction_id: str | None = Field(default=None, max_length=64)
    history: list[V2AssistantMessage] = Field(default_factory=list, max_length=12)

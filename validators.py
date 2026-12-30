import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

APPROVED_SERVICES = frozenset({"payments-api", "auth-api", "search-service"})
Severity = Literal["P1", "P2", "P3", "P4"]

CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class ServiceMetricsInput(BaseModel):
    service_name: str = Field(..., min_length=2, max_length=64)

    @field_validator("service_name")
    @classmethod
    def validate_service(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("service_name cannot be empty.")
        if cleaned not in APPROVED_SERVICES:
            raise ValueError(
                f"Unknown service '{cleaned}'. Approved services: {sorted(APPROVED_SERVICES)}"
            )
        return cleaned


class RunbookSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        cleaned = CONTROL_CHARS_RE.sub(" ", value).strip()
        if len(cleaned) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters.")
        return cleaned


class CreateTicketInput(BaseModel):
    service_name: str = Field(..., min_length=2, max_length=64)
    severity: Severity
    summary: str = Field(..., min_length=10, max_length=240)

    @field_validator("service_name")
    @classmethod
    def validate_service(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("service_name cannot be empty.")
        if cleaned not in APPROVED_SERVICES:
            raise ValueError(
                f"Service '{cleaned}' is not in approved registry: {sorted(APPROVED_SERVICES)}"
            )
        return cleaned

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("severity is required (P1, P2, P3, or P4).")
        return value.strip().upper()

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        if CONTROL_CHARS_RE.search(value):
            raise ValueError("summary must not contain control characters.")
        cleaned = " ".join(value.split())
        if len(cleaned) < 10:
            raise ValueError("summary must be at least 10 meaningful characters.")
        if re.search(r"<script|javascript:", cleaned, re.IGNORECASE):
            raise ValueError("summary contains disallowed script content.")
        return cleaned

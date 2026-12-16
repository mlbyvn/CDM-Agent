from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    """Natural-language CDM query"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2_000)
    model_id: str | None = Field(default=None, min_length=1)
    session_id: str = None


class HealthResponse(BaseModel):
    """Basic process health response"""

    status: Literal["ok"] = "ok"

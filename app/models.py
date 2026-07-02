"""Pydantic models for the SHL Assessment Recommender API."""

from pydantic import BaseModel, Field, field_validator
from typing import List


class Message(BaseModel):
    """A single message in the conversation history."""
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., description="The message content")

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class ChatRequest(BaseModel):
    """Request body for POST /chat."""
    messages: List[Message] = Field(
        ...,
        description="Full conversation history in chronological order",
        min_length=1,
    )


class Recommendation(BaseModel):
    """A single assessment recommendation."""
    name: str = Field(..., description="Assessment name from the SHL catalog")
    url: str = Field(..., description="Catalog URL for the assessment")
    test_type: str = Field(
        ...,
        description="Primary assessment type code: K, P, A, S, C, D, Sim, or E",
    )


class ChatResponse(BaseModel):
    """Response body for POST /chat — schema is non-negotiable."""
    reply: str = Field(..., description="The agent's text reply")
    recommendations: List[Recommendation] = Field(
        default_factory=list,
        description="Empty when gathering context; 1–10 items when recommending",
    )
    end_of_conversation: bool = Field(
        default=False,
        description="True only when the agent considers the task complete",
    )


class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str = "ok"

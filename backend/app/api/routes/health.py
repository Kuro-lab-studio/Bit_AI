"""Service health endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    """Health-check response schema."""

    status: Literal["ok"]


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Report that the API process is ready to serve requests."""
    return HealthResponse(status="ok")

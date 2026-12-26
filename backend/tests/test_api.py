"""Tests for the public HTTP API."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_reports_ok() -> None:
    """The versioned health endpoint returns its documented response."""
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_endpoint_allows_configured_frontend_origin() -> None:
    """The local frontend can call the health endpoint through CORS."""
    response = client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_unknown_route_returns_not_found() -> None:
    """Unknown API paths retain FastAPI's standard not-found response."""
    response = client.get("/api/v1/not-a-route")

    assert response.status_code == 404

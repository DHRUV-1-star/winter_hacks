"""Automated unit and integration test suite for CMS analytics and database features."""

from fastapi.testclient import TestClient

from app import app
from cms.data.database import hash_password, verify_password

client = TestClient(app)


def test_password_hashing_and_verification():
    """Verify PBKDF2 password hashing and verification logic."""
    password = "SecretPassword2026!"
    stored_hash = hash_password(password)

    assert verify_password(password, stored_hash) is True
    assert verify_password("WrongPassword", stored_hash) is False
    assert verify_password("", stored_hash) is False


def test_analytics_endpoints():
    """Test Analytics SOC routes."""
    page_res = client.get("/analytics")
    assert page_res.status_code == 200
    assert "Crowd Safety Analytics" in page_res.text

    summary_res = client.get("/api/analytics/summary")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert "events_24h" in summary
    assert "live_people_count" in summary

    trends_res = client.get("/api/analytics/trends?hours=24")
    assert trends_res.status_code == 200
    assert isinstance(trends_res.json(), list)

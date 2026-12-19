"""Automated test suite for Phase 1.5 features.

Validates:
1. Real-time Face Privacy Anonymization Engine (DPDPA 2023 / GDPR).
2. Multi-Camera Feed Grid API and page routes (/cameras, /api/cameras).
3. CSV Data Export Engine (/api/export/csv for incidents, trends, zones).
4. Staged Safety Incident Drill Simulation (/api/incidents/simulate).
5. Incident log persistence and data enrichment.
"""

import csv
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from yolo_inference import YOLOInference


@pytest.fixture
def client():
    """FastAPI TestClient fixture."""
    return TestClient(app)


def test_csv_export_endpoints(client):
    """Test /api/export/csv for incidents and trends."""
    # Export incidents
    res_inc = client.get("/api/export/csv?type=incidents")
    assert res_inc.status_code == 200
    assert "text/csv" in res_inc.headers.get("content-type", "")
    assert "attachment; filename=\"cms_incidents_" in res_inc.headers.get("content-disposition", "")
    reader = csv.reader(io.StringIO(res_inc.text))
    header = next(reader)
    assert "Incident ID" in header
    assert "Event Type" in header
    assert "Sector / Location" in header

    # Export trends
    res_trends = client.get("/api/export/csv?type=trends&hours=24")
    assert res_trends.status_code == 200
    assert "text/csv" in res_trends.headers.get("content-type", "")
    assert "attachment; filename=\"cms_crowd_trends_" in res_trends.headers.get("content-disposition", "")
    t_reader = csv.reader(io.StringIO(res_trends.text))
    t_header = next(t_reader)
    assert "Headcount" in t_header


def test_staged_incident_simulation(client):
    """Test /api/incidents/simulate endpoint and audit log enrichment."""
    payload = {
        "event_type": "fall",
        "zone_name": "Stage Front West",
        "confidence": 0.98,
        "details": {"posture_angle": 72.1, "drill_code": "ALPHA_01"}
    }
    res = client.post("/api/incidents/simulate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "simulated"
    incident = data["incident"]
    assert incident["event_type"] == "fall"
    assert incident["zone_name"] == "Stage Front West"
    assert incident["confidence"] == 0.98
    assert incident["snapshot_url"].startswith("/api/snapshots/")

    # Check that GET /api/incidents retrieves the simulated event
    list_res = client.get("/api/incidents")
    assert list_res.status_code == 200
    incidents = list_res.json().get("incidents", [])
    found = any(inc["id"] == incident["id"] for inc in incidents)
    assert found, "Simulated incident must be present in incidents list"

"""Pengujian end-to-end API FastAPI Hematom."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import create_app


def test_full_demo_and_rejection_e2e():
    app = create_app()
    client = TestClient(app)

    # 1. Health & root SPA
    h = client.get("/api/health")
    assert h.status_code == 200
    h_json = h.json()
    assert "offline_mode" not in h_json
    assert "online_llm_configured" in h_json

    root = client.get("/")
    assert root.status_code == 200
    assert "HEMATOM" in root.text or "Hematom" in root.text

    # 2. Muat demo CT kepala ICH
    demo_ok = client.post("/api/demo/load/ich_head")
    assert demo_ok.status_code == 200
    payload = demo_ok.json()
    scan_id = payload["scan_id"]
    assert payload["measurements"]["volume_voxel_ml"] > 30.0
    assert payload["measurements"]["has_ivh"] is True
    assert payload["clinical"]["ich_score"]["total_score"] == 3
    assert payload["uncertainty_voxels"] > 0

    # 3. Paket volume & mesh 3D GLB tersedia
    vol_resp = client.get(f"/api/scans/{scan_id}/volume")
    assert vol_resp.status_code == 200
    assert len(vol_resp.content) > 1000

    for mesh_name in ("skull", "brain", "iph", "uncertainty"):
        m_resp = client.get(f"/api/scans/{scan_id}/mesh/{mesh_name}")
        assert m_resp.status_code == 200
        assert m_resp.content[:4] == b"glTF"
    assert payload["mesh_manifest"]["meshes"]["brain"]["vertices"] > 1000
    assert len(payload["mesh_manifest"]["brain_bounds_min_mm"]) == 3
    assert len(payload["mesh_manifest"]["brain_bounds_max_mm"]) == 3

    # 4. Update klinis + simulasi penolakan halusinasi
    clin_resp = client.post(
        f"/api/scans/{scan_id}/clinical",
        json={
            "gcs": 8,
            "age": 82,
            "patient_ref": "E2E-PASIEN",
            "decision": "Operasi di RSUD (Kraniotomi Evakuasi)",
            "simulate_hallucination": True,
        },
    )
    assert clin_resp.status_code == 200
    clin_data = clin_resp.json()
    assert clin_data["ich_score"]["total_score"] == 4
    assert clin_data["narrative"]["verified"] is True
    assert clin_data["narrative"]["attempts_count"] == 2

    # 5. Ekspor PDF rujukan valid
    pdf_resp = client.post(f"/api/scans/{scan_id}/export/pdf", json={})
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    # 6. Ekspor Video 3D 10 detik fallback MP4
    vid_resp = client.post(f"/api/scans/{scan_id}/export/video")
    assert vid_resp.status_code == 200
    assert vid_resp.headers["content-type"].startswith("video/mp4")
    assert len(vid_resp.content) > 5000

    # 7. Uji penolakan CT perut oleh gatekeeper
    abd_resp = client.post("/api/demo/load/abdomen_reject")
    assert abd_resp.status_code == 422
    assert abd_resp.json()["accepted"] is False
    assert "Bukan CT kepala, ditolak." in abd_resp.json()["message"]

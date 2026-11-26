"""Pengujian verifikator angka ketat dan loop penolakan halusinasi narasi."""

from __future__ import annotations

from backend.clinical.guidelines import evaluate_guidelines
from backend.clinical.ich_score import calculate_ich_score
from backend.clinical.measurements import Abc2Measurement, ClinicalMeasurements, MidlineShiftMeasurement
from backend.clinical.narrative import generate_verified_narrative
from backend.clinical.verifier import build_canonical_numbers, verify_narrative_numbers


def _sample_clinical():
    m = ClinicalMeasurements(
        volume_voxel_ml=38.0,
        subtype_volumes_ml={"iph": 36.2, "edh": 0.0, "sdh": 0.0, "ivh": 1.8},
        abc2=Abc2Measurement(
            a_cm=5.2,
            b_cm=4.2,
            c_cm=4.0,
            volume_abc2_ml=43.7,
            z_max_index=18,
            effective_slices=8.0,
        ),
        discrepancy_pct=15.0,
        max_thickness_mm=32.0,
        midline_shift=MidlineShiftMeasurement(
            shift_mm=6.5,
            direction="kiri",
            z_index=18,
            ideal_x=64.0,
            shifted_x=68.0,
            y_min=10.0,
            y_max=115.0,
        ),
        has_ivh=True,
        location_compartment="supratentorial",
        dominant_subtype="iph",
    )
    ich = calculate_ich_score(gcs=10, age=64, volume_ml=38.0, has_ivh=True, is_infratentorial=False)
    gl = evaluate_guidelines(m, ich)
    return m, ich, gl


def test_verifier_accepts_indonesian_decimals():
    m, ich, _ = _sample_clinical()
    canonical = build_canonical_numbers(m, ich)
    text = (
        "Pasien umur 64 tahun, GCS 10. Volume voxel 38,0 mL, ABC/2 43,7 mL, "
        "selisih 15%, midline shift 6,5 mm, ICH score 3/6."
    )
    res = verify_narrative_numbers(text, canonical)
    assert res.passed is True
    assert res.mismatches == []
    assert res.missing_fields == []


def test_verifier_rejects_mismatched_numbers():
    m, ich, _ = _sample_clinical()
    canonical = build_canonical_numbers(m, ich)
    bad_text = (
        "Pasien umur 64 tahun, GCS 10. Volume voxel 52,0 mL, ABC/2 43,7 mL, "
        "selisih 15%, midline shift 6,5 mm, ICH score 1/6."
    )
    res = verify_narrative_numbers(bad_text, canonical)
    assert res.passed is False
    bad_fields = {mm.field for mm in res.mismatches}
    assert "volume_voxel_ml" in bad_fields
    assert "ich_score" in bad_fields


def test_narrative_rejects_hallucination_and_retries_until_valid():
    m, ich, gl = _sample_clinical()
    res = generate_verified_narrative(
        m,
        ich,
        gl,
        patient_ref="TEST-01",
        simulate_hallucination=True,
        allow_ollama=False,
    )
    assert res.verified is True
    assert res.attempts_count == 2
    assert res.attempts[0].accepted is False
    assert res.attempts[1].accepted is True
    assert "38,0 mL" in res.final_text

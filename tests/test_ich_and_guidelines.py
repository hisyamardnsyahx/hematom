"""Pengujian ICH Score Hemphill (0-6) dan checklist indikasi bedah AHA/ASA 2022 & BTF."""

from __future__ import annotations

from backend.clinical.guidelines import evaluate_guidelines
from backend.clinical.ich_score import calculate_ich_score
from backend.clinical.measurements import Abc2Measurement, ClinicalMeasurements, MidlineShiftMeasurement


def _make_meas(
    *,
    total_ml: float,
    iph_ml: float = 0.0,
    edh_ml: float = 0.0,
    sdh_ml: float = 0.0,
    ivh_ml: float = 0.0,
    thickness_mm: float = 12.0,
    mls_mm: float = 3.0,
    location: str = "supratentorial",
) -> ClinicalMeasurements:
    return ClinicalMeasurements(
        volume_voxel_ml=total_ml,
        subtype_volumes_ml={"iph": iph_ml, "edh": edh_ml, "sdh": sdh_ml, "ivh": ivh_ml},
        abc2=Abc2Measurement(
            a_cm=4.0,
            b_cm=3.0,
            c_cm=2.0,
            volume_abc2_ml=total_ml,
            z_max_index=15,
            effective_slices=6.0,
        ),
        discrepancy_pct=5.0,
        max_thickness_mm=thickness_mm,
        midline_shift=MidlineShiftMeasurement(
            shift_mm=mls_mm,
            direction="kiri" if mls_mm >= 1.0 else "simetris",
            z_index=15,
            ideal_x=64.0,
            shifted_x=64.0 + mls_mm,
            y_min=10.0,
            y_max=110.0,
        ),
        has_ivh=ivh_ml >= 0.2,
        location_compartment=location,  # type: ignore[arg-type]
        dominant_subtype="iph",
    )


def test_ich_score_all_boundaries():
    # Skor 0: GCS 13-15, vol < 30, no IVH, supra, age < 80
    s0 = calculate_ich_score(gcs=13, age=79, volume_ml=29.9, has_ivh=False, is_infratentorial=False)
    assert s0.total_score == 0
    assert s0.mortality_30d_pct == 0

    # Skor 6: GCS 3-4 (+2), vol >= 30 (+1), IVH (+1), infra (+1), age >= 80 (+1)
    s6 = calculate_ich_score(gcs=4, age=80, volume_ml=30.0, has_ivh=True, is_infratentorial=True)
    assert s6.total_score == 6
    assert s6.components.gcs_points == 2
    assert s6.mortality_30d_pct == 100

    # Batas GCS 5 vs 12 (+1), demo kasus skor 3
    s3 = calculate_ich_score(gcs=10, age=64, volume_ml=38.0, has_ivh=True, is_infratentorial=False)
    assert s3.total_score == 3
    assert s3.mortality_30d_pct == 72


def test_guidelines_triggers_aha_and_btf():
    # Serebelar >= 15 mL menyala
    m_cereb = _make_meas(total_ml=16.5, iph_ml=16.5, location="infratentorial")
    ich_c = calculate_ich_score(gcs=11, age=60, volume_ml=16.5, has_ivh=False, is_infratentorial=True)
    g_c = {item.id: item.status for item in evaluate_guidelines(m_cereb, ich_c)}
    assert g_c["aha_cerebellar_15ml"] == "triggered"
    assert g_c["aha_supratentorial_30ml"] == "not_triggered"

    # Supratentorial >= 30 mL + EDH > 30 mL + SDH > 10 mm + MLS > 5 mm
    m_trauma = _make_meas(total_ml=42.0, edh_ml=32.0, sdh_ml=10.0, thickness_mm=13.0, mls_mm=6.5)
    ich_t = calculate_ich_score(gcs=9, age=45, volume_ml=42.0, has_ivh=False, is_infratentorial=False)
    g_t = {item.id: item.status for item in evaluate_guidelines(m_trauma, ich_t)}
    assert g_t["btf_edh_30ml"] == "triggered"
    assert g_t["btf_sdh_10mm_mls5"] == "triggered"
    assert g_t["mass_effect_mls_5mm"] == "triggered"

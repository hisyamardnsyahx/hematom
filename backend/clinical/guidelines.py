"""Evaluasi checklist indikasi bedah berdasarkan AHA/ASA 2022 dan Brain Trauma Foundation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from backend.clinical.ich_score import IchScoreResult
from backend.clinical.measurements import ClinicalMeasurements


class ChecklistItem(BaseModel):
    id: str
    title: str
    status: Literal["triggered", "not_triggered", "warning"]
    measured_text: str
    threshold_text: str
    source: str
    verification_note: str


def evaluate_guidelines(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    *,
    is_infratentorial: bool | None = None,
) -> list[ChecklistItem]:
    """Evaluasi kriteria indikasi evakuasi / konsultasi bedah saraf."""
    infra = (
        is_infratentorial
        if is_infratentorial is not None
        else (measurements.location_compartment == "infratentorial")
    )
    vol_total = measurements.volume_voxel_ml
    subtypes = measurements.subtype_volumes_ml
    iph_ml = subtypes.get("iph", 0.0)
    edh_ml = subtypes.get("edh", 0.0)
    sdh_ml = subtypes.get("sdh", 0.0)
    thickness = measurements.max_thickness_mm
    mls = measurements.midline_shift.shift_mm
    disc = measurements.discrepancy_pct

    items: list[ChecklistItem] = []

    # 1. AHA/ASA 2022: Perdarahan Serebelar / Infratentorial >= 15 mL
    cerebellar_vol = iph_ml if iph_ml > 0 else vol_total
    trig_infra = infra and cerebellar_vol >= 15.0
    items.append(
        ChecklistItem(
            id="aha_cerebellar_15ml",
            title="Perdarahan Serebelar / Infratentorial >= 15 mL",
            status="triggered" if trig_infra else "not_triggered",
            measured_text=(
                f"{cerebellar_vol:.1f} mL ({'infratentorial' if infra else 'supratentorial'})"
            ),
            threshold_text="Kompartemen infratentorial dengan volume >= 15 mL",
            source="AHA/ASA ICH Guideline 2022 (Class 1)",
            verification_note="Indikasi dekompresi fosa posterior segera; sesuaikan dengan PNPK dan protokol RS.",
        )
    )

    # 2. AHA/ASA 2022: ICH Supratentorial >= 30 mL
    supra_vol = iph_ml if iph_ml > 0 else vol_total
    trig_supra = (not infra) and supra_vol >= 30.0
    items.append(
        ChecklistItem(
            id="aha_supratentorial_30ml",
            title="Perdarahan Supratentorial >= 30 mL (Evaluasi Evakuasi)",
            status="triggered" if trig_supra else "not_triggered",
            measured_text=(
                f"{supra_vol:.1f} mL ({'supratentorial' if not infra else 'infratentorial'})"
            ),
            threshold_text="Kompartemen supratentorial dengan volume >= 30 mL",
            source="AHA/ASA ICH Guideline 2022 (Class 2a/2b)",
            verification_note="Pertimbangkan evakuasi bedah / MIS bersama DPJP bedah saraf sesuai klinis.",
        )
    )

    # 3. Brain Trauma Foundation: EDH > 30 mL
    trig_edh = edh_ml > 30.0 or (edh_ml >= 5.0 and thickness >= 15.0 and edh_ml > 30.0)
    items.append(
        ChecklistItem(
            id="btf_edh_30ml",
            title="Hematoma Epidural (EDH) > 30 mL",
            status="triggered" if trig_edh else "not_triggered",
            measured_text=f"EDH {edh_ml:.1f} mL · tebal maks {thickness:.1f} mm",
            threshold_text="Volume EDH > 30 mL (indikasi evakuasi tanpa memandang GCS)",
            source="Brain Trauma Foundation (BTF)",
            verification_note="Indikasi kraniotomi evakuasi segera sesuai kesiapan kamar operasi atau rujukan cito.",
        )
    )

    # 4. Brain Trauma Foundation: SDH tebal > 10 mm atau MLS > 5 mm
    has_sdh = sdh_ml >= 2.0
    trig_sdh = has_sdh and (thickness > 10.0 or mls > 5.0)
    items.append(
        ChecklistItem(
            id="btf_sdh_10mm_mls5",
            title="Hematoma Subdural (SDH) Tebal > 10 mm atau Midline Shift > 5 mm",
            status="triggered" if trig_sdh else "not_triggered",
            measured_text=f"SDH {sdh_ml:.1f} mL · tebal {thickness:.1f} mm · MLS {mls:.1f} mm",
            threshold_text="Tebal SDH > 10 mm atau pergeseran garis tengah > 5 mm",
            source="Brain Trauma Foundation (BTF)",
            verification_note="Indikasi evakuasi bedah pada SDH akut bila kriteria anatomis terpenuhi.",
        )
    )

    # 5. Pergeseran Garis Tengah (Midline Shift) >= 5 mm
    trig_mls = mls >= 5.0
    items.append(
        ChecklistItem(
            id="mass_effect_mls_5mm",
            title="Pergeseran Garis Tengah (Midline Shift) >= 5 mm",
            status="triggered" if trig_mls else "not_triggered",
            measured_text=f"{mls:.1f} mm (ke {measurements.midline_shift.direction})" if mls >= 1.0 else "Simetris (< 1,0 mm)",
            threshold_text="Pergeseran >= 5,0 mm menandakan efek massa bermakna",
            source="Konsensus Efek Massa Intrakranial",
            verification_note="Korelasikan dengan penurunan GCS, anisokoria pupil, dan refleks batang otak.",
        )
    )

    # 6. Perdarahan Intraventrikel (IVH)
    items.append(
        ChecklistItem(
            id="ivh_evd_eval",
            title="Perdarahan Intraventrikel (IVH) — Risiko Hidrosefalus",
            status="triggered" if measurements.has_ivh else "not_triggered",
            measured_text=(
                f"Positif ({subtypes.get('ivh', 0.0):.1f} mL)"
                if measurements.has_ivh
                else "Tidak terdeteksi"
            ),
            threshold_text="Darah intraventrikel -> evaluasi pemasangan EVD",
            source="AHA/ASA ICH Guideline 2022",
            verification_note="Menambah +1 pada Skor ICH; pantau risiko obstruksi cairan serebrospinal.",
        )
    )

    # 7. Peringatan Ketidaksesuaian Voxel vs ABC/2 > 20%
    if disc > 20.0:
        items.append(
            ChecklistItem(
                id="abc2_discrepancy_warning",
                title="Perbedaan Volume Voxel vs ABC/2 > 20%",
                status="warning",
                measured_text=f"Selisih {disc:.1f}% (Voxel {vol_total:.1f} vs ABC/2 {measurements.abc2.volume_abc2_ml:.1f} mL)",
                threshold_text="Selisih > 20% lazim pada gumpalan ireguler atau multifokal",
                source="Validasi Pengukuran Volumetrik",
                verification_note="Rumus ABC/2 cenderung bias pada bentuk non-elipsoid; verifikasi ulang batas segmentasi pada irisan 2D.",
            )
        )

    # Tambahan indikator risiko tinggi ICH Score >= 3
    if ich_score.total_score >= 3:
        items.append(
            ChecklistItem(
                id="high_ich_score",
                title="Skor ICH >= 3 (Risiko Mortalitas Tinggi)",
                status="warning",
                measured_text=f"Skor ICH {ich_score.total_score}/6 (GCS {ich_score.gcs})",
                threshold_text="Skor >= 3 membutuhkan koordinasi cito bedah saraf & ruang intensif",
                source="Hemphill et al., Stroke 2001",
                verification_note="Stratifikasi prognosis populasi; tidak digunakan sebagai dasar pembatasan terapi.",
            )
        )

    return items

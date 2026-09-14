"""Generator narasi rujukan SBAR Bahasa Indonesia dengan verifikasi angka ketat."""

from __future__ import annotations

import httpx
from pydantic import BaseModel

from backend.clinical.guidelines import ChecklistItem
from backend.clinical.ich_score import IchScoreResult
from backend.clinical.measurements import ClinicalMeasurements
from backend.clinical.verifier import (
    VerificationResult,
    build_canonical_numbers,
    verify_narrative_numbers,
)
from backend.config import (
    CLINICAL_DISCLAIMER,
    LLM_API_KEY,
    LLM_API_URL,
    LLM_MODEL,
    OLLAMA_MODEL,
    OLLAMA_URL,
)


class NarrativeAttempt(BaseModel):
    attempt: int
    engine: str
    accepted: bool
    draft_text: str
    verification: VerificationResult


class NarrativeResult(BaseModel):
    final_text: str
    engine_used: str
    verified: bool
    attempts_count: int
    attempts: list[NarrativeAttempt] = []
    verification: VerificationResult


def _fmt_id(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def build_deterministic_sbar(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    guidelines: list[ChecklistItem],
    *,
    patient_ref: str = "Pasien IGD",
    decision: str = "Rujuk ke Bedah Saraf RS Pengampu",
) -> str:
    """Bangun teks rujukan SBAR Bahasa Indonesia yang 100% setia pada hitungan terkunci."""
    subtypes = measurements.subtype_volumes_ml
    active_subtypes = [
        f"{name.upper()} {_fmt_id(vol)} mL"
        for name, vol in subtypes.items()
        if vol > 0
    ]
    subtype_str = ", ".join(active_subtypes) if active_subtypes else "Tidak ada subtipe dominan"

    triggered = [item.title for item in guidelines if item.status == "triggered"]
    checklist_str = (
        "; ".join(triggered)
        if triggered
        else "Belum ada kriteria indikasi bedah cito yang terpenuhi"
    )

    ivh_text = (
        f"Ya ({_fmt_id(subtypes.get('ivh', 0.0))} mL)"
        if measurements.has_ivh
        else "Tidak"
    )
    loc_text = (
        "Infratentorial"
        if measurements.location_compartment == "infratentorial"
        else "Supratentorial"
    )

    return (
        f"RESUME KONSULTASI / RUJUKAN SBAR — {patient_ref}\n"
        f"S (Situasi): Pasien umur {ich_score.age} tahun, GCS {ich_score.gcs}. "
        f"Rencana penatalaksanaan dokter RSUD: {decision}.\n"
        f"B (Hasil CT Kepala Non-Kontras): Perdarahan intrakranial kompartemen {loc_text} "
        f"({subtype_str}). Volume voxel {_fmt_id(measurements.volume_voxel_ml)} mL, "
        f"estimasi ABC/2 {_fmt_id(measurements.abc2.volume_abc2_ml)} mL "
        f"(selisih {round(measurements.discrepancy_pct)}%). "
        f"Ketebalan maksimal {_fmt_id(measurements.max_thickness_mm)} mm, "
        f"midline shift {_fmt_id(measurements.midline_shift.shift_mm)} mm "
        f"({measurements.midline_shift.direction}), keterlibatan IVH: {ivh_text}.\n"
        f"A (Penilaian): ICH score {ich_score.total_score}/6 "
        f"(mortalitas 30 hari studi populasi {ich_score.mortality_30d_pct}%). "
        f"Kriteria pedoman terpenuhi: {checklist_str}.\n"
        f"R (Rekomendasi): Mohon konsultasi dan advis tindak lanjut dokter spesialis bedah saraf "
        f"sesuai kondisi klinis terkini. {CLINICAL_DISCLAIMER}"
    )


def _build_llm_prompt(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    guidelines: list[ChecklistItem],
    *,
    decision: str,
    correction_feedback: str = "",
) -> str:
    canonical = build_canonical_numbers(measurements, ich_score)
    triggered = [g.title for g in guidelines if g.status == "triggered"]
    prompt = (
        "Anda asisten ringkasan klinis IGD RSUD berbahasa Indonesia. "
        "Tulis narasi rujukan SBAR singkat (maks 120 kata) dengan WAJIB memakai angka persis ini:\n"
        f"- Umur: {canonical['age']} tahun\n"
        f"- GCS: {canonical['gcs']}\n"
        f"- Volume voxel: {_fmt_id(canonical['volume_voxel_ml'])} mL\n"
        f"- ABC/2: {_fmt_id(canonical['volume_abc2_ml'])} mL\n"
        f"- Selisih: {round(canonical['discrepancy_pct'])}%\n"
        f"- Ketebalan maksimum: {_fmt_id(canonical['max_thickness_mm'])} mm\n"
        f"- Midline shift: {_fmt_id(canonical['midline_shift_mm'])} mm\n"
        f"- ICH score: {canonical['ich_score']}/6\n"
        f"- Lokasi: {measurements.location_compartment}\n"
        f"- Keputusan dokter: {decision}\n"
        f"- Indikasi aktif: {', '.join(triggered) if triggered else 'Tidak ada'}\n"
        f"- Wajib akhiri dengan: {CLINICAL_DISCLAIMER}\n"
        "Dilarang mengubah atau menambah angka medis lain.\n"
    )
    if correction_feedback:
        prompt += f"\nKOREKSI WAJIB DARI PENOLAKAN SEBELUMNYA:\n{correction_feedback}\n"
    return prompt


def _try_online_llm_sbar(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    guidelines: list[ChecklistItem],
    *,
    decision: str,
    correction_feedback: str = "",
) -> str | None:
    """Panggil endpoint LLM OpenAI-compatible online bila dikonfigurasi."""
    if not LLM_API_URL or not LLM_API_KEY:
        return None
    prompt = _build_llm_prompt(
        measurements,
        ich_score,
        guidelines,
        decision=decision,
        correction_feedback=correction_feedback,
    )
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                LLM_API_URL,
                headers={
                    "Authorization": f"Bearer {LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    text = ((choices[0].get("message") or {}).get("content") or "").strip()
                    return text or None
    except Exception:
        return None
    return None


def _try_ollama_sbar(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    guidelines: list[ChecklistItem],
    *,
    patient_ref: str,
    decision: str,
    correction_feedback: str = "",
) -> str | None:
    """Panggil Ollama lokal bila aktif; kembalikan None secepat mungkin jika tidak tersedia."""
    prompt = _build_llm_prompt(
        measurements,
        ich_score,
        guidelines,
        decision=decision,
        correction_feedback=correction_feedback,
    )

    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                text = (data.get("response") or "").strip()
                return text or None
    except Exception:
        return None
    return None


def generate_verified_narrative(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
    guidelines: list[ChecklistItem],
    *,
    patient_ref: str = "Pasien IGD",
    decision: str = "Rujuk ke Bedah Saraf RS Pengampu",
    max_retries: int = 3,
    simulate_hallucination: bool = False,
    allow_ollama: bool = True,
) -> NarrativeResult:
    """Bangun narasi rujukan lalu jalankan loop verifikasi angka; tolak dan ulang bila beda."""
    canonical = build_canonical_numbers(measurements, ich_score)
    attempts: list[NarrativeAttempt] = []
    correction_feedback = ""

    for attempt_idx in range(1, max_retries + 1):
        engine = "sbar_deterministik"
        draft: str | None = None

        if simulate_hallucination and attempt_idx == 1:
            # Simulasi halusinasi angka (salah volume & salah ICH score) untuk uji guardrail
            wrong_vol = round(measurements.volume_voxel_ml + 17.5, 1)
            wrong_ich = (ich_score.total_score + 2) % 7
            engine = "llm_simulasi_halusinasi"
            draft = (
                f"RINGKASAN RUJUKAN SBAR — {patient_ref}\n"
                f"Pasien umur {ich_score.age} tahun, GCS {ich_score.gcs}. "
                f"Volume voxel {_fmt_id(wrong_vol)} mL, ABC/2 {_fmt_id(measurements.abc2.volume_abc2_ml)} mL, "
                f"selisih {round(measurements.discrepancy_pct)}%, "
                f"midline shift {_fmt_id(measurements.midline_shift.shift_mm)} mm, "
                f"ICH score {wrong_ich}/6. Keputusan: {decision}. {CLINICAL_DISCLAIMER}"
            )
        else:
            online_draft = _try_online_llm_sbar(
                measurements,
                ich_score,
                guidelines,
                decision=decision,
                correction_feedback=correction_feedback,
            )
            if online_draft is not None:
                engine = f"online:{LLM_MODEL}"
                draft = online_draft
            elif allow_ollama:
                llm_draft = _try_ollama_sbar(
                    measurements,
                    ich_score,
                    guidelines,
                    patient_ref=patient_ref,
                    decision=decision,
                    correction_feedback=correction_feedback,
                )
                if llm_draft is not None:
                    engine = f"ollama:{OLLAMA_MODEL}"
                    draft = llm_draft

            if draft is None:
                draft = build_deterministic_sbar(
                    measurements,
                    ich_score,
                    guidelines,
                    patient_ref=patient_ref,
                    decision=decision,
                )

        ver = verify_narrative_numbers(draft, canonical)
        attempts.append(
            NarrativeAttempt(
                attempt=attempt_idx,
                engine=engine,
                accepted=ver.passed,
                draft_text=draft,
                verification=ver,
            )
        )

        if ver.passed:
            return NarrativeResult(
                final_text=draft,
                engine_used=engine,
                verified=True,
                attempts_count=attempt_idx,
                attempts=attempts,
                verification=ver,
            )

        reasons = [m.reason for m in ver.mismatches] + [
            f"Kolom wajib hilang: {f}" for f in ver.missing_fields
        ]
        correction_feedback = "; ".join(reasons)

    # Fallback akhir deterministik apabila semua percobaan LLM lokal gagal
    fallback_text = build_deterministic_sbar(
        measurements,
        ich_score,
        guidelines,
        patient_ref=patient_ref,
        decision=decision,
    )
    fallback_ver = verify_narrative_numbers(fallback_text, canonical)
    attempts.append(
        NarrativeAttempt(
            attempt=max_retries + 1,
            engine="sbar_deterministik_fallback",
            accepted=fallback_ver.passed,
            draft_text=fallback_text,
            verification=fallback_ver,
        )
    )
    return NarrativeResult(
        final_text=fallback_text,
        engine_used="sbar_deterministik_fallback",
        verified=fallback_ver.passed,
        attempts_count=len(attempts),
        attempts=attempts,
        verification=fallback_ver,
    )

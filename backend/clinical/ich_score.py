"""Kalkulator ICH Score resmi menurut Hemphill et al. (Stroke 2001)."""

from __future__ import annotations

from pydantic import BaseModel

MORTALITY_30D_BY_SCORE: dict[int, int] = {
    0: 0,
    1: 13,
    2: 26,
    3: 72,
    4: 97,
    5: 100,
    6: 100,
}


class IchScoreComponents(BaseModel):
    gcs_points: int
    volume_points: int
    ivh_points: int
    infratentorial_points: int
    age_points: int


class IchScoreResult(BaseModel):
    total_score: int
    gcs: int
    age: int
    volume_ml: float
    has_ivh: bool
    is_infratentorial: bool
    components: IchScoreComponents
    mortality_30d_pct: int
    mortality_note: str


def calculate_ich_score(
    *,
    gcs: int,
    age: int,
    volume_ml: float,
    has_ivh: bool,
    is_infratentorial: bool,
) -> IchScoreResult:
    """Hitung skor ICH Hemphill (rentang 0-6) secara deterministik."""
    if not (3 <= gcs <= 15):
        raise ValueError(f"GCS harus antara 3 dan 15, diterima {gcs}.")
    if not (0 <= age <= 120):
        raise ValueError(f"Umur harus antara 0 dan 120 tahun, diterima {age}.")

    if gcs <= 4:
        gcs_pts = 2
    elif gcs <= 12:
        gcs_pts = 1
    else:
        gcs_pts = 0

    vol_pts = 1 if volume_ml >= 30.0 else 0
    ivh_pts = 1 if has_ivh else 0
    infra_pts = 1 if is_infratentorial else 0
    age_pts = 1 if age >= 80 else 0

    total = gcs_pts + vol_pts + ivh_pts + infra_pts + age_pts
    mortality = MORTALITY_30D_BY_SCORE[total]

    return IchScoreResult(
        total_score=total,
        gcs=gcs,
        age=age,
        volume_ml=round(volume_ml, 2),
        has_ivh=has_ivh,
        is_infratentorial=is_infratentorial,
        components=IchScoreComponents(
            gcs_points=gcs_pts,
            volume_points=vol_pts,
            ivh_points=ivh_pts,
            infratentorial_points=infra_pts,
            age_points=age_pts,
        ),
        mortality_30d_pct=mortality,
        mortality_note=(
            f"Estimasi mortalitas 30 hari populasi studi Hemphill: {mortality}% "
            "(bukan penentu penghentian terapi)."
        ),
    )

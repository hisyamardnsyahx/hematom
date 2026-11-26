"""Pengujian Penjaga Pintu (Gatekeeper) CT kepala."""

from __future__ import annotations

from backend.ingestion.gatekeeper import validate_head_ct
from backend.ingestion.models import LoadedVolume
from scripts.generate_demo_fixtures import build_demo_abdomen_volume, build_demo_head_ich_volume


def test_reject_non_ct_modality():
    hu, sp = build_demo_head_ich_volume()
    vol = LoadedVolume(hu_zyx=hu, spacing_zyx=sp, metadata={"Modality": "MR"})
    res = validate_head_ct(vol)
    assert res.accepted is False
    assert res.code == "NOT_CT"
    assert "MR" in res.message


def test_reject_abdomen_by_dicom_tag():
    hu, sp = build_demo_abdomen_volume()
    vol = LoadedVolume(
        hu_zyx=hu,
        spacing_zyx=sp,
        metadata={"Modality": "CT", "BodyPartExamined": "ABDOMEN"},
    )
    res = validate_head_ct(vol)
    assert res.accepted is False
    assert res.code == "NOT_HEAD_CT"
    assert "Bukan CT kepala, ditolak." in res.message


def test_reject_abdomen_without_tags_by_hu_anatomy():
    """Meskipun tag DICOM dihapus/kosong, anatomi perut tetap harus ditolak dari FOV & HU."""
    hu, sp = build_demo_abdomen_volume()
    vol = LoadedVolume(hu_zyx=hu, spacing_zyx=sp, metadata={"Modality": "CT"})
    res = validate_head_ct(vol)
    assert res.accepted is False
    assert res.code == "NOT_HEAD_CT"
    assert "Bukan CT kepala, ditolak." in res.message


def test_reject_thick_slices():
    hu, (_, sy, sx) = build_demo_head_ich_volume()
    vol = LoadedVolume(
        hu_zyx=hu,
        spacing_zyx=(10.0, sy, sx),
        metadata={"Modality": "CT", "BodyPartExamined": "HEAD", "SliceThickness": 10.0},
    )
    res = validate_head_ct(vol)
    assert res.accepted is False
    assert res.code == "SLICE_TOO_THICK"


def test_reject_too_few_slices():
    hu, sp = build_demo_head_ich_volume()
    vol = LoadedVolume(
        hu_zyx=hu[:5],
        spacing_zyx=sp,
        metadata={"Modality": "CT", "BodyPartExamined": "HEAD"},
    )
    res = validate_head_ct(vol)
    assert res.accepted is False
    assert res.code == "TOO_FEW_SLICES"


def test_accept_valid_head_ct():
    hu, sp = build_demo_head_ich_volume()
    vol = LoadedVolume(
        hu_zyx=hu,
        spacing_zyx=sp,
        metadata={"Modality": "CT", "BodyPartExamined": "HEAD", "SliceThickness": sp[0]},
    )
    res = validate_head_ct(vol)
    assert res.accepted is True
    assert res.code == "OK"

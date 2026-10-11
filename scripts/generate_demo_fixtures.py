"""Generator fixture DICOM demo lokal: (1) CT Kepala ICH ~38 mL + IVH, (2) CT Perut (uji tolak)."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

from backend.config import DATA_DIR


def _write_ct_dicom_series(
    out_dir: Path,
    hu_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    *,
    patient_id: str,
    patient_name: str,
    body_part: str,
    study_desc: str,
    series_desc: str,
    modality: str = "CT",
) -> Path:
    """Simpan array HU 3D (Z, Y, X) sebagai kumpulan berkas DICOM standar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.dcm"):
        old.unlink()

    sz, sy, sx = spacing_zyx
    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()
    now = datetime.datetime.now()

    intercept = -1024.0
    slope = 1.0

    for z_idx in range(hu_zyx.shape[0]):
        slice_hu = hu_zyx[z_idx]
        stored = np.clip(np.rint((slice_hu - intercept) / slope), 0, 4095).astype(np.uint16)

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_dir / f"slice_{z_idx:03d}.dcm"), {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid

        ds.PatientID = patient_id
        ds.PatientName = patient_name
        ds.Modality = modality
        ds.BodyPartExamined = body_part
        ds.StudyDescription = study_desc
        ds.SeriesDescription = series_desc
        ds.ProtocolName = series_desc
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.StudyTime = now.strftime("%H%M%S")

        ds.InstanceNumber = z_idx + 1
        ds.ImagePositionPatient = [0.0, 0.0, round(z_idx * sz, 3)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.SliceLocation = round(z_idx * sz, 3)
        ds.SliceThickness = round(sz, 3)
        ds.SpacingBetweenSlices = round(sz, 3)
        ds.PixelSpacing = [round(sy, 4), round(sx, 4)]

        ds.Rows, ds.Columns = stored.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelRepresentation = 0
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.RescaleIntercept = intercept
        ds.RescaleSlope = slope
        ds.RescaleType = "HU"
        ds.WindowCenter = 40
        ds.WindowWidth = 80
        ds.PixelData = stored.tobytes()

        ds.save_as(str(out_dir / f"slice_{z_idx:03d}.dcm"), enforce_file_format=True)

    return out_dir


def build_demo_head_ich_volume() -> tuple[np.ndarray, tuple[float, float, float]]:
    """Bangun CT kepala non-kontras sintetis realistis (~38 mL IPH+IVH, midline shift, halo ragu)."""
    nz, ny, nx = 36, 128, 128
    sz, sy, sx = 3.5, 1.6, 1.6  # FOV 204.8 x 204.8 x 126 mm
    rng = np.random.default_rng(42)

    hu = np.full((nz, ny, nx), -1000.0, dtype=np.float32)

    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    # Koordinat fisik dalam mm relatif pusat kepala
    cx_mm = (nx / 2.0) * sx
    cy_mm = (ny / 2.0) * sy
    cz_mm = (nz / 2.0) * sz

    x_mm = xx * sx - cx_mm
    y_mm = yy * sy - cy_mm
    z_mm = zz * sz - cz_mm

    # Kubah tengkorak 3D (elipsoid kranium)
    rx, ry, rz = 72.0, 88.0, 58.0
    ell_outer = (x_mm / rx) ** 2 + (y_mm / ry) ** 2 + (z_mm / rz) ** 2
    ell_inner = (x_mm / (rx - 7.5)) ** 2 + (y_mm / (ry - 7.5)) ** 2 + (z_mm / (rz - 6.5)) ** 2

    scalp = (ell_outer <= 1.07) & (ell_outer > 1.0)
    skull = (ell_outer <= 1.0) & (ell_inner > 1.0)
    brain = ell_inner <= 1.0

    hu[scalp] = 42.0
    hu[skull] = 920.0
    hu[brain] = 35.0 + rng.normal(0.0, 1.4, size=hu.shape)[brain]

    # Ventrikel lateral (CSF ~ 8 HU), ventrikel kanan pasien (x_mm < 0) tertekan & tergeser ke kiri
    shift_px_mm = 7.0
    vent_left_patient = (
        ((x_mm - (11.5 + shift_px_mm * 0.75)) / 9.5) ** 2
        + ((y_mm + 2.0) / 22.0) ** 2
        + ((z_mm - 2.0) / 14.0) ** 2
    ) <= 1.0
    vent_right_compressed = (
        ((x_mm + 3.0 - shift_px_mm) / 4.2) ** 2
        + ((y_mm + 3.0) / 16.0) ** 2
        + ((z_mm - 2.0) / 11.0) ** 2
    ) <= 1.0

    ventricles = (vent_left_patient | vent_right_compressed) & brain
    hu[ventricles] = 8.0 + rng.normal(0.0, 1.0, size=hu.shape)[ventricles]

    # Gumpalan perdarahan berbentuk bulan sabit/koma (~38 mL voxel, ~44 mL ABC/2 -> selisih ~14%)
    lobe1 = (
        ((x_mm + 26.0) / 14.5) ** 2
        + ((y_mm - 2.0) / 28.0) ** 2
        + ((z_mm - 4.0) / 17.5) ** 2
    ) <= 1.0
    # Lobus sayap membentuk cekungan sehingga elips pembungkus ABC/2 lebih besar ~14%
    lobe2 = (
        ((x_mm + 8.0) / 10.5) ** 2
        + ((y_mm + 24.0) / 11.5) ** 2
        + ((z_mm - 5.0) / 14.0) ** 2
    ) <= 1.0
    # Ekstensi masuk ke dalam kavitas ventrikel -> terdeteksi IVH (+1 poin ICH score)
    ivh_ext = (
        ((x_mm - 11.0) / 6.0) ** 2
        + ((y_mm - 1.0) / 10.5) ** 2
        + ((z_mm - 2.0) / 8.0) ** 2
    ) <= 1.0

    clot = (lobe1 | lobe2 | ivh_ext) & brain
    # Tepi ragu (transisi ~46 HU di selubung luar gumpalan)
    halo_outer = (
        ((x_mm + 24.5) / 19.0) ** 2
        + ((y_mm - 1.0) / 28.5) ** 2
        + ((z_mm - 4.0) / 20.5) ** 2
    ) <= 1.0
    uncertain_rim = halo_outer & brain & (~clot) & (~ventricles)

    hu[uncertain_rim] = 46.5 + rng.normal(0.0, 1.2, size=hu.shape)[uncertain_rim]
    hu[clot] = 69.0 + rng.normal(0.0, 2.2, size=hu.shape)[clot]

    return hu, (sz, sy, sx)


def build_demo_abdomen_volume() -> tuple[np.ndarray, tuple[float, float, float]]:
    """Bangun CT abdomen sintetis lebar dengan gas usus dan vertebra untuk menguji gatekeeper."""
    nz, ny, nx = 24, 128, 128
    sz, sy, sx = 5.0, 2.6, 2.6  # FOV 332.8 mm, torso ~295 mm
    rng = np.random.default_rng(7)

    hu = np.full((nz, ny, nx), -1000.0, dtype=np.float32)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    x_mm = np.broadcast_to((xx - nx / 2.0) * sx, hu.shape)
    y_mm = np.broadcast_to((yy - ny / 2.0) * sy, hu.shape)
    _ = zz

    torso = (x_mm / 146.0) ** 2 + (y_mm / 108.0) ** 2 <= 1.0
    fat = torso & (((x_mm / 130.0) ** 2 + (y_mm / 92.0) ** 2) > 1.0)
    organs = torso & (~fat)

    hu[fat] = -85.0
    hu[organs] = 45.0 + rng.normal(0.0, 3.0, size=hu.shape)[organs]

    # Vertebra lumbal tunggal di posterior
    spine = ((x_mm) / 18.0) ** 2 + ((y_mm - 56.0) / 16.0) ** 2 <= 1.0
    hu[spine] = 760.0

    # Kantong gas usus besar
    gas1 = ((x_mm + 45.0) / 24.0) ** 2 + ((y_mm + 18.0) / 20.0) ** 2 <= 1.0
    gas2 = ((x_mm - 48.0) / 22.0) ** 2 + ((y_mm - 5.0) / 24.0) ** 2 <= 1.0
    hu[(gas1 | gas2) & torso] = -780.0

    return hu, (sz, sy, sx)


def generate_all_demo_fixtures() -> tuple[Path, Path]:
    """Hasilkan fixture DICOM demo lokal (pakai CT manusia nyata BHSD bila ada) + CT Perut."""
    demo_root = DATA_DIR / "demo"
    head_dir = demo_root / "demo_ich_head_ct"
    abd_dir = demo_root / "demo_abdomen_ct"

    real_bhsd_ct = DATA_DIR / "bhsd_sample" / "ID_02f779fb_ID_c4d7f33559" / "image.nii.gz"
    if real_bhsd_ct.exists():
        from backend.ingestion.nifti_loader import load_nifti_volume

        real_vol = load_nifti_volume(real_bhsd_ct)
        _write_ct_dicom_series(
            head_dir,
            real_vol.hu_zyx,
            real_vol.spacing_zyx,
            patient_id="BHSD-ID02F779FB",
            patient_name="DEMO^CT_KEPALA_NYATA",
            body_part="HEAD",
            study_desc="CT KEPALA NON KONTRAS",
            series_desc="BRAIN 5MM AXIAL",
        )
    else:
        head_hu, head_sp = build_demo_head_ich_volume()
        _write_ct_dicom_series(
            head_dir,
            head_hu,
            head_sp,
            patient_id="DEMO-ICH-001",
            patient_name="DEMO^STROKE_ICH",
            body_part="HEAD",
            study_desc="CT KEPALA NON KONTRAS",
            series_desc="BRAIN 3.5MM AXIAL",
        )

    abd_hu, abd_sp = build_demo_abdomen_volume()
    _write_ct_dicom_series(
        abd_dir,
        abd_hu,
        abd_sp,
        patient_id="DEMO-ABD-999",
        patient_name="DEMO^CT_ABDOMEN",
        body_part="ABDOMEN",
        study_desc="CT ABDOMEN KONTRAS",
        series_desc="ABDOMEN 5MM AXIAL",
    )

    print(f"Fixture CT Kepala ICH dibuat: {head_dir}")
    print(f"Fixture CT Perut (uji tolak) dibuat: {abd_dir}")
    return head_dir, abd_dir


if __name__ == "__main__":
    generate_all_demo_fixtures()

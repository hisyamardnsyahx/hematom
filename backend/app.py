"""Server FastAPI utama untuk aplikasi web Hematom."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.clinical.guidelines import evaluate_guidelines
from backend.clinical.ich_score import calculate_ich_score
from backend.clinical.measurements import ClinicalMeasurements, compute_measurements
from backend.clinical.narrative import generate_verified_narrative
from backend.config import (
    CLINICAL_DISCLAIMER,
    CORS_ORIGINS,
    DATA_DIR,
    FRONTEND_DIST_DIR,
    LABEL_COLORS_HEX,
    LABEL_NAMES,
    LLM_API_KEY,
    LLM_API_URL,
    OLLAMA_URL,
    ONNX_MODEL_PATH,
)
from backend.export.pdf_report import generate_referral_pdf
from backend.export.video_fallback import render_turntable_mp4
from backend.ingestion.dicom_loader import load_dicom_directory, load_dicom_zip_bytes
from backend.ingestion.gatekeeper import validate_head_ct
from backend.ingestion.models import GatekeeperResult, LoadedVolume
from backend.ingestion.nifti_loader import load_nifti_volume
from backend.reconstruction.anatomy import extract_brain_mask, extract_skull_mask, extract_ventricle_mask
from backend.reconstruction.mesh_generator import build_scan_meshes, save_volume_pack
from backend.segmentation.predict import run_segmentation
from backend.utils.storage import generate_scan_id, get_scan_paths, list_scans, load_analysis, save_analysis


class ClinicalUpdateRequest(BaseModel):
    gcs: int = Field(default=10, ge=3, le=15)
    age: int = Field(default=64, ge=0, le=120)
    patient_ref: str = Field(default="Pasien IGD", max_length=120)
    decision: str = Field(default="Rujuk ke Bedah Saraf RS Pengampu", max_length=160)
    location_override: Literal["auto", "supratentorial", "infratentorial"] = "auto"
    simulate_hallucination: bool = False


class PdfExportRequest(BaseModel):
    snapshot_3d_base64: str | None = None


def _check_ollama_ready() -> bool:
    try:
        with httpx.Client(timeout=0.25) as client:
            resp = client.get(f"{OLLAMA_URL}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


def _build_clinical_bundle(
    measurements: ClinicalMeasurements,
    req: ClinicalUpdateRequest,
) -> dict[str, Any]:
    is_infra = (
        measurements.location_compartment == "infratentorial"
        if req.location_override == "auto"
        else req.location_override == "infratentorial"
    )
    ich_score = calculate_ich_score(
        gcs=req.gcs,
        age=req.age,
        volume_ml=measurements.volume_voxel_ml,
        has_ivh=measurements.has_ivh,
        is_infratentorial=is_infra,
    )
    guidelines = evaluate_guidelines(measurements, ich_score, is_infratentorial=is_infra)
    narrative = generate_verified_narrative(
        measurements,
        ich_score,
        guidelines,
        patient_ref=req.patient_ref,
        decision=req.decision,
        simulate_hallucination=req.simulate_hallucination,
        allow_ollama=not req.simulate_hallucination,
    )
    return {
        "patient_ref": req.patient_ref,
        "decision": req.decision,
        "location_override": req.location_override,
        "ich_score": ich_score.model_dump(),
        "guidelines": [g.model_dump() for g in guidelines],
        "narrative": narrative.model_dump(),
    }


def _process_loaded_volume(
    scan_id: str,
    vol: LoadedVolume,
    gk: GatekeeperResult,
    *,
    default_req: ClinicalUpdateRequest | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = get_scan_paths(scan_id)

    skull_zyx = extract_skull_mask(vol.hu_zyx, vol.spacing_zyx)
    brain_zyx = extract_brain_mask(vol.hu_zyx, skull_zyx, vol.spacing_zyx)
    ventricle_zyx = extract_ventricle_mask(vol.hu_zyx, skull_zyx, vol.spacing_zyx)
    seg = run_segmentation(vol, skull_zyx=skull_zyx, ventricle_zyx=ventricle_zyx)

    measurements = compute_measurements(
        hu_zyx=vol.hu_zyx,
        mask_zyx=seg.mask_zyx,
        skull_zyx=skull_zyx,
        ventricle_zyx=ventricle_zyx,
        spacing_zyx=vol.spacing_zyx,
    )

    mesh_manifest = build_scan_meshes(
        skull_zyx=skull_zyx,
        ventricle_zyx=ventricle_zyx,
        mask_zyx=seg.mask_zyx,
        uncertainty_zyx=seg.uncertainty_zyx,
        spacing_zyx=vol.spacing_zyx,
        out_dir=paths["mesh_dir"],
        brain_zyx=brain_zyx,
    )
    save_volume_pack(
        hu_zyx=vol.hu_zyx,
        mask_zyx=seg.mask_zyx,
        uncertainty_zyx=seg.uncertainty_zyx,
        spacing_zyx=vol.spacing_zyx,
        out_path=paths["volume_path"],
    )

    req = default_req or ClinicalUpdateRequest(
        patient_ref=str(vol.metadata.get("PatientID") or "Pasien IGD"),
    )
    clinical_bundle = _build_clinical_bundle(measurements, req)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    analysis = {
        "scan_id": scan_id,
        "filename": vol.filename,
        "source_format": vol.source_format,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "processing_ms": elapsed_ms,
        "disclaimer": CLINICAL_DISCLAIMER,
        "gatekeeper": gk.model_dump(),
        "segmentation_mode": seg.mode,
        "uncertainty_voxels": int((seg.uncertainty_zyx > 0).sum()),
        "volume_shape_zyx": [int(v) for v in vol.hu_zyx.shape],
        "spacing_zyx_mm": [round(float(v), 4) for v in vol.spacing_zyx],
        "labels": {
            str(k): {"name": v, "color": LABEL_COLORS_HEX.get(k, "#94a3b8")}
            for k, v in LABEL_NAMES.items()
            if k != 0
        },
        "mesh_manifest": mesh_manifest,
        "measurements": measurements.model_dump(),
        "clinical": clinical_bundle,
    }
    save_analysis(scan_id, analysis)
    return analysis


def create_app() -> FastAPI:
    app = FastAPI(
        title="Hematom API",
        description="Analisis Perdarahan Otak 3D untuk RSUD Kabupaten (Online & Lokal)",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "segmentation_engine": "onnx" if ONNX_MODEL_PATH.exists() else "hu_baseline",
            "online_llm_configured": bool(LLM_API_URL and LLM_API_KEY),
            "ollama_available": _check_ollama_ready(),
            "disclaimer": CLINICAL_DISCLAIMER,
        }

    @app.get("/api/scans")
    def get_scans() -> dict[str, Any]:
        return {"scans": list_scans()}

    @app.post("/api/upload")
    async def upload_scan(
        files: list[UploadFile] = File(...),
        mask_file: UploadFile | None = File(default=None),
        gcs: int = Form(default=10),
        age: int = Form(default=64),
    ):
        if not files:
            raise HTTPException(status_code=400, detail="Tidak ada berkas yang diunggah.")

        scan_id = generate_scan_id()
        paths = get_scan_paths(scan_id)
        upload_dir = paths["upload_dir"]
        upload_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for uf in files:
            rel_name = Path(uf.filename or "scan.dcm").name
            dest = upload_dir / rel_name
            content = await uf.read()
            dest.write_bytes(content)
            saved_paths.append(dest)

        saved_mask_path: Path | None = None
        if mask_file is not None and mask_file.filename:
            m_dest = upload_dir / f"mask_{Path(mask_file.filename).name}"
            m_dest.write_bytes(await mask_file.read())
            saved_mask_path = m_dest

        # Deteksi tipe unggahan: ZIP DICOM, NIfTI, atau kumpulan DICOM
        try:
            nifti_files = [p for p in saved_paths if p.name.lower().endswith((".nii", ".nii.gz"))]
            zip_files = [p for p in saved_paths if p.name.lower().endswith(".zip")]

            if nifti_files:
                main_ct = next(
                    (p for p in nifti_files if "_seg" not in p.name.lower() and "_mask" not in p.name.lower()),
                    nifti_files[0],
                )
                if saved_mask_path is None:
                    saved_mask_path = next(
                        (p for p in nifti_files if p != main_ct and ("_seg" in p.name.lower() or "_mask" in p.name.lower())),
                        None,
                    )
                vol = load_nifti_volume(main_ct, saved_mask_path)
            elif zip_files:
                vol = load_dicom_zip_bytes(
                    zip_files[0].read_bytes(),
                    upload_dir / "extracted",
                    filename=zip_files[0].name,
                )
            else:
                vol = load_dicom_directory(upload_dir)
                if len(saved_paths) > 1:
                    vol.filename = f"Folder DICOM ({len(saved_paths)} berkas)"
                else:
                    vol.filename = saved_paths[0].name
        except Exception as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "accepted": False,
                    "code": "INVALID_FORMAT",
                    "message": f"Berkas tidak dapat dibaca sebagai CT DICOM/NIfTI: {exc}",
                    "details": {},
                },
            )

        gk = validate_head_ct(vol)
        if not gk.accepted:
            return JSONResponse(status_code=422, content=gk.model_dump())

        req = ClinicalUpdateRequest(
            gcs=gcs,
            age=age,
            patient_ref=str(vol.metadata.get("PatientID") or "Pasien IGD"),
        )
        analysis = _process_loaded_volume(scan_id, vol, gk, default_req=req)
        return analysis

    _BHSD_CLINICAL_META: dict[str, tuple[str, str, int]] = {
        "ID_02f779fb_ID_c4d7f33559": (
            "Kasus 1 · Perdarahan Intraparenkim + IVH (37,9 mL)",
            "CT Kepala RS · Efek massa & midline shift 10,9 mm",
            0,
        ),
        "ID_029ebbea_ID_563afa0901": (
            "Kasus 2 · Perdarahan Ekstra-Aksial + IPH (28,5 mL)",
            "CT Kepala RS · Perbandingan Voxel vs ABC/2 (137%)",
            1,
        ),
        "ID_041e6601_ID_1fa1d20bba": (
            "Kasus 3 · Perdarahan Multikompartemen (29,0 mL)",
            "CT Kepala RS · SDH/SAH luas dengan defek kranium",
            2,
        ),
        "ID_0492041f_ID_b4fcf2f799": (
            "Kasus 4 · Perdarahan Fokal + IVH (12,3 mL)",
            "CT Kepala RS · Lesi sedang dengan keterlibatan ventrikel",
            3,
        ),
        "ID_0b10cbee_ID_f91d6a7cd2": (
            "Kasus 5 · Hematoma Epidural Fokal (2,2 mL)",
            "CT Kepala RS · Lesi awal volume kecil",
            4,
        ),
    }

    @app.get("/api/demo/bhsd-cases")
    def list_bhsd_cases():
        bhsd_root = DATA_DIR / "bhsd_sample"
        if not bhsd_root.exists():
            return {"cases": []}
        cases = []
        for d in sorted(bhsd_root.iterdir()):
            if not (d.is_dir() and (d / "image.nii.gz").exists() and (d / "label_annot_1.nii.gz").exists()):
                continue
            title, subtitle, order = _BHSD_CLINICAL_META.get(
                d.name,
                (f"Kasus CT Kepala ({d.name[:11]})", "CT Kepala Non-Kontras · Dataset BHSD", 99),
            )
            cases.append({
                "patient_id": d.name,
                "label": title,
                "subtitle": subtitle,
                "_order": order,
            })
        cases.sort(key=lambda c: (c["_order"], c["patient_id"]))
        for c in cases:
            c.pop("_order", None)
        return {"cases": cases}

    @app.post("/api/demo/load/bhsd/{patient_id}")
    def load_bhsd_case(patient_id: str):
        clean_id = Path(patient_id).name
        target = DATA_DIR / "bhsd_sample" / clean_id
        if not (target / "image.nii.gz").exists():
            raise HTTPException(status_code=404, detail=f"Kasus BHSD '{clean_id}' tidak ditemukan.")
        vol = load_nifti_volume(
            target / "image.nii.gz",
            target / "label_annot_1.nii.gz",
            is_bhsd=True,
        )
        title = _BHSD_CLINICAL_META.get(clean_id, (clean_id, "", 99))[0]
        vol.filename = title
        gk = validate_head_ct(vol)
        if not gk.accepted:
            return JSONResponse(status_code=422, content=gk.model_dump())
        scan_id = f"bhsd_{clean_id[:8].lower()}"
        return _process_loaded_volume(
            scan_id,
            vol,
            gk,
            default_req=ClinicalUpdateRequest(gcs=10, age=64, patient_ref=f"RS-{clean_id[3:9].upper()}"),
        )

    @app.post("/api/demo/load/{preset}")
    def load_demo(preset: Literal["ich_head", "abdomen_reject", "bhsd_real"]):
        demo_root = DATA_DIR / "demo"
        head_dir = demo_root / "demo_ich_head_ct"
        abd_dir = demo_root / "demo_abdomen_ct"

        if preset == "abdomen_reject":
            if not any(abd_dir.glob("*.dcm")):
                from scripts.generate_demo_fixtures import generate_all_demo_fixtures

                head_dir, abd_dir = generate_all_demo_fixtures()
            vol = load_dicom_directory(abd_dir)
            vol.filename = "CT_Abdomen_Uji_Protokol.dcm"
            gk = validate_head_ct(vol)
            if not gk.accepted:
                return JSONResponse(status_code=422, content=gk.model_dump())
            raise HTTPException(status_code=500, detail="Fixture CT perut seharusnya ditolak gatekeeper.")

        # Prioritaskan CT manusia nyata BHSD (ID_02f779fb: IPH 35.2 mL + IVH 2.7 mL = 37.9 mL, ICH Score 3)
        bhsd_root = DATA_DIR / "bhsd_sample"
        preferred_dir = bhsd_root / "ID_02f779fb_ID_c4d7f33559"
        if not (preferred_dir / "image.nii.gz").exists() and bhsd_root.exists():
            sample_dirs = sorted([d for d in bhsd_root.iterdir() if d.is_dir() and (d / "image.nii.gz").exists()])
            if sample_dirs:
                preferred_dir = sample_dirs[0]

        if (preferred_dir / "image.nii.gz").exists() and (preferred_dir / "label_annot_1.nii.gz").exists():
            vol = load_nifti_volume(
                preferred_dir / "image.nii.gz",
                preferred_dir / "label_annot_1.nii.gz",
                is_bhsd=True,
            )
            vol.filename = _BHSD_CLINICAL_META.get(preferred_dir.name, (f"CT Kepala ({preferred_dir.name[:11]})", "", 99))[0]
            gk = validate_head_ct(vol)
            if not gk.accepted:
                return JSONResponse(status_code=422, content=gk.model_dump())
            scan_id = "demo_ich" if preset == "ich_head" else f"bhsd_{preferred_dir.name[:8].lower()}"
            return _process_loaded_volume(
                scan_id,
                vol,
                gk,
                default_req=ClinicalUpdateRequest(
                    gcs=10,
                    age=64,
                    patient_ref=f"RS-{preferred_dir.name[3:9].upper()}",
                    decision="Rujuk ke Bedah Saraf (RS Pengampu)",
                ),
            )

        # Fallback DICOM bila bhsd_sample belum tersedia
        if not any(head_dir.glob("*.dcm")):
            from scripts.generate_demo_fixtures import generate_all_demo_fixtures

            head_dir, abd_dir = generate_all_demo_fixtures()
        vol = load_dicom_directory(head_dir)
        vol.filename = "CT_Kepala_ICH_Evaluasi.dcm"
        gk = validate_head_ct(vol)
        if not gk.accepted:
            return JSONResponse(status_code=422, content=gk.model_dump())

        return _process_loaded_volume(
            "demo_ich",
            vol,
            gk,
            default_req=ClinicalUpdateRequest(
                gcs=10,
                age=64,
                patient_ref="DEMO-RSUD-01",
                decision="Rujuk ke Bedah Saraf RS Pengampu",
            ),
        )

    @app.get("/api/scans/{scan_id}")
    def get_scan(scan_id: str):
        data = load_analysis(scan_id)
        if not data:
            raise HTTPException(status_code=404, detail="Scan tidak ditemukan.")
        return data

    @app.get("/api/scans/{scan_id}/volume")
    def get_scan_volume(scan_id: str):
        paths = get_scan_paths(scan_id)
        if not paths["volume_path"].exists():
            raise HTTPException(status_code=404, detail="Paket volume scan tidak ditemukan.")
        return FileResponse(
            path=paths["volume_path"],
            media_type="application/octet-stream",
            filename=f"{scan_id}.bin.gz",
        )

    @app.get("/api/scans/{scan_id}/mesh/{name}")
    def get_scan_mesh(scan_id: str, name: str):
        clean = Path(name).stem
        mesh_path = get_scan_paths(scan_id)["mesh_dir"] / f"{clean}.glb"
        if not mesh_path.exists():
            raise HTTPException(status_code=404, detail=f"Mesh '{clean}' tidak tersedia.")
        return FileResponse(path=mesh_path, media_type="model/gltf-binary", filename=f"{clean}.glb")

    @app.post("/api/scans/{scan_id}/clinical")
    def update_clinical(scan_id: str, req: ClinicalUpdateRequest):
        data = load_analysis(scan_id)
        if not data:
            raise HTTPException(status_code=404, detail="Scan tidak ditemukan.")
        measurements = ClinicalMeasurements(**data["measurements"])
        clinical_bundle = _build_clinical_bundle(measurements, req)
        data["clinical"] = clinical_bundle
        save_analysis(scan_id, data)
        return clinical_bundle

    @app.post("/api/scans/{scan_id}/export/pdf")
    def export_pdf(scan_id: str, body: PdfExportRequest | None = None):
        data = load_analysis(scan_id)
        if not data:
            raise HTTPException(status_code=404, detail="Scan tidak ditemukan.")
        paths = get_scan_paths(scan_id)
        out_pdf = paths["report_dir"] / f"rujukan_{scan_id}.pdf"
        t0 = time.perf_counter()
        generate_referral_pdf(
            analysis=data,
            volume_pack_path=paths["volume_path"],
            out_pdf_path=out_pdf,
            snapshot_3d_base64=body.snapshot_3d_base64 if body else None,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        pdf_bytes = out_pdf.read_bytes()
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="hematom_rujukan_{scan_id}.pdf"',
                "X-Generation-Ms": str(elapsed_ms),
            },
        )

    @app.post("/api/scans/{scan_id}/export/video")
    def export_video(scan_id: str):
        data = load_analysis(scan_id)
        if not data:
            raise HTTPException(status_code=404, detail="Scan tidak ditemukan.")
        paths = get_scan_paths(scan_id)
        if not paths["volume_path"].exists():
            raise HTTPException(status_code=404, detail="Volume tidak ditemukan.")
        out_mp4 = paths["report_dir"] / f"rotasi_3d_{scan_id}.mp4"
        t0 = time.perf_counter()
        render_turntable_mp4(paths["volume_path"], out_mp4)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return Response(
            content=out_mp4.read_bytes(),
            media_type="video/mp4",
            headers={
                "Content-Disposition": f'attachment; filename="hematom_3d_{scan_id}.mp4"',
                "X-Generation-Ms": str(elapsed_ms),
            },
        )

    # Sajikan frontend static SPA dari frontend/dist
    if FRONTEND_DIST_DIR.exists():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint tidak ditemukan.")
            candidate = FRONTEND_DIST_DIR / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app()

"""CLI entrypoint for Hematom — 3D brain hemorrhage analysis."""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="hematom",
        description="Hematom — Aplikasi Analisis Perdarahan Otak 3D untuk RSUD Kabupaten",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Jalankan server web Hematom (online & lokal)")
    serve_p.add_argument("--host", default=os.environ.get("HEMATOM_HOST", "0.0.0.0"))
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    serve_p.add_argument("--reload", action="store_true")

    bench_p = sub.add_parser("benchmark", help="Jalankan Uji Malam Ini (5 pasien + wireframe 3D)")
    bench_p.add_argument("--data-dir", default=None, help="Path folder PhysioNet CT-ICH lokal")
    bench_p.add_argument("--count", type=int, default=5, help="Jumlah pasien uji")
    bench_p.add_argument("--synthetic", action="store_true", help="Gunakan data sintetis terkalibrasi tanpa unduh")

    sub.add_parser("generate-demo", help="Buat fixture DICOM demo (CT kepala ICH + CT perut)")

    train_p = sub.add_parser("train", help="Latih model 2.5D U-Net pada dataset CT-ICH / BHSD")
    train_p.add_argument("--data-dir", required=True, help="Folder berisi ct_scans/ dan masks/")
    train_p.add_argument("--epochs", type=int, default=20)
    train_p.add_argument("--batch-size", type=int, default=8)
    train_p.add_argument("--lr", type=float, default=3e-4)

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "backend.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "benchmark":
        from scripts.benchmark_ct_ich import run_benchmark

        run_benchmark(
            data_dir=args.data_dir,
            count=args.count,
            force_synthetic=args.synthetic,
        )
        return 0

    if args.command == "generate-demo":
        from scripts.generate_demo_fixtures import generate_all_demo_fixtures

        generate_all_demo_fixtures()
        return 0

    if args.command == "train":
        from backend.segmentation.train import run_training

        run_training(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

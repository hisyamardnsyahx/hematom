import { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  FileCheck2,
  FolderUp,
  Moon,
  ShieldAlert,
  Sun,
  Upload,
} from "lucide-react";
import { ClinicalPanel } from "./components/ClinicalPanel";
import { GatekeeperModal } from "./components/GatekeeperModal";
import { MprViewer } from "./components/MprViewer";
import { Viewer3D, type Viewer3DHandle } from "./components/Viewer3D";
import {
  fmtId,
  type BhsdCaseItem,
  type ClipAxis,
  type ClinicalBundle,
  type GatekeeperRejection,
  type ScanAnalysis,
  type VolumePack,
} from "./types/hematom";
import { fetchAndDecodeVolumePack } from "./utils/volumePack";

export type ThemeMode = "dark" | "light";

const SEG_MODE_LABEL: Record<string, string> = {
  ground_truth: "Anotasi Referensi",
  onnx: "Model Segmentasi ONNX",
  hu_baseline: "Analisis HU CT",
};

function getInitialTheme(): ThemeMode {
  try {
    return localStorage.getItem("hematom_theme") === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

export function App() {
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const viewer3dRef = useRef<Viewer3DHandle | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [analysis, setAnalysis] = useState<ScanAnalysis | null>(null);
  const [volume, setVolume] = useState<VolumePack | null>(null);
  const [loadingLabel, setLoadingLabel] = useState<string | null>(null);
  const [rejection, setRejection] = useState<GatekeeperRejection | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  const [sliceIndices, setSliceIndices] = useState({ z: 0, y: 0, x: 0 });
  const [sync2D, setSync2D] = useState(false);
  const [bhsdCases, setBhsdCases] = useState<BhsdCaseItem[]>([]);

  useEffect(() => {
    const isDark = theme === "dark";
    document.documentElement.classList.toggle("dark", isDark);
    document.documentElement.dataset.theme = theme;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", isDark ? "#0b0d10" : "#f1f5f9");
    }
    try {
      localStorage.setItem("hematom_theme", theme);
    } catch {
      // Abaikan jika penyimpanan lokal dibatasi
    }
  }, [theme]);

  useEffect(() => {
    if (folderInputRef.current) {
      folderInputRef.current.setAttribute("webkitdirectory", "");
      folderInputRef.current.setAttribute("directory", "");
    }
    fetch("/api/demo/bhsd-cases")
      .then((r) => (r.ok ? r.json() : { cases: [] }))
      .then((d) => setBhsdCases(d.cases || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onOutside);
    window.addEventListener("keydown", onEsc);
    return () => {
      window.removeEventListener("mousedown", onOutside);
      window.removeEventListener("keydown", onEsc);
    };
  }, [menuOpen]);

  const hydrateScan = async (data: ScanAnalysis) => {
    setAnalysis(data);
    const [nz, ny, nx] = data.volume_shape_zyx;
    setSliceIndices({
      z: Math.max(0, Math.min(nz - 1, data.measurements.abc2.z_max_index)),
      y: Math.floor(ny / 2),
      x: Math.floor(nx / 2),
    });
    const volPack = await fetchAndDecodeVolumePack(data.scan_id);
    setVolume(volPack);
  };

  const handleUploadFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setLoadingLabel(`Memproses ${fileList.length} berkas CT…`);
    setRejection(null);
    try {
      const form = new FormData();
      Array.from(fileList).forEach((f) => form.append("files", f));
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const payload = await resp.json();
      if (!resp.ok) {
        setRejection({
          accepted: false,
          code: payload.code || "REJECTED",
          message: payload.message || payload.detail || "Pemeriksaan ditolak oleh validasi protokol.",
          details: payload.details || {},
        });
        return;
      }
      await hydrateScan(payload as ScanAnalysis);
    } catch (err) {
      setRejection({
        accepted: false,
        code: "UPLOAD_ERROR",
        message: err instanceof Error ? err.message : "Gagal membaca berkas unggahan.",
        details: {},
      });
    } finally {
      setLoadingLabel(null);
    }
  };

  const handleDemoPreset = async (preset: "ich_head" | "abdomen_reject") => {
    setMenuOpen(false);
    setLoadingLabel(
      preset === "ich_head"
        ? "Memuat kasus evaluasi CT kepala…"
        : "Memeriksa validasi protokol pada CT abdomen…"
    );
    setRejection(null);
    try {
      const resp = await fetch(`/api/demo/load/${preset}`, { method: "POST" });
      const payload = await resp.json();
      if (!resp.ok) {
        setRejection({
          accepted: false,
          code: payload.code || "REJECTED",
          message: payload.message || payload.detail || "Pemeriksaan ditolak.",
          details: payload.details || {},
        });
        return;
      }
      await hydrateScan(payload as ScanAnalysis);
    } finally {
      setLoadingLabel(null);
    }
  };

  const handleLoadBhsdCase = async (patientId: string) => {
    setMenuOpen(false);
    setLoadingLabel("Menyiapkan rekonstruksi 3D CT kepala…");
    setRejection(null);
    try {
      const resp = await fetch(`/api/demo/load/bhsd/${encodeURIComponent(patientId)}`, {
        method: "POST",
      });
      const payload = await resp.json();
      if (!resp.ok) {
        setRejection({
          accepted: false,
          code: payload.code || "REJECTED",
          message: payload.message || payload.detail || "Pemeriksaan ditolak.",
          details: payload.details || {},
        });
        return;
      }
      await hydrateScan(payload as ScanAnalysis);
    } finally {
      setLoadingLabel(null);
    }
  };

  const handleClipFractionChange = (axis: ClipAxis, fraction: number) => {
    if (!volume) return;
    const [nz, ny, nx] = volume.shape;
    if (axis === "axial") {
      setSliceIndices((prev) => ({ ...prev, z: Math.round(fraction * (nz - 1)) }));
    } else if (axis === "coronal") {
      setSliceIndices((prev) => ({ ...prev, y: Math.round(fraction * (ny - 1)) }));
    } else {
      setSliceIndices((prev) => ({ ...prev, x: Math.round(fraction * (nx - 1)) }));
    }
  };

  const sliceFractions = volume
    ? {
        axial: sliceIndices.z / Math.max(volume.shape[0] - 1, 1),
        coronal: sliceIndices.y / Math.max(volume.shape[1] - 1, 1),
        sagittal: sliceIndices.x / Math.max(volume.shape[2] - 1, 1),
      }
    : { axial: 0.5, coronal: 0.5, sagittal: 0.5 };

  const m = analysis?.measurements;
  const ich = analysis?.clinical.ich_score;

  return (
    <div
      className={`flex min-h-dvh flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)] ${
        analysis ? "lg:h-dvh lg:overflow-hidden" : ""
      }`}
    >
      <a
        href="#main-workstation"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-sky-600 focus:px-3 focus:py-1.5 focus:text-xs focus:text-white"
      >
        Lewati ke area kerja
      </a>

      {/* Top Hospital Utility Header */}
      <header className="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]">
        <div className="flex h-11 items-center justify-between gap-2 px-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--text-primary)]">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 3a8 8 0 0 0-8 8c0 3.2 1.8 5.9 4.4 7.2.4.2.6.6.6 1V21h6v-1.8c0-.4.2-.8.6-1A8 8 0 0 0 20 11a8 8 0 0 0-8-8Z"
                  stroke="currentColor"
                  strokeWidth="1.6"
                />
                <circle cx="14.5" cy="10.5" r="2.2" fill="#ef4444" />
              </svg>
            </div>
            <div className="flex min-w-0 items-center gap-2.5">
              <span translate="no" className="text-sm font-semibold tracking-[-0.015em] text-[var(--text-primary)]">
                Hematom
              </span>
              <span className="hidden h-3.5 w-px bg-[var(--border-hairline)] sm:inline-block" aria-hidden="true" />
              <span className="hidden truncate text-xs text-[var(--text-secondary)] md:inline">
                Evaluasi CT Kepala Non-Kontras
              </span>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 text-xs">
            <input
              ref={folderInputRef}
              type="file"
              multiple
              hidden
              onChange={(e) => {
                handleUploadFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <input
              ref={fileInputRef}
              type="file"
              accept=".nii,.nii.gz,.gz,.zip,.dcm"
              multiple
              hidden
              onChange={(e) => {
                handleUploadFiles(e.target.files);
                e.target.value = "";
              }}
            />

            <button
              type="button"
              onClick={() => folderInputRef.current?.click()}
              className={`btn-press inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                !analysis
                  ? "bg-[#0284c7] text-white hover:bg-[#0369a1]"
                  : "border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <FolderUp className="h-3.5 w-3.5" aria-hidden="true" /> Buka Folder DICOM
            </button>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="btn-press inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              <Upload className="h-3.5 w-3.5 text-[var(--text-secondary)]" aria-hidden="true" /> Impor NIfTI / ZIP
            </button>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              aria-label={theme === "dark" ? "Ubah ke mode terang" : "Ubah ke mode gelap"}
              title={theme === "dark" ? "Mode Terang (Ruang IGD)" : "Mode Gelap (Ruang Baca DICOM)"}
              className="btn-press inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              {theme === "dark" ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                  <span className="hidden sm:inline">Terang</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-sky-600" aria-hidden="true" />
                  <span className="hidden sm:inline">Gelap</span>
                </>
              )}
            </button>

            <div className="relative" ref={menuRef}>
              <button
                type="button"
                aria-expanded={menuOpen}
                aria-haspopup="menu"
                onClick={() => setMenuOpen((o) => !o)}
                className="btn-press inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              >
                <span>Kasus Evaluasi</span>
                <ChevronDown className="h-3.5 w-3.5 text-[var(--text-secondary)]" aria-hidden="true" />
              </button>

              {menuOpen && (
                <div
                  role="menu"
                  className="popover-enter absolute right-0 z-40 mt-1.5 w-80 overflow-hidden rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] py-1 shadow-2xl"
                >
                  <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Kasus CT Kepala Tersedia
                  </div>
                  {bhsdCases.length > 0 ? (
                    bhsdCases.map((c) => (
                      <button
                        key={c.patient_id}
                        role="menuitem"
                        onClick={() => handleLoadBhsdCase(c.patient_id)}
                        className="btn-press flex w-full flex-col px-3 py-2 text-left hover:bg-[var(--bg-elevated)] focus-visible:bg-[var(--bg-elevated)] focus-visible:outline-none"
                      >
                        <span className="text-xs font-medium text-[var(--text-primary)]">{c.label}</span>
                        {c.subtitle && (
                          <span className="text-[11px] text-[var(--text-secondary)]">{c.subtitle}</span>
                        )}
                      </button>
                    ))
                  ) : (
                    <button
                      role="menuitem"
                      onClick={() => handleDemoPreset("ich_head")}
                      className="btn-press flex w-full flex-col px-3 py-2 text-left hover:bg-[var(--bg-elevated)]"
                    >
                      <span className="text-xs font-medium text-[var(--text-primary)]">
                        Kasus Standar Perdarahan Otak
                      </span>
                      <span className="text-[11px] text-[var(--text-secondary)]">
                        CT Kepala Non-Kontras · Rekonstruksi 3D
                      </span>
                    </button>
                  )}

                  <div className="my-1 border-t border-[var(--border-hairline)]" />
                  <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Uji Validasi Protokol
                  </div>
                  <button
                    role="menuitem"
                    onClick={() => handleDemoPreset("abdomen_reject")}
                    className="btn-press flex w-full items-center gap-2 px-3 py-2 text-left text-xs text-red-700 hover:bg-red-50 focus-visible:bg-red-50 focus-visible:outline-none dark:text-red-300 dark:hover:bg-red-950/40 dark:focus-visible:bg-red-950/40"
                  >
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-red-600 dark:text-red-400" aria-hidden="true" />
                    <span>Simulasi Unggah CT Abdomen (Ditolak)</span>
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Pita Keselamatan Klinis */}
        <div className="border-t border-red-200 bg-[var(--bg-safety)] px-3 py-0.5 text-[11px] leading-snug text-red-900 dark:border-red-900/35 dark:text-zinc-300">
          <strong className="font-semibold text-red-700 dark:text-red-300">Perhatian Klinis:</strong> Alat bantu ukur
          dan ringkasan klinis — bukan alat diagnosis. Keputusan tindakan medis sepenuhnya berada
          pada dokter penanggung jawab.
        </div>

        {/* Strip Metrik Kuantitatif PACS (saat studi terbuka) */}
        {analysis && m && ich && (
          <div className="grid grid-cols-2 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] sm:grid-cols-3 lg:grid-cols-6">
            <div className="border-b border-r border-[var(--border-hairline)] px-2.5 py-1.5 lg:border-b-0">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Volume Voxel
              </div>
              <div className="tabular-nums mt-0.5 text-sm font-semibold text-[var(--text-primary)]">
                {fmtId(m.volume_voxel_ml)}&nbsp;mL
              </div>
            </div>

            <div className="border-b border-r border-[var(--border-hairline)] px-2.5 py-1.5 lg:border-b-0">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Estimasi ABC/2
              </div>
              <div className="tabular-nums mt-0.5 flex items-baseline gap-2 text-sm font-semibold text-[var(--text-primary)]">
                <span>{fmtId(m.abc2.volume_abc2_ml)}&nbsp;mL</span>
                <span
                  className={`text-[11px] font-medium ${
                    m.discrepancy_pct > 20
                      ? "text-amber-600 dark:text-amber-400"
                      : "text-[var(--text-secondary)]"
                  }`}
                >
                  Selisih {fmtId(m.discrepancy_pct, 0)}%
                </span>
              </div>
            </div>

            <div className="border-b border-r border-[var(--border-hairline)] px-2.5 py-1.5 lg:border-b-0">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Midline Shift
              </div>
              <div
                className={`tabular-nums mt-0.5 text-sm font-semibold ${
                  m.midline_shift.shift_mm >= 5.0
                    ? "text-red-600 dark:text-red-400"
                    : "text-[var(--text-primary)]"
                }`}
              >
                {fmtId(m.midline_shift.shift_mm)}&nbsp;mm{" "}
                <span className="text-xs font-normal text-[var(--text-secondary)]">
                  ({m.midline_shift.direction})
                </span>
              </div>
            </div>

            <div className="border-b border-r border-[var(--border-hairline)] px-2.5 py-1.5 lg:border-b-0">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Intraventrikel (IVH)
              </div>
              <div
                className={`tabular-nums mt-0.5 text-sm font-semibold ${
                  m.has_ivh
                    ? "text-sky-700 dark:text-sky-300"
                    : "text-[var(--text-secondary)]"
                }`}
              >
                {m.has_ivh ? `Positif · ${fmtId(m.subtype_volumes_ml.ivh ?? 0)} mL` : "Negatif"}
              </div>
            </div>

            <div className="border-b border-r border-[var(--border-hairline)] px-2.5 py-1.5 sm:border-b-0">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Skor ICH
              </div>
              <div
                className={`tabular-nums mt-0.5 text-sm font-semibold ${
                  ich.total_score >= 3
                    ? "text-red-600 dark:text-red-400"
                    : "text-[var(--text-primary)]"
                }`}
              >
                {ich.total_score} / 6{" "}
                <span className="text-xs font-normal text-[var(--text-secondary)]">
                  (GCS {ich.gcs})
                </span>
              </div>
            </div>

            <div className="min-w-0 px-2.5 py-1.5">
              <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                Pemeriksaan Aktif
              </div>
              <div className="mt-0.5 truncate text-xs font-medium text-[var(--text-primary)]" title={analysis.filename}>
                {analysis.filename}
              </div>
              <div className="tabular-nums truncate text-[10px] text-[var(--text-muted)]">
                {SEG_MODE_LABEL[analysis.segmentation_mode] || analysis.segmentation_mode} ·{" "}
                {Math.round(analysis.processing_ms)}&nbsp;ms
              </div>
            </div>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main id="main-workstation" className="flex min-h-0 flex-1 flex-col lg:overflow-hidden">
        {!analysis ? (
          <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center px-4 py-4">
            {/* Zona Unggah Pemeriksaan */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                handleUploadFiles(e.dataTransfer.files);
              }}
              className={`rounded-lg border border-dashed p-5 text-center transition-colors ${
                isDragging
                  ? "border-sky-500 bg-sky-50 dark:bg-sky-950/20"
                  : "border-[var(--border-strong)] bg-[var(--bg-surface)]"
              }`}
            >
              <div className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-full border border-[var(--border-hairline)] bg-[var(--bg-canvas)]">
                <FileCheck2 className="h-5 w-5 text-sky-600 dark:text-sky-400" aria-hidden="true" />
              </div>
              <h1 className="text-lg font-semibold tracking-[-0.015em] text-[var(--text-primary)]">
                Buka Pemeriksaan CT Kepala Non-Kontras
              </h1>
              <p className="mx-auto mt-1.5 max-w-lg text-xs leading-relaxed text-[var(--text-secondary)]">
                Seret folder DICOM dari PACS/CD atau berkas NIfTI (<code className="text-[var(--text-primary)]">.nii.gz</code>)
                ke area ini. Sistem memvalidasi modalitas CT, anatomi kepala, dan ketebalan irisan
                sebelum melakukan rekonstruksi 3D dan perhitungan klinis.
              </p>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5 text-xs">
                <button
                  type="button"
                  onClick={() => folderInputRef.current?.click()}
                  className="btn-press inline-flex items-center gap-1.5 rounded-md bg-[#0284c7] px-4 py-2 font-semibold text-white hover:bg-[#0369a1] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
                >
                  <FolderUp className="h-4 w-4" aria-hidden="true" /> Pilih Folder DICOM
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="btn-press inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-4 py-2 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                >
                  <Upload className="h-4 w-4 text-[var(--text-secondary)]" aria-hidden="true" /> Pilih Berkas NIfTI / ZIP
                </button>
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-x-5 gap-y-1 text-[11px] text-[var(--text-muted)]">
                <span>Modalitas: CT Non-Kontras</span>
                <span>Anatomi: Kepala Intrakranial</span>
                <span className="tabular-nums">Jarak Irisan: &le; 7,0&nbsp;mm</span>
              </div>
            </div>

            {/* Daftar Kasus Evaluasi RS */}
            <div className="mt-4 overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
              <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-4 py-2">
                <h2 className="text-xs font-semibold text-[var(--text-primary)]">
                  Kasus Evaluasi Tersimpan
                </h2>
                <span className="text-[11px] text-[var(--text-muted)]">
                  Klik salah satu pemeriksaan untuk memulai evaluasi 3D
                </span>
              </div>

              <div className="divide-y divide-[var(--border-hairline)]">
                {bhsdCases.length > 0 ? (
                  bhsdCases.map((c) => (
                    <button
                      key={c.patient_id}
                      type="button"
                      onClick={() => handleLoadBhsdCase(c.patient_id)}
                      className="btn-press flex w-full items-center justify-between gap-4 px-4 py-2 text-left hover:bg-[var(--bg-elevated)] focus-visible:bg-[var(--bg-elevated)] focus-visible:outline-none"
                    >
                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium text-[var(--text-primary)]">
                          {c.label}
                        </div>
                        {c.subtitle && (
                          <div className="truncate text-[11px] text-[var(--text-secondary)]">
                            {c.subtitle}
                          </div>
                        )}
                      </div>
                      <span className="shrink-0 rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[11px] font-medium text-sky-600 dark:text-sky-400">
                        Buka
                      </span>
                    </button>
                  ))
                ) : (
                  <button
                    type="button"
                    onClick={() => handleDemoPreset("ich_head")}
                    className="btn-press flex w-full items-center justify-between gap-4 px-4 py-3 text-left hover:bg-[var(--bg-elevated)]"
                  >
                    <div>
                      <div className="text-xs font-medium text-[var(--text-primary)]">
                        Kasus Standar Perdarahan Intrakranial
                      </div>
                      <div className="text-[11px] text-[var(--text-secondary)]">
                        CT Kepala Non-Kontras · Evaluasi Volume &amp; Skor ICH
                      </div>
                    </div>
                    <span className="shrink-0 rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[11px] font-medium text-sky-600 dark:text-sky-400">
                      Buka
                    </span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => handleDemoPreset("abdomen_reject")}
                  className="btn-press flex w-full items-center justify-between gap-4 bg-red-50/70 px-4 py-2.5 text-left hover:bg-red-100/70 focus-visible:outline-none dark:bg-[#141012] dark:hover:bg-red-950/30"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-red-600 dark:text-red-400" aria-hidden="true" />
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-red-800 dark:text-red-200">
                        Uji Validasi Penolakan Protokol · CT Abdomen
                      </div>
                      <div className="truncate text-[11px] text-red-700/80 dark:text-zinc-400">
                        Memastikan sistem otomatis menolak seri CT di luar anatomi kepala
                      </div>
                    </div>
                  </div>
                  <span className="shrink-0 text-[11px] font-medium text-red-700 dark:text-red-300">
                    Uji Tolak
                  </span>
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="grid min-h-0 flex-1 grid-cols-1 gap-px bg-[var(--border-hairline)] lg:grid-cols-12 lg:overflow-hidden">
            <div className="min-h-0 lg:col-span-4 lg:h-full lg:overflow-hidden">
              <MprViewer
                volume={volume}
                measurements={analysis.measurements}
                sliceIndices={sliceIndices}
                onChangeSlice={(axis, idx) =>
                  setSliceIndices((prev) => ({ ...prev, [axis]: idx }))
                }
              />
            </div>

            <div className="min-h-0 lg:col-span-5 lg:h-full lg:overflow-hidden">
              <Viewer3D
                ref={viewer3dRef}
                analysis={analysis}
                theme={theme}
                sync2D={sync2D}
                onToggleSync2D={() => setSync2D((v) => !v)}
                sliceFractions={sliceFractions}
                onClipFractionChange={handleClipFractionChange}
              />
            </div>

            <div className="min-h-0 lg:col-span-3 lg:h-full lg:overflow-hidden">
              <ClinicalPanel
                analysis={analysis}
                viewer3dRef={viewer3dRef}
                onClinicalUpdated={(updated: ClinicalBundle) =>
                  setAnalysis((prev) => (prev ? { ...prev, clinical: updated } : prev))
                }
              />
            </div>
          </div>
        )}
      </main>

      {/* Status Toast */}
      <div aria-live="polite">
        {loadingLabel && (
          <div className="fixed bottom-4 left-1/2 z-40 flex -translate-x-1/2 items-center gap-2.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] shadow-2xl">
            <span
              className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-[var(--border-strong)] border-t-sky-500"
              aria-hidden="true"
            />
            <span>{loadingLabel}</span>
          </div>
        )}
      </div>

      {/* Dialog Penolakan Penjaga Pintu */}
      <GatekeeperModal rejection={rejection} onClose={() => setRejection(null)} />
    </div>
  );
}

export default App;

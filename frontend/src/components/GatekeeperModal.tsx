import { useEffect, useRef } from "react";
import { ShieldAlert, X } from "lucide-react";
import type { GatekeeperRejection } from "../types/hematom";

interface Props {
  rejection: GatekeeperRejection | null;
  onClose: () => void;
}

const DETAIL_LABELS: Record<string, string> = {
  reason: "Alasan Penolakan",
  matched_keyword: "Penanda Seri",
  body_part: "Bagian Tubuh (DICOM)",
  modality: "Modalitas Terdeteksi",
  slice_thickness_mm: "Ketebalan Irisan (mm)",
  num_slices: "Jumlah Irisan",
  median_width_mm: "Lebar Anatomi (mm)",
  median_height_mm: "Tinggi Anatomi (mm)",
  median_air_fraction: "Fraksi Rongga Udara",
  median_bone_fraction: "Fraksi Tulang",
  median_brain_fraction: "Fraksi Parenkim",
};

export function GatekeeperModal({ rejection, onClose }: Props) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!rejection) return;
    closeBtnRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [rejection, onClose]);

  if (!rejection) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center overscroll-contain bg-black/50 p-4 backdrop-blur-xs dark:bg-black/75"
      role="dialog"
      aria-modal="true"
      aria-labelledby="gatekeeper-dialog-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-enter w-full max-w-md overflow-hidden rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-2xl">
        <div className="h-1 w-full bg-red-600" />
        <div className="p-5">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-red-50 text-red-600 ring-1 ring-red-200 dark:bg-red-950/80 dark:text-red-400 dark:ring-red-900/70">
                <ShieldAlert className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <div className="text-[11px] font-medium uppercase tracking-wider text-red-600 dark:text-red-400">
                  Validasi Protokol CT · {rejection.code}
                </div>
                <h2 id="gatekeeper-dialog-title" className="mt-0.5 text-base font-semibold text-[var(--text-primary)]">
                  {rejection.message}
                </h2>
              </div>
            </div>
            <button
              ref={closeBtnRef}
              onClick={onClose}
              aria-label="Tutup dialog penolakan"
              className="btn-press rounded-md p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          <p className="mt-3 text-xs leading-relaxed text-[var(--text-secondary)]">
            Sistem hanya memproses <strong>CT kepala non-kontras</strong> dengan jarak irisan{" "}
            <strong className="tabular-nums">&le; 7,0&nbsp;mm</strong>. Pastikan seri yang dipilih
            bukan CT toraks, abdomen, atau MRI, lalu unggah ulang folder DICOM atau berkas NIfTI yang sesuai.
          </p>

          {Object.keys(rejection.details || {}).length > 0 && (
            <div className="mt-3.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 text-xs">
              <div className="mb-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
                Parameter Pemeriksaan Terdeteksi
              </div>
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5">
                {Object.entries(rejection.details).map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="truncate text-[var(--text-muted)]" title={k}>
                      {DETAIL_LABELS[k] || k}
                    </dt>
                    <dd className="tabular-nums text-right font-mono text-[11px] text-[var(--text-primary)]">
                      {String(v)}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          )}

          <div className="mt-4 flex justify-end">
            <button
              onClick={onClose}
              className="btn-press rounded-md bg-[var(--bg-elevated)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)] ring-1 ring-[var(--border-strong)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              Tutup dan Pilih CT Kepala Lain
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

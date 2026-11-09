import { useEffect, useState } from "react";
import {
  Check,
  CheckCircle2,
  Copy,
  FileDown,
  Minus,
  Plus,
  Send,
  ShieldCheck,
  Video,
} from "lucide-react";
import { fmtId, type ClinicalBundle, type ScanAnalysis } from "../types/hematom";
import type { Viewer3DHandle } from "./Viewer3D";

interface Props {
  analysis: ScanAnalysis;
  viewer3dRef: React.RefObject<Viewer3DHandle | null>;
  onClinicalUpdated: (clinical: ClinicalBundle) => void;
}

const DECISIONS = [
  {
    value: "Rujuk ke Bedah Saraf (RS Pengampu)",
    desc: "Kirim resume SBAR, laporan PDF, dan video 3D ke RS rujukan.",
  },
  {
    value: "Kraniotomi Evakuasi di RSUD",
    desc: "Tindakan operasi evakuasi di RSUD oleh dokter bedah terlatih.",
  },
  {
    value: "Konservatif & Observasi Ketat",
    desc: "Tata laksana medikamentosa, pemantauan GCS berkala, dan CT ulang.",
  },
];

export function ClinicalPanel({ analysis, viewer3dRef, onClinicalUpdated }: Props) {
  const [activeTab, setActiveTab] = useState<"assessment" | "referral">("assessment");
  const [gcs, setGcs] = useState<number>(10);
  const [age, setAge] = useState<number>(64);
  const [patientRef, setPatientRef] = useState<string>("Pasien IGD");
  const [decision, setDecision] = useState<string>(DECISIONS[0].value);
  const [locationOverride, setLocationOverride] = useState<"auto" | "supratentorial" | "infratentorial">("auto");
  const [updating, setUpdating] = useState(false);
  const [copiedSbar, setCopiedSbar] = useState(false);

  const [exportState, setExportState] = useState<{
    busy: boolean;
    elapsedMs?: number;
    pdfUrl?: string;
    videoUrl?: string;
    videoMethod?: string;
    copiedWa?: boolean;
    error?: string;
  }>({ busy: false });

  useEffect(() => {
    setGcs(analysis.clinical.ich_score.gcs);
    setAge(analysis.clinical.ich_score.age);
    setPatientRef(analysis.clinical.patient_ref);
    setDecision(analysis.clinical.decision);
    setLocationOverride(analysis.clinical.location_override || "auto");
    setCopiedSbar(false);
    setExportState((prev) => {
      if (prev.pdfUrl) URL.revokeObjectURL(prev.pdfUrl);
      if (prev.videoUrl) URL.revokeObjectURL(prev.videoUrl);
      return { busy: false };
    });
  }, [analysis.scan_id]);

  const submitClinical = async (
    overrides?: Partial<{
      gcs: number;
      age: number;
      patient_ref: string;
      decision: string;
      location_override: "auto" | "supratentorial" | "infratentorial";
      simulate_hallucination: boolean;
    }>
  ) => {
    setUpdating(true);
    try {
      const resp = await fetch(`/api/scans/${analysis.scan_id}/clinical`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gcs: overrides?.gcs ?? gcs,
          age: overrides?.age ?? age,
          patient_ref: overrides?.patient_ref ?? patientRef,
          decision: overrides?.decision ?? decision,
          location_override: overrides?.location_override ?? locationOverride,
          simulate_hallucination: overrides?.simulate_hallucination ?? false,
        }),
      });
      if (resp.ok) {
        const updated = (await resp.json()) as ClinicalBundle;
        onClinicalUpdated(updated);
      }
    } finally {
      setUpdating(false);
    }
  };

  const handleExportReferralPackage = async () => {
    setExportState({ busy: true });
    const t0 = performance.now();

    try {
      const snapshot = viewer3dRef.current?.captureSnapshotDataUrl() ?? null;

      const pdfPromise = fetch(`/api/scans/${analysis.scan_id}/export/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ snapshot_3d_base64: snapshot }),
      }).then(async (r) => {
        if (!r.ok) throw new Error("Gagal menyusun PDF laporan klinis.");
        return r.blob();
      });

      const videoPromise = viewer3dRef.current
        ? viewer3dRef.current.record360VideoMp4()
        : fetch(`/api/scans/${analysis.scan_id}/export/video`, { method: "POST" }).then(
            async (r) => ({
              blob: await r.blob(),
              elapsedMs: 0,
              method: "Server MP4 Encoder",
            })
          );

      const [pdfBlob, videoRes] = await Promise.all([pdfPromise, videoPromise]);
      const elapsedMs = Math.round(performance.now() - t0);

      const pdfUrl = URL.createObjectURL(pdfBlob);
      const videoUrl = URL.createObjectURL(videoRes.blob);

      setExportState({
        busy: false,
        elapsedMs,
        pdfUrl,
        videoUrl,
        videoMethod: videoRes.method,
      });
    } catch (err) {
      setExportState({
        busy: false,
        error: err instanceof Error ? err.message : "Gagal menyiapkan paket rujukan.",
      });
    }
  };

  const { measurements: m, clinical } = analysis;
  const { ich_score: ich, guidelines, narrative } = clinical;

  const triggeredCount = guidelines.filter((g) => g.status === "triggered").length;
  const sortedGuidelines = [...guidelines].sort((a, b) => {
    const rank = { triggered: 0, warning: 1, not_triggered: 2 };
    return rank[a.status] - rank[b.status];
  });

  const rejectedAttempt = narrative.attempts.find((a) => !a.accepted);

  return (
    <aside className="flex h-full min-h-0 flex-col overflow-hidden bg-[var(--bg-surface)]">
      {/* Segmented Tab Bar */}
      <div className="shrink-0 border-b border-[var(--border-hairline)] px-2.5 py-1.5">
        <div
          role="tablist"
          aria-label="Panel Evaluasi Klinis"
          className="grid grid-cols-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5 text-xs"
        >
          <button
            role="tab"
            id="tab-assessment"
            aria-selected={activeTab === "assessment"}
            aria-controls="panel-assessment"
            onClick={() => setActiveTab("assessment")}
            className={`btn-press flex items-center justify-center gap-1.5 rounded px-2 py-1.5 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              activeTab === "assessment"
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <span>Penilaian & Indikasi</span>
            {triggeredCount > 0 && (
              <span className="tabular-nums rounded-full bg-red-50 px-1.5 py-0.2 text-[10px] font-semibold text-red-700 ring-1 ring-red-200 dark:bg-red-950 dark:text-red-300 dark:ring-red-800/80">
                {triggeredCount}
              </span>
            )}
          </button>

          <button
            role="tab"
            id="tab-referral"
            aria-selected={activeTab === "referral"}
            aria-controls="panel-referral"
            onClick={() => setActiveTab("referral")}
            className={`btn-press flex items-center justify-center gap-1.5 rounded px-2 py-1.5 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              activeTab === "referral"
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <span>Tindakan & Rujukan</span>
            {narrative.verified && (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Konten Tab */}
      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2.5">
        {activeTab === "assessment" ? (
          <div
            role="tabpanel"
            id="panel-assessment"
            aria-labelledby="tab-assessment"
            className="space-y-4"
          >
            {/* Parameter Pasien */}
            <section>
              <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Parameter Klinis Pasien
              </h3>

              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="col-span-2">
                  <label htmlFor="patient-ref-input" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    No. Rekam Medis / Inisial
                  </label>
                  <input
                    id="patient-ref-input"
                    name="patient_ref"
                    type="text"
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="Contoh: RM-2026-0412…"
                    value={patientRef}
                    onChange={(e) => setPatientRef(e.target.value)}
                    onBlur={() => submitClinical({ patient_ref: patientRef.trim() || "Pasien IGD" })}
                    className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus-visible:border-sky-500 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-500"
                  />
                </div>

                <div>
                  <label htmlFor="gcs-input" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Skor GCS (3–15)
                  </label>
                  <div className="flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                    <button
                      type="button"
                      aria-label="Kurangi GCS"
                      onClick={() => {
                        const v = Math.max(3, gcs - 1);
                        setGcs(v);
                        submitClinical({ gcs: v });
                      }}
                      className="btn-press px-2 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                    >
                      <Minus className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <input
                      id="gcs-input"
                      name="gcs"
                      type="number"
                      inputMode="numeric"
                      autoComplete="off"
                      min={3}
                      max={15}
                      value={gcs}
                      onChange={(e) => {
                        const v = Math.max(3, Math.min(15, Number(e.target.value) || 3));
                        setGcs(v);
                        submitClinical({ gcs: v });
                      }}
                      className="tabular-nums w-full bg-transparent text-center font-mono text-xs font-semibold text-[var(--text-primary)] focus-visible:outline-none"
                    />
                    <button
                      type="button"
                      aria-label="Tambah GCS"
                      onClick={() => {
                        const v = Math.min(15, gcs + 1);
                        setGcs(v);
                        submitClinical({ gcs: v });
                      }}
                      className="btn-press px-2 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                    >
                      <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                <div>
                  <label htmlFor="age-input" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Usia (tahun)
                  </label>
                  <input
                    id="age-input"
                    name="age"
                    type="number"
                    inputMode="numeric"
                    autoComplete="off"
                    min={0}
                    max={120}
                    value={age}
                    onChange={(e) => {
                      const v = Math.max(0, Math.min(120, Number(e.target.value) || 0));
                      setAge(v);
                      submitClinical({ age: v });
                    }}
                    className="tabular-nums w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono text-xs font-semibold text-[var(--text-primary)] focus-visible:border-sky-500 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-500"
                  />
                </div>

                <div className="col-span-2">
                  <label htmlFor="compartment-select" className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Lokasi Kompartemen
                  </label>
                  <select
                    id="compartment-select"
                    value={locationOverride}
                    onChange={(e) => {
                      const v = e.target.value as "auto" | "supratentorial" | "infratentorial";
                      setLocationOverride(v);
                      submitClinical({ location_override: v });
                    }}
                    className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus-visible:border-sky-500 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-500"
                  >
                    <option value="auto">
                      Otomatis ({m.location_compartment === "infratentorial" ? "Infratentorial" : "Supratentorial"})
                    </option>
                    <option value="supratentorial">Supratentorial</option>
                    <option value="infratentorial">Infratentorial (Serebelar / Batang Otak)</option>
                  </select>
                </div>
              </div>
            </section>

            {/* Rincian Skor ICH Hemphill */}
            <section className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Skor ICH (Hemphill)
                </h3>
                <span className="tabular-nums font-mono text-xs font-semibold text-[var(--text-primary)]">
                  Total {ich.total_score} / 6
                </span>
              </div>

              <div className="divide-y divide-[var(--border-subtle)] text-[11px]">
                <div className="flex justify-between py-1 text-[var(--text-secondary)]">
                  <span>GCS ({ich.gcs})</span>
                  <span className="tabular-nums font-mono font-medium text-[var(--text-primary)]">+{ich.components.gcs_points}</span>
                </div>
                <div className="flex justify-between py-1 text-[var(--text-secondary)]">
                  <span>Volume &ge; 30 mL ({fmtId(ich.volume_ml)}&nbsp;mL)</span>
                  <span className="tabular-nums font-mono font-medium text-[var(--text-primary)]">+{ich.components.volume_points}</span>
                </div>
                <div className="flex justify-between py-1 text-[var(--text-secondary)]">
                  <span>Perdarahan Intraventrikel</span>
                  <span className="tabular-nums font-mono font-medium text-[var(--text-primary)]">+{ich.components.ivh_points}</span>
                </div>
                <div className="flex justify-between py-1 text-[var(--text-secondary)]">
                  <span>Asal Infratentorial</span>
                  <span className="tabular-nums font-mono font-medium text-[var(--text-primary)]">+{ich.components.infratentorial_points}</span>
                </div>
                <div className="flex justify-between py-1 text-[var(--text-secondary)]">
                  <span>Usia &ge; 80 tahun ({ich.age}&nbsp;th)</span>
                  <span className="tabular-nums font-mono font-medium text-[var(--text-primary)]">+{ich.components.age_points}</span>
                </div>
              </div>
              <p className="mt-2 border-t border-[var(--border-subtle)] pt-2 text-[10px] leading-relaxed text-[var(--text-muted)]">
                Estimasi mortalitas 30 hari populasi studi: {ich.mortality_30d_pct}%. Bukan dasar penghentian tata laksana aktif.
              </p>
            </section>

            {/* Daftar Kriteria Indikasi Bedah */}
            <section>
              <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Kriteria Indikasi Bedah
              </h3>
              <div className="space-y-2">
                {sortedGuidelines.map((g) => (
                  <div
                    key={g.id}
                    className={`rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 text-[11px] ${
                      g.status === "triggered"
                        ? "border-l-2 border-l-red-500"
                        : g.status === "warning"
                          ? "border-l-2 border-l-amber-500"
                          : "opacity-80"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-medium text-[var(--text-primary)]">{g.title}</span>
                      <span
                        className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                          g.status === "triggered"
                            ? "bg-red-50 text-red-700 ring-1 ring-red-200 dark:bg-red-950/90 dark:text-red-300 dark:ring-red-800/70"
                            : g.status === "warning"
                              ? "bg-amber-50 text-amber-800 ring-1 ring-amber-200 dark:bg-amber-950/90 dark:text-amber-300 dark:ring-amber-800/70"
                              : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
                        }`}
                      >
                        {g.status === "triggered"
                          ? "Terpenuhi"
                          : g.status === "warning"
                            ? "Perhatian"
                            : "Tidak terpenuhi"}
                      </span>
                    </div>
                    <div className="tabular-nums mt-1 text-[11px] text-[var(--text-secondary)]">{g.measured_text}</div>
                    <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">{g.source}</div>
                  </div>
                ))}
              </div>
            </section>
          </div>
        ) : (
          <div
            role="tabpanel"
            id="panel-referral"
            aria-labelledby="tab-referral"
            className="space-y-4"
          >
            {/* Keputusan Dokter */}
            <fieldset>
              <legend className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Keputusan Dokter Penanggung Jawab
              </legend>
              <div className="space-y-1.5">
                {DECISIONS.map((opt) => {
                  const selected = decision === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => {
                        setDecision(opt.value);
                        submitClinical({ decision: opt.value });
                      }}
                      className={`btn-press w-full rounded-md border p-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                        selected
                          ? "border-sky-500 bg-sky-50 dark:border-sky-600/80 dark:bg-sky-950/30"
                          : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--text-primary)]">
                        <span>{opt.value}</span>
                        {selected && <Check className="h-3.5 w-3.5 shrink-0 text-sky-600 dark:text-sky-400" aria-hidden="true" />}
                      </div>
                      <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">{opt.desc}</p>
                    </button>
                  );
                })}
              </div>
            </fieldset>

            {/* Ringkasan Rujukan SBAR & Verifikator Angka */}
            <section className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
                  <ShieldCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                  <span>Ringkasan SBAR</span>
                </div>
                <span className="tabular-nums rounded bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700 ring-1 ring-emerald-200 dark:bg-emerald-950/70 dark:text-emerald-300 dark:ring-emerald-800/70">
                  Terverifikasi · {narrative.verification.checked_count} angka sesuai
                </span>
              </div>

              <pre className="whitespace-pre-wrap rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 font-sans text-[11px] leading-relaxed text-[var(--text-primary)]">
                {narrative.final_text}
              </pre>

              {rejectedAttempt && (
                <div className="mt-2 rounded border border-amber-300 bg-amber-50 p-2 text-[10px] leading-relaxed text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/30 dark:text-amber-200">
                  <strong>Log Verifikasi:</strong> Draf #1 ditolak otomatis (
                  {rejectedAttempt.verification.mismatches.map((mm) => mm.reason).join("; ")}) dan
                  dikoreksi pada percobaan #{narrative.attempts_count}.
                </div>
              )}

              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(narrative.final_text);
                    setCopiedSbar(true);
                    setTimeout(() => setCopiedSbar(false), 1800);
                  }}
                  className="btn-press inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                >
                  <Copy className="h-3 w-3 text-[var(--text-secondary)]" aria-hidden="true" />
                  {copiedSbar ? "Tersalin" : "Salin Teks SBAR"}
                </button>

                <button
                  type="button"
                  disabled={updating}
                  onClick={() => submitClinical({ simulate_hallucination: true })}
                  className="btn-press text-[11px] font-medium text-[var(--text-secondary)] underline decoration-[var(--border-strong)] underline-offset-4 hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:opacity-50"
                >
                  Uji Verifikasi Angka
                </button>
              </div>
            </section>
          </div>
        )}
      </div>

      {/* Sticky Footer Ekspor Paket Rujukan */}
      <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5">
        <button
          type="button"
          disabled={exportState.busy}
          onClick={handleExportReferralPackage}
          className="btn-press flex w-full items-center justify-center gap-2 rounded-md bg-[#0284c7] px-3.5 py-2.5 text-xs font-semibold text-white hover:bg-[#0369a1] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 disabled:opacity-60"
        >
          <Send className="h-3.5 w-3.5" aria-hidden="true" />
          {exportState.busy ? "Menyiapkan PDF & video 3D…" : "Siapkan Paket Rujukan (PDF + Video 3D)"}
        </button>

        <div aria-live="polite">
          {exportState.error && (
            <p className="mt-2 text-[11px] text-red-600 dark:text-red-400">{exportState.error}</p>
          )}

          {exportState.pdfUrl && exportState.videoUrl && (
            <div className="mt-2.5 rounded-md border border-emerald-300 bg-emerald-50 p-2.5 text-xs dark:border-emerald-900/70 dark:bg-emerald-950/20">
              <div className="flex items-center justify-between text-[11px] font-medium text-emerald-800 dark:text-emerald-300">
                <span>Paket rujukan siap</span>
                <span className="tabular-nums font-mono text-[10px] text-emerald-700 dark:text-emerald-400/90">
                  {((exportState.elapsedMs ?? 0) / 1000).toFixed(2).replace(".", ",")} dtk
                </span>
              </div>
              <div className="mt-0.5 text-[10px] text-emerald-800/80 dark:text-zinc-400">{exportState.videoMethod}</div>
              <div className="mt-2 grid grid-cols-3 gap-1.5">
                <a
                  href={exportState.pdfUrl}
                  download={`hematom_rujukan_${analysis.scan_id}.pdf`}
                  className="btn-press inline-flex items-center justify-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                >
                  <FileDown className="h-3.5 w-3.5 text-red-500 dark:text-red-400" aria-hidden="true" /> PDF
                </a>
                <a
                  href={exportState.videoUrl}
                  download={`hematom_3d_10dtk_${analysis.scan_id}.mp4`}
                  className="btn-press inline-flex items-center justify-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                >
                  <Video className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" aria-hidden="true" /> Video 10d
                </a>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(narrative.final_text);
                    setExportState((s) => ({ ...s, copiedWa: true }));
                  }}
                  className="btn-press inline-flex items-center justify-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
                >
                  <Copy className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />{" "}
                  {exportState.copiedWa ? "Tersalin" : "Teks WA"}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}

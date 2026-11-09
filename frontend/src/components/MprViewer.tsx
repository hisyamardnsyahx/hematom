import { useEffect, useRef, useState } from "react";
import { AlertCircle, Layers, Ruler } from "lucide-react";
import type { ClinicalMeasurements, VolumePack, WindowPresetKey } from "../types/hematom";

interface Props {
  volume: VolumePack | null;
  measurements: ClinicalMeasurements | null;
  sliceIndices: { z: number; y: number; x: number };
  onChangeSlice: (axis: "z" | "y" | "x", index: number) => void;
}

const WINDOW_PRESETS: Record<WindowPresetKey, { label: string; wl: number; ww: number }> = {
  brain: { label: "Otak", wl: 40, ww: 80 },
  subdural: { label: "Subdural", wl: 80, ww: 200 },
  bone: { label: "Tulang", wl: 600, ww: 2800 },
};

const LABEL_RGB: Record<number, [number, number, number]> = {
  1: [239, 68, 68],   // IPH
  2: [249, 115, 22],  // EDH
  3: [236, 72, 153],  // SDH
  4: [56, 189, 248],  // IVH
};

export function MprViewer({ volume, measurements, sliceIndices, onChangeSlice }: Props) {
  const axialRef = useRef<HTMLCanvasElement | null>(null);
  const coronalRef = useRef<HTMLCanvasElement | null>(null);
  const sagittalRef = useRef<HTMLCanvasElement | null>(null);

  const [windowKey, setWindowKey] = useState<WindowPresetKey>("brain");
  const [showOverlay, setShowOverlay] = useState(true);
  const [showUncertainty, setShowUncertainty] = useState(true);
  const [showCalipers, setShowCalipers] = useState(true);

  useEffect(() => {
    if (!volume) return;
    const [nz, ny, nx] = volume.shape;
    const [sz, sy, sx] = volume.spacing;
    const { wl, ww } = WINDOW_PRESETS[windowKey];
    const huLow = wl - ww / 2;

    const renderPlane = (
      canvas: HTMLCanvasElement | null,
      w: number,
      h: number,
      aspectRatio: number,
      pixelAt: (px: number, py: number) => number,
      crosshair: { cx: number; cy: number },
      drawExtras?: (ctx: CanvasRenderingContext2D, scaleX: number, scaleY: number) => void
    ) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const offCtx = off.getContext("2d");
      if (!offCtx) return;

      const imgData = offCtx.createImageData(w, h);
      const out = imgData.data;

      for (let py = 0; py < h; py++) {
        for (let px = 0; px < w; px++) {
          const idx = pixelAt(px, py);
          const huVal = volume.hu[idx];
          const norm = Math.max(0, Math.min(1, (huVal - huLow) / ww));
          let r = norm * 255;
          let g = norm * 255;
          let b = norm * 255;

          if (showUncertainty && volume.uncertainty[idx] > 0) {
            r = r * 0.42 + 250 * 0.58;
            g = g * 0.42 + 204 * 0.58;
            b = b * 0.42 + 21 * 0.58;
          }

          if (showOverlay && volume.mask[idx] > 0) {
            const c = LABEL_RGB[volume.mask[idx]] || [239, 68, 68];
            r = r * 0.35 + c[0] * 0.65;
            g = g * 0.35 + c[1] * 0.65;
            b = b * 0.35 + c[2] * 0.65;
          }

          const p4 = (py * w + px) * 4;
          out[p4] = r;
          out[p4 + 1] = g;
          out[p4 + 2] = b;
          out[p4 + 3] = 255;
        }
      }
      offCtx.putImageData(imgData, 0, 0);

      const cw = canvas.width;
      const ch = canvas.height;
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, cw, ch);

      const drawW = aspectRatio >= 1 ? cw : ch * aspectRatio;
      const drawH = aspectRatio >= 1 ? cw / aspectRatio : ch;
      const scale = Math.min(cw / drawW, ch / drawH);
      const finalW = drawW * scale;
      const finalH = drawH * scale;
      const ox = (cw - finalW) / 2;
      const oy = (ch - finalH) / 2;

      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, ox, oy, finalW, finalH);

      const sxScale = finalW / w;
      const syScale = finalH / h;

      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.36)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      const cxPx = ox + crosshair.cx * sxScale;
      const cyPx = oy + crosshair.cy * syScale;
      ctx.beginPath();
      ctx.moveTo(cxPx, oy);
      ctx.lineTo(cxPx, oy + finalH);
      ctx.moveTo(ox, cyPx);
      ctx.lineTo(ox + finalW, cyPx);
      ctx.stroke();
      ctx.restore();

      if (drawExtras) {
        ctx.save();
        ctx.translate(ox, oy);
        drawExtras(ctx, sxScale, syScale);
        ctx.restore();
      }
    };

    const zIdx = Math.max(0, Math.min(nz - 1, sliceIndices.z));
    const yIdx = Math.max(0, Math.min(ny - 1, sliceIndices.y));
    const xIdx = Math.max(0, Math.min(nx - 1, sliceIndices.x));

    // 1. Axial
    renderPlane(
      axialRef.current,
      nx,
      ny,
      (nx * sx) / (ny * sy),
      (px, py) => zIdx * ny * nx + py * nx + px,
      { cx: xIdx, cy: yIdx },
      (ctx, sxScale, syScale) => {
        if (!showCalipers || !measurements) return;
        const { abc2, midline_shift: mls } = measurements;
        if (Math.abs(zIdx - abc2.z_max_index) <= 1 && abc2.a_line.length === 2 && abc2.b_line.length === 2) {
          ctx.lineWidth = 1.8;
          ctx.strokeStyle = "#38bdf8";
          ctx.beginPath();
          ctx.moveTo(abc2.a_line[0][0] * sxScale, abc2.a_line[0][1] * syScale);
          ctx.lineTo(abc2.a_line[1][0] * sxScale, abc2.a_line[1][1] * syScale);
          ctx.stroke();

          ctx.strokeStyle = "#facc15";
          ctx.beginPath();
          ctx.moveTo(abc2.b_line[0][0] * sxScale, abc2.b_line[0][1] * syScale);
          ctx.lineTo(abc2.b_line[1][0] * sxScale, abc2.b_line[1][1] * syScale);
          ctx.stroke();

          ctx.fillStyle = "#e4e4e7";
          ctx.font = "600 11px ui-monospace, SFMono-Regular, monospace";
          ctx.fillText(
            `A ${abc2.a_cm.toFixed(1).replace(".", ",")} cm · B ${abc2.b_cm.toFixed(1).replace(".", ",")} cm`,
            8,
            18
          );
        }
        if (mls.shift_mm >= 1.0 && Math.abs(zIdx - mls.z_index) <= 2) {
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = "rgba(161, 161, 170, 0.75)";
          ctx.beginPath();
          ctx.moveTo(mls.ideal_x * sxScale, mls.y_min * syScale);
          ctx.lineTo(mls.ideal_x * sxScale, mls.y_max * syScale);
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.strokeStyle = "#ef4444";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(mls.shifted_x * sxScale, mls.y_min * syScale);
          ctx.lineTo(mls.shifted_x * sxScale, mls.y_max * syScale);
          ctx.stroke();
        }
      }
    );

    // 2. Coronal
    renderPlane(
      coronalRef.current,
      nx,
      nz,
      (nx * sx) / (nz * sz),
      (px, py) => (nz - 1 - py) * ny * nx + yIdx * nx + px,
      { cx: xIdx, cy: nz - 1 - zIdx }
    );

    // 3. Sagittal
    renderPlane(
      sagittalRef.current,
      ny,
      nz,
      (ny * sy) / (nz * sz),
      (px, py) => (nz - 1 - py) * ny * nx + px * nx + xIdx,
      { cx: yIdx, cy: nz - 1 - zIdx }
    );
  }, [volume, measurements, sliceIndices, windowKey, showOverlay, showUncertainty, showCalipers]);

  const [nz, ny, nx] = volume?.shape ?? [1, 1, 1];
  const activeWindow = WINDOW_PRESETS[windowKey];

  const handleWheel = (axis: "z" | "y" | "x", maxIdx: number) => (e: React.WheelEvent) => {
    e.preventDefault();
    if (!volume) return;
    const delta = e.deltaY > 0 ? 1 : -1;
    const next = Math.max(0, Math.min(maxIdx, sliceIndices[axis] + delta));
    onChangeSlice(axis, next);
  };

  const handleKeySlice = (axis: "z" | "y" | "x", maxIdx: number) => (e: React.KeyboardEvent) => {
    if (!volume) return;
    if (e.key === "ArrowUp" || e.key === "ArrowRight") {
      e.preventDefault();
      onChangeSlice(axis, Math.min(maxIdx, sliceIndices[axis] + 1));
    } else if (e.key === "ArrowDown" || e.key === "ArrowLeft") {
      e.preventDefault();
      onChangeSlice(axis, Math.max(0, sliceIndices[axis] - 1));
    }
  };

  return (
    <section className="flex h-full min-h-0 flex-col overflow-hidden bg-[var(--bg-surface)]">
      {/* Toolbar PACS Ringkas */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-2.5 py-1.5">
        <div className="flex items-center gap-2">
          <h2 className="text-xs font-semibold tracking-tight text-[var(--text-primary)]">
            Irisan MPR 2D
          </h2>
          <div
            role="group"
            aria-label="Preset CT Window"
            className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5 text-[11px]"
          >
            {(Object.keys(WINDOW_PRESETS) as WindowPresetKey[]).map((key) => (
              <button
                key={key}
                onClick={() => setWindowKey(key)}
                className={`btn-press rounded px-2 py-0.5 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                  windowKey === key
                    ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {WINDOW_PRESETS[key].label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1 text-[11px]">
          <button
            onClick={() => setShowOverlay((v) => !v)}
            aria-pressed={showOverlay}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              showOverlay
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Layers className="h-3 w-3 text-red-500 dark:text-red-400" aria-hidden="true" /> Segmentasi
          </button>
          <button
            onClick={() => setShowUncertainty((v) => !v)}
            aria-pressed={showUncertainty}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              showUncertainty
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <AlertCircle className="h-3 w-3 text-amber-500 dark:text-amber-400" aria-hidden="true" /> Tepi Ragu
          </button>
          <button
            onClick={() => setShowCalipers((v) => !v)}
            aria-pressed={showCalipers}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              showCalipers
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Ruler className="h-3 w-3 text-sky-600 dark:text-sky-400" aria-hidden="true" /> Kaliper
          </button>
        </div>
      </div>

      {/* 3 Kanvas MPR (latar DICOM wajib hitam murni di mode terang & gelap sesuai standar GSDF) */}
      {volume && (
        <div className="dicom-stage flex min-h-0 flex-1 flex-col divide-y divide-[#262d38] overflow-hidden">
          {/* Axial Utama */}
          <div
            tabIndex={0}
            onKeyDown={handleKeySlice("z", nz - 1)}
            aria-label="Irisan Axial CT, gunakan panah atas atau bawah untuk berpindah irisan"
            className="relative flex min-h-0 flex-[1.35] flex-col bg-black p-1.5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-sky-500"
          >
            <div className="pointer-events-none mb-0.5 flex shrink-0 items-center justify-between font-mono text-[10px] tabular-nums text-zinc-400 select-none">
              <span className="font-semibold text-zinc-200">AXIAL</span>
              <span>
                {sliceIndices.z + 1} / {nz} · WL {activeWindow.wl} WW {activeWindow.ww}
              </span>
            </div>

            <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
              <canvas
                ref={axialRef}
                width={380}
                height={270}
                onWheel={handleWheel("z", nz - 1)}
                className="h-full max-h-full max-w-full cursor-ns-resize bg-black object-contain"
              />
              <span className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 font-mono text-[9px] text-zinc-500 select-none">
                A
              </span>
              <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 font-mono text-[9px] text-zinc-500 select-none">
                P
              </span>
              <span className="pointer-events-none absolute top-1/2 left-1 -translate-y-1/2 font-mono text-[9px] text-zinc-500 select-none">
                R
              </span>
              <span className="pointer-events-none absolute top-1/2 right-1 -translate-y-1/2 font-mono text-[9px] text-zinc-500 select-none">
                L
              </span>
            </div>

            <input
              type="range"
              aria-label="Slider irisan Axial"
              min={0}
              max={Math.max(0, nz - 1)}
              value={sliceIndices.z}
              onChange={(e) => onChangeSlice("z", Number(e.target.value))}
              className="pacs-slider mt-1 w-full shrink-0"
            />
          </div>

          {/* Coronal & Sagittal */}
          <div className="grid min-h-0 flex-1 grid-cols-2 divide-x divide-[#262d38] overflow-hidden bg-black">
            <div
              tabIndex={0}
              onKeyDown={handleKeySlice("y", ny - 1)}
              aria-label="Irisan Coronal CT"
              className="flex min-h-0 flex-col p-1.5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-sky-500"
            >
              <div className="pointer-events-none mb-0.5 flex shrink-0 items-center justify-between font-mono text-[10px] tabular-nums text-zinc-400 select-none">
                <span className="font-semibold text-zinc-200">CORONAL</span>
                <span>
                  {sliceIndices.y + 1}/{ny}
                </span>
              </div>
              <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
                <canvas
                  ref={coronalRef}
                  width={210}
                  height={155}
                  onWheel={handleWheel("y", ny - 1)}
                  className="h-full max-h-full max-w-full cursor-ns-resize bg-black object-contain"
                />
              </div>
              <input
                type="range"
                aria-label="Slider irisan Coronal"
                min={0}
                max={Math.max(0, ny - 1)}
                value={sliceIndices.y}
                onChange={(e) => onChangeSlice("y", Number(e.target.value))}
                className="pacs-slider mt-1 w-full shrink-0"
              />
            </div>

            <div
              tabIndex={0}
              onKeyDown={handleKeySlice("x", nx - 1)}
              aria-label="Irisan Sagittal CT"
              className="flex min-h-0 flex-col p-1.5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-sky-500"
            >
              <div className="pointer-events-none mb-0.5 flex shrink-0 items-center justify-between font-mono text-[10px] tabular-nums text-zinc-400 select-none">
                <span className="font-semibold text-zinc-200">SAGITTAL</span>
                <span>
                  {sliceIndices.x + 1}/{nx}
                </span>
              </div>
              <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
                <canvas
                  ref={sagittalRef}
                  width={210}
                  height={155}
                  onWheel={handleWheel("x", nx - 1)}
                  className="h-full max-h-full max-w-full cursor-ns-resize bg-black object-contain"
                />
              </div>
              <input
                type="range"
                aria-label="Slider irisan Sagittal"
                min={0}
                max={Math.max(0, nx - 1)}
                value={sliceIndices.x}
                onChange={(e) => onChangeSlice("x", Number(e.target.value))}
                className="pacs-slider mt-1 w-full shrink-0"
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

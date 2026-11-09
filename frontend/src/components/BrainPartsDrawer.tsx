import {
  ChevronDown,
  ChevronRight,
  Crosshair,
  Eye,
  EyeOff,
  ListTree,
  Search,
  X,
} from "lucide-react";
import { sideLong, sideShort, type AtlasGroupId, type AtlasPart } from "../utils/brainAtlas";

export interface AtlasGroupSection {
  id: AtlasGroupId;
  label: string;
  hex: string;
  items: AtlasPart[];
}

interface Props {
  totalParts: number;
  visiblePartCount: number;
  groupedParts: AtlasGroupSection[];
  partSearch: string;
  onSearchChange: (q: string) => void;
  expandedGroups: Record<string, boolean>;
  onToggleExpandGroup: (id: AtlasGroupId, nextOpen: boolean) => void;
  isolatedPartKey: string | null;
  selectedPartKey: string | null;
  isPartVisible: (part: AtlasPart) => boolean;
  onShowAllParts: () => void;
  onHideAllParts: () => void;
  onStepIsolatedPart: () => void;
  onToggleGroupHidden: (items: AtlasPart[]) => void;
  onSelectPart: (partKey: string) => void;
  onIsolatePart: (partKey: string) => void;
  onTogglePartHidden: (partKey: string) => void;
  onClose: () => void;
}

export function BrainPartsDrawer({
  totalParts,
  visiblePartCount,
  groupedParts,
  partSearch,
  onSearchChange,
  expandedGroups,
  onToggleExpandGroup,
  isolatedPartKey,
  selectedPartKey,
  isPartVisible,
  onShowAllParts,
  onHideAllParts,
  onStepIsolatedPart,
  onToggleGroupHidden,
  onSelectPart,
  onIsolatePart,
  onTogglePartHidden,
  onClose,
}: Props) {
  return (
    <div className="popover-enter absolute inset-y-0 right-0 z-20 flex w-72 max-w-[88%] flex-col border-l border-[var(--border-hairline)] bg-[var(--bg-surface)]/96 shadow-2xl backdrop-blur-xs">
      <div className="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] px-3 py-2">
        <div className="flex items-center gap-1.5">
          <ListTree className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" aria-hidden="true" />
          <span className="text-xs font-semibold text-[var(--text-primary)]">Struktur Otak</span>
          <span className="tabular-nums rounded bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
            {visiblePartCount}/{totalParts}
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Tutup daftar bagian otak"
          className="btn-press rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Pencarian & Aksi Massal */}
      <div className="shrink-0 space-y-2 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <input
            type="search"
            value={partSearch}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Cari girus, lobus, arteri…"
            aria-label="Cari struktur otak"
            className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1 pr-7 pl-7 text-[11px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus-visible:border-sky-500 focus-visible:outline-none"
          />
          {partSearch && (
            <button
              type="button"
              onClick={() => onSearchChange("")}
              aria-label="Hapus pencarian"
              className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3 w-3" aria-hidden="true" />
            </button>
          )}
        </div>

        <div className="grid grid-cols-3 gap-1 text-[10px]">
          <button
            type="button"
            onClick={onShowAllParts}
            className="btn-press inline-flex items-center justify-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
          >
            <Eye className="h-3 w-3 text-emerald-600 dark:text-emerald-400" aria-hidden="true" /> Semua
          </button>
          <button
            type="button"
            onClick={onHideAllParts}
            className="btn-press inline-flex items-center justify-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
          >
            <EyeOff className="h-3 w-3 text-amber-600 dark:text-amber-400" aria-hidden="true" /> Sembunyi
          </button>
          <button
            type="button"
            onClick={onStepIsolatedPart}
            className="btn-press inline-flex items-center justify-center gap-1 rounded bg-[#0284c7] px-1.5 py-1 font-medium text-white hover:bg-[#0369a1]"
          >
            <Crosshair className="h-3 w-3" aria-hidden="true" /> 1 per 1
          </button>
        </div>
      </div>

      {/* Daftar Grup & Bagian Satu per Satu */}
      <div className="min-h-0 flex-1 divide-y divide-[var(--border-subtle)] overflow-y-auto text-[11px]">
        {groupedParts.length === 0 ? (
          <div className="p-4 text-center text-[var(--text-muted)]">
            Tidak ada bagian otak yang cocok.
          </div>
        ) : (
          groupedParts.map((grp) => {
            const isSearching = partSearch.trim().length > 0;
            const isOpen = isSearching || Boolean(expandedGroups[grp.id]);
            const grpVisibleCount = grp.items.filter((i) => isPartVisible(i)).length;
            return (
              <div key={grp.id}>
                <div className="flex items-center justify-between gap-1 bg-[var(--bg-subtle)]/70 px-2.5 py-1.5">
                  <button
                    type="button"
                    onClick={() => onToggleExpandGroup(grp.id, !isOpen)}
                    aria-expanded={isOpen}
                    className="flex min-w-0 flex-1 items-center gap-1.5 text-left font-semibold text-[var(--text-primary)] focus-visible:outline-none"
                  >
                    {isOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
                    )}
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: grp.hex }}
                      aria-hidden="true"
                    />
                    <span className="truncate">{grp.label}</span>
                  </button>

                  <span className="tabular-nums shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
                    {grpVisibleCount}/{grp.items.length}
                  </span>

                  <button
                    type="button"
                    onClick={() => onToggleGroupHidden(grp.items)}
                    aria-label={
                      grpVisibleCount > 0
                        ? `Sembunyikan grup ${grp.label}`
                        : `Tampilkan grup ${grp.label}`
                    }
                    title={grpVisibleCount > 0 ? "Sembunyikan grup" : "Tampilkan grup"}
                    className="btn-press rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                  >
                    {grpVisibleCount > 0 ? (
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <EyeOff className="h-3.5 w-3.5 opacity-55" aria-hidden="true" />
                    )}
                  </button>
                </div>

                {isOpen && (
                  <div className="divide-y divide-[var(--border-subtle)]">
                    {grp.items.map((part) => {
                      const visibleNow = isPartVisible(part);
                      const isIsolated = isolatedPartKey === part.partKey;
                      const isSelected = selectedPartKey === part.partKey;
                      return (
                        <div
                          key={part.partKey}
                          className={`flex items-center justify-between gap-1.5 px-2.5 py-1.5 ${
                            isIsolated
                              ? "bg-sky-50 dark:bg-sky-950/40"
                              : isSelected
                                ? "bg-[var(--bg-elevated)]"
                                : "hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => onSelectPart(part.partKey)}
                            title={`${part.label} (${sideLong(part.side)}) — klik untuk sorot`}
                            className={`flex min-w-0 flex-1 items-center gap-1.5 text-left focus-visible:outline-none ${
                              visibleNow
                                ? "text-[var(--text-primary)]"
                                : "text-[var(--text-muted)] line-through opacity-60"
                            }`}
                          >
                            <span className="truncate text-[11px]">{part.label}</span>
                            <span className="shrink-0 rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-1 text-[9px] text-[var(--text-secondary)]">
                              {sideShort(part.side)}
                            </span>
                          </button>

                          <div className="flex shrink-0 items-center gap-0.5">
                            <button
                              type="button"
                              onClick={() => onIsolatePart(part.partKey)}
                              aria-label={
                                isIsolated
                                  ? `Keluar isolasi ${part.label}`
                                  : `Lihat ${part.label} saja`
                              }
                              title={isIsolated ? "Tampilkan semua kembali" : "Lihat bagian ini saja"}
                              className={`btn-press rounded p-1 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-500 ${
                                isIsolated
                                  ? "bg-[#0284c7] text-white"
                                  : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-sky-600 dark:hover:text-sky-400"
                              }`}
                            >
                              <Crosshair className="h-3 w-3" aria-hidden="true" />
                            </button>

                            <button
                              type="button"
                              onClick={() => onTogglePartHidden(part.partKey)}
                              aria-label={
                                visibleNow
                                  ? `Sembunyikan ${part.label}`
                                  : `Tampilkan ${part.label}`
                              }
                              title={visibleNow ? "Sembunyikan bagian" : "Tampilkan bagian"}
                              className="btn-press rounded p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-500"
                            >
                              {visibleNow ? (
                                <Eye className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <EyeOff className="h-3 w-3 opacity-55" aria-hidden="true" />
                              )}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

export interface Abc2Measurement {
  a_cm: number;
  b_cm: number;
  c_cm: number;
  volume_abc2_ml: number;
  z_max_index: number;
  effective_slices: number;
  a_line: [number, number][];
  b_line: [number, number][];
}

export interface MidlineShiftMeasurement {
  shift_mm: number;
  direction: "kiri" | "kanan" | "simetris";
  z_index: number;
  ideal_x: number;
  shifted_x: number;
  y_min: number;
  y_max: number;
}

export interface ClinicalMeasurements {
  volume_voxel_ml: number;
  subtype_volumes_ml: Record<string, number>;
  abc2: Abc2Measurement;
  discrepancy_pct: number;
  max_thickness_mm: number;
  midline_shift: MidlineShiftMeasurement;
  has_ivh: boolean;
  location_compartment: "supratentorial" | "infratentorial";
  dominant_subtype: string;
}

export interface IchScoreComponents {
  gcs_points: number;
  volume_points: number;
  ivh_points: number;
  infratentorial_points: number;
  age_points: number;
}

export interface IchScoreResult {
  total_score: number;
  gcs: number;
  age: number;
  volume_ml: number;
  has_ivh: boolean;
  is_infratentorial: boolean;
  components: IchScoreComponents;
  mortality_30d_pct: number;
  mortality_note: string;
}

export interface ChecklistItem {
  id: string;
  title: string;
  status: "triggered" | "not_triggered" | "warning";
  measured_text: string;
  threshold_text: string;
  source: string;
  verification_note: string;
}

export interface VerificationMismatch {
  field: string;
  found_text: string;
  found_value: number;
  expected_value: number | number[];
  reason: string;
}

export interface VerificationResult {
  passed: boolean;
  checked_count: number;
  mismatches: VerificationMismatch[];
  missing_fields: string[];
  canonical_numbers: Record<string, unknown>;
}

export interface NarrativeAttempt {
  attempt: number;
  engine: string;
  accepted: boolean;
  draft_text: string;
  verification: VerificationResult;
}

export interface NarrativeResult {
  final_text: string;
  engine_used: string;
  verified: boolean;
  attempts_count: number;
  attempts: NarrativeAttempt[];
  verification: VerificationResult;
}

export interface ClinicalBundle {
  patient_ref: string;
  decision: string;
  location_override: "auto" | "supratentorial" | "infratentorial";
  ich_score: IchScoreResult;
  guidelines: ChecklistItem[];
  narrative: NarrativeResult;
}

export interface MeshManifest {
  meshes: Record<string, { filename: string; vertices: number; faces: number }>;
  center_three_mm: [number, number, number];
  bounds_min_mm: [number, number, number];
  bounds_max_mm: [number, number, number];
  brain_bounds_min_mm?: [number, number, number];
  brain_bounds_max_mm?: [number, number, number];
}

export interface ScanAnalysis {
  scan_id: string;
  filename: string;
  source_format: string;
  timestamp: string;
  processing_ms: number;
  disclaimer: string;
  segmentation_mode: string;
  uncertainty_voxels: number;
  volume_shape_zyx: [number, number, number];
  spacing_zyx_mm: [number, number, number];
  mesh_manifest: MeshManifest;
  measurements: ClinicalMeasurements;
  clinical: ClinicalBundle;
}

export interface GatekeeperRejection {
  accepted: false;
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface VolumePack {
  shape: [number, number, number]; // [Z, Y, X]
  spacing: [number, number, number]; // [sz, sy, sx]
  hu: Int16Array;
  mask: Uint8Array;
  uncertainty: Uint8Array;
}

export interface BhsdCaseItem {
  patient_id: string;
  label: string;
  subtitle?: string;
}

export type ClipAxis = "axial" | "coronal" | "sagittal";
export type WindowPresetKey = "brain" | "subdural" | "bone";

export function fmtId(n: number, decimals = 1): string {
  return n.toFixed(decimals).replace(".", ",");
}

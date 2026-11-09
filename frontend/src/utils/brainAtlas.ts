import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";

export type BrainColorMode = "anatomical" | "lobes";
export type HemisphereMode = "both" | "left" | "right";
export type AtlasGroupId =
  | "frontal"
  | "parietal"
  | "temporal"
  | "occipital"
  | "limbic_other"
  | "cerebellum"
  | "brainstem"
  | "deep"
  | "arteries"
  | "veins";

export interface LayerStyle {
  label: string;
  color: number;
  hex: string;
  opacity: number;
  isShell?: boolean;
  emissive?: number;
  emissiveIntensity?: number;
  fresnelEdge?: number;
}

export interface AtlasExtras {
  bx_id?: number;
  bx_cat?: string;
  bx_label?: string;
  bx_side?: string;
  bx_region?: string;
  bx_core?: number | boolean;
}

export interface AtlasPart {
  partKey: string;
  groupId: AtlasGroupId;
  cat: string;
  side: string;
  region: string;
  label: string;
}

export interface AtlasMeshEntry extends AtlasPart {
  mesh: THREE.Mesh;
  depthMesh: THREE.Mesh;
  solidMat: THREE.MeshPhysicalMaterial;
  solidGeo: THREE.BufferGeometry;
  wireGeo: THREE.BufferGeometry | null;
}

export interface FresnelUniforms {
  uEdgeStrength: { value: number };
  uRimColor: { value: THREE.Color };
  uRimGain: { value: number };
}

export const ATLAS_GROUPS: Array<{ id: AtlasGroupId; label: string; hex: string }> = [
  { id: "frontal", label: "Lobus Frontal", hex: "#d97398" },
  { id: "parietal", label: "Lobus Parietal", hex: "#74be86" },
  { id: "temporal", label: "Lobus Temporal", hex: "#4fb3d4" },
  { id: "occipital", label: "Lobus Oksipital", hex: "#8b7ad6" },
  { id: "limbic_other", label: "Limbik, Insula & Korteks", hex: "#e09f67" },
  { id: "cerebellum", label: "Serebelum", hex: "#b55d52" },
  { id: "brainstem", label: "Batang Otak", hex: "#5b84c4" },
  { id: "deep", label: "Struktur Dalam", hex: "#c8a892" },
  { id: "arteries", label: "Arteri Serebri", hex: "#dc2626" },
  { id: "veins", label: "Sinus & Vena Dura", hex: "#2563eb" },
];

export const GROUP_RANK = Object.fromEntries(ATLAS_GROUPS.map((g, idx) => [g.id, idx])) as Record<
  AtlasGroupId,
  number
>;

export const LAYER_STYLES: Record<string, LayerStyle> = {
  skull: {
    label: "Tengkorak CT",
    color: 0xe2e8f0,
    hex: "#94a3b8",
    opacity: 0.14,
    isShell: true,
    fresnelEdge: 0.42,
  },
  brain: {
    label: "Korteks CT",
    color: 0xd8dee9,
    hex: "#cbd5e1",
    opacity: 0.18,
    isShell: true,
    emissive: 0x1e293b,
    emissiveIntensity: 0.08,
    fresnelEdge: 0.22,
  },
  ventricles: {
    label: "Ventrikel CT",
    color: 0x38bdf8,
    hex: "#38bdf8",
    opacity: 0.62,
    emissive: 0x0369a1,
    emissiveIntensity: 0.24,
  },
  iph: {
    label: "IPH",
    color: 0xef4444,
    hex: "#ef4444",
    opacity: 1.0,
    emissive: 0x991b1b,
    emissiveIntensity: 0.35,
  },
  edh: {
    label: "EDH",
    color: 0xf97316,
    hex: "#f97316",
    opacity: 1.0,
    emissive: 0x7c2d12,
    emissiveIntensity: 0.3,
  },
  sdh: {
    label: "SDH",
    color: 0xec4899,
    hex: "#ec4899",
    opacity: 1.0,
    emissive: 0x831843,
    emissiveIntensity: 0.3,
  },
  ivh: {
    label: "IVH",
    color: 0x0ea5e9,
    hex: "#0ea5e9",
    opacity: 1.0,
    emissive: 0x0c4a6e,
    emissiveIntensity: 0.3,
  },
  uncertainty: {
    label: "Batas Tidak Pasti",
    color: 0xfacc15,
    hex: "#facc15",
    opacity: 0.28,
    isShell: true,
    emissive: 0xeab308,
    emissiveIntensity: 0.45,
  },
};

export const LOBE_COLORS: Record<string, number> = {
  "Frontal lobe": 0xd97398,
  "Parietal lobe": 0x74be86,
  "Temporal lobe": 0x4fb3d4,
  "Occipital lobe": 0x8b7ad6,
  "Limbic lobe": 0xe09f67,
  Insula: 0xd99b82,
  Telencephalon: 0xd69b7c,
};

export const ATLAS_BRAIN_CATS = new Set([
  "cortex",
  "cerebellum",
  "brainstem",
  "deep_grey",
  "diencephalon",
  "white_matter",
]);

export const ATLAS_VESSEL_CATS = new Set(["arteries", "veins_sinuses"]);

export function classifyAtlasGroup(cat: string, region: string): AtlasGroupId {
  if (cat === "arteries") return "arteries";
  if (cat === "veins_sinuses") return "veins";
  if (cat === "cerebellum") return "cerebellum";
  if (cat === "brainstem") return "brainstem";
  if (cat === "deep_grey" || cat === "diencephalon" || cat === "white_matter") return "deep";
  if (region === "Frontal lobe") return "frontal";
  if (region === "Parietal lobe") return "parietal";
  if (region === "Temporal lobe") return "temporal";
  if (region === "Occipital lobe") return "occipital";
  return "limbic_other";
}

export function sideShort(side: string): string {
  if (side === "left") return "Ki";
  if (side === "right") return "Ka";
  return "Tgh";
}

export function sideLong(side: string): string {
  if (side === "left") return "Kiri";
  if (side === "right") return "Kanan";
  return "Tengah";
}

export function sideRank(side: string): number {
  if (side === "left") return 0;
  if (side === "median") return 1;
  return 2;
}

let cachedAtlasPromise: Promise<GLTF> | null = null;
export function loadAtlasBrainOnce(): Promise<GLTF> {
  if (!cachedAtlasPromise) {
    const draco = new DRACOLoader();
    draco.setDecoderPath("/assets/draco/");
    const loader = new GLTFLoader();
    loader.setDRACOLoader(draco);
    cachedAtlasPromise = loader.loadAsync("/assets/atlas/brain.glb");
  }
  return cachedAtlasPromise;
}

export function getAtlasExtras(obj: THREE.Object3D): AtlasExtras {
  if (obj.userData && obj.userData.bx_cat != null) return obj.userData as AtlasExtras;
  if (obj.parent?.userData && obj.parent.userData.bx_cat != null) {
    return obj.parent.userData as AtlasExtras;
  }
  return {};
}

export function resolveAtlasAppearance(
  cat: string,
  region: string,
  mode: BrainColorMode
): { color: number; emissive: number; emissiveIntensity: number; roughness: number; clearcoat: number } {
  if (cat === "arteries") {
    return { color: 0xdc2626, emissive: 0x450a0a, emissiveIntensity: 0.16, roughness: 0.24, clearcoat: 0.65 };
  }
  if (cat === "veins_sinuses") {
    return { color: 0x2563eb, emissive: 0x0c1e4a, emissiveIntensity: 0.18, roughness: 0.26, clearcoat: 0.6 };
  }
  if (mode === "lobes") {
    if (cat === "cortex") {
      const col = LOBE_COLORS[region] ?? 0xd69b7c;
      return { color: col, emissive: col, emissiveIntensity: 0.08, roughness: 0.34, clearcoat: 0.55 };
    }
    if (cat === "cerebellum") {
      return { color: 0xa0598c, emissive: 0x3b1830, emissiveIntensity: 0.1, roughness: 0.38, clearcoat: 0.35 };
    }
    if (cat === "brainstem") {
      return { color: 0x5b84c4, emissive: 0x172554, emissiveIntensity: 0.1, roughness: 0.34, clearcoat: 0.35 };
    }
  }
  // Mode Anatomis
  if (cat === "cortex") {
    return { color: 0xe39b82, emissive: 0x3b1510, emissiveIntensity: 0.12, roughness: 0.28, clearcoat: 0.72 };
  }
  if (cat === "cerebellum") {
    return { color: 0xb55d52, emissive: 0x33110e, emissiveIntensity: 0.12, roughness: 0.36, clearcoat: 0.38 };
  }
  if (cat === "brainstem") {
    return { color: 0xd5a48a, emissive: 0x2e1b12, emissiveIntensity: 0.08, roughness: 0.34, clearcoat: 0.32 };
  }
  return { color: 0xd8c2b2, emissive: 0x241c18, emissiveIntensity: 0.06, roughness: 0.42, clearcoat: 0.25 };
}

export function applyFresnelGlassShader(
  mat: THREE.MeshPhysicalMaterial,
  edgeStrength: number,
  rimColorHex: number,
  rimGain: number,
  cacheKey: string
) {
  const uniforms: FresnelUniforms = {
    uEdgeStrength: { value: edgeStrength },
    uRimColor: { value: new THREE.Color(rimColorHex) },
    uRimGain: { value: rimGain },
  };
  mat.userData.fresnelUniforms = uniforms;
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uEdgeStrength = uniforms.uEdgeStrength;
    shader.uniforms.uRimColor = uniforms.uRimColor;
    shader.uniforms.uRimGain = uniforms.uRimGain;
    shader.fragmentShader =
      "uniform float uEdgeStrength;\nuniform vec3 uRimColor;\nuniform float uRimGain;\n" +
      shader.fragmentShader.replace(
        "#include <opaque_fragment>",
        `
        vec3 fViewDir = normalize(vViewPosition);
        float fRim = pow(1.0 - clamp(abs(dot(normalize(normal), fViewDir)), 0.0, 1.0), 2.0);
        diffuseColor.a = clamp(diffuseColor.a * 0.26 + fRim * uEdgeStrength, 0.03, 0.50);
        outgoingLight += uRimColor * fRim * uRimGain;
        #include <opaque_fragment>
        `
      );
  };
}

export function buildCappedWireGeometry(geo: THREE.BufferGeometry, maxTris = 2500): THREE.BufferGeometry {
  const pos = geo.attributes.position;
  if (!pos) return geo;

  const srcIndex = geo.index;
  const triCount = srcIndex ? Math.floor(srcIndex.count / 3) : Math.floor(pos.count / 3);
  if (triCount <= maxTris) return geo;

  const outCount = maxTris * 3;
  const out = pos.count > 65535 ? new Uint32Array(outCount) : new Uint16Array(outCount);
  const step = triCount / maxTris;

  if (srcIndex) {
    const src = srcIndex.array;
    for (let i = 0; i < maxTris; i++) {
      const t = Math.floor(i * step) * 3;
      const o = i * 3;
      out[o] = src[t];
      out[o + 1] = src[t + 1];
      out[o + 2] = src[t + 2];
    }
  } else {
    for (let i = 0; i < maxTris; i++) {
      const t = Math.floor(i * step) * 3;
      const o = i * 3;
      out[o] = t;
      out[o + 1] = t + 1;
      out[o + 2] = t + 2;
    }
  }

  const wireGeo = new THREE.BufferGeometry();
  // Bagi buffer position yang sudah ada agar tidak menduplikasi memori vertex GPU
  wireGeo.setAttribute("position", pos);
  wireGeo.setIndex(new THREE.BufferAttribute(out, 1));
  return wireGeo;
}

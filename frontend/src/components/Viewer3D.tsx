import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Muxer, ArrayBufferTarget } from "mp4-muxer";
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  EyeOff,
  Grid,
  Link2,
  ListTree,
  RotateCw,
  Scissors,
  X,
} from "lucide-react";
import type { ClipAxis, ScanAnalysis } from "../types/hematom";
import {
  ATLAS_BRAIN_CATS,
  ATLAS_GROUPS,
  ATLAS_VESSEL_CATS,
  GROUP_RANK,
  LAYER_STYLES,
  applyFresnelGlassShader,
  buildCappedWireGeometry,
  classifyAtlasGroup,
  getAtlasExtras,
  loadAtlasBrainOnce,
  resolveAtlasAppearance,
  sideLong,
  sideRank,
  type AtlasGroupId,
  type AtlasMeshEntry,
  type AtlasPart,
  type BrainColorMode,
  type FresnelUniforms,
  type HemisphereMode,
} from "../utils/brainAtlas";
import { BrainPartsDrawer } from "./BrainPartsDrawer";

export interface Viewer3DHandle {
  captureSnapshotDataUrl: () => string | null;
  record360VideoMp4: () => Promise<{ blob: Blob; elapsedMs: number; method: string }>;
}

interface Props {
  analysis: ScanAnalysis | null;
  theme: "dark" | "light";
  sync2D: boolean;
  onToggleSync2D: () => void;
  sliceFractions: { axial: number; coronal: number; sagittal: number };
  onClipFractionChange: (axis: ClipAxis, fraction: number) => void;
}

export const Viewer3D = forwardRef<Viewer3DHandle, Props>(function Viewer3D(
  { analysis, theme, sync2D, onToggleSync2D, sliceFractions, onClipFractionChange },
  ref
) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  const hemiLightRef = useRef<THREE.HemisphereLight | null>(null);
  const keyLightRef = useRef<THREE.DirectionalLight | null>(null);
  const rimLightRef = useRef<THREE.DirectionalLight | null>(null);
  const fillLightRef = useRef<THREE.DirectionalLight | null>(null);
  const themeRef = useRef<"dark" | "light">(theme);
  themeRef.current = theme;

  const layerGroupsRef = useRef<Record<string, THREE.Group>>({});
  const atlasPivotRef = useRef<THREE.Group | null>(null);
  const atlasEntriesRef = useRef<AtlasMeshEntry[]>([]);
  const depthPrepassMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const wireMatPoolRef = useRef<Map<string, THREE.MeshBasicMaterial>>(new Map());
  const stencilObjsRef = useRef<THREE.Object3D[]>([]);
  const clipPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e6));
  const modelRadiusRef = useRef<number>(210);
  const boundsRef = useRef<{ min: [number, number, number]; max: [number, number, number] }>({
    min: [-90, -70, -90],
    max: [90, 70, 90],
  });

  const hitTargetsRef = useRef<
    Array<{ mesh: THREE.Mesh; name: string; labelText: string; hex: string; baseEmissive: number }>
  >([]);
  const hoveredMeshRef = useRef<THREE.Mesh | null>(null);
  const raycasterRef = useRef<THREE.Raycaster>(new THREE.Raycaster());
  const mouseVecRef = useRef<THREE.Vector2>(new THREE.Vector2());
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);
  const lastRaycastMsRef = useRef<number>(0);
  const needsRenderRef = useRef<boolean>(true);
  const autoRotateRef = useRef<boolean>(false);
  const wireframeRef = useRef<boolean>(false);

  const [clipAxis, setClipAxis] = useState<ClipAxis>("axial");
  const [clipFraction, setClipFraction] = useState<number>(1.0);
  const [wireframe, setWireframe] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  wireframeRef.current = wireframe;
  autoRotateRef.current = autoRotate;
  const [brainColorMode, setBrainColorMode] = useState<BrainColorMode>("anatomical");
  const [hemisphereMode, setHemisphereMode] = useState<HemisphereMode>("both");
  const [cortexOpacity, setCortexOpacity] = useState<number>(0.62);
  const [showAtlasBrain, setShowAtlasBrain] = useState(true);
  const [showAtlasVessels, setShowAtlasVessels] = useState(true);
  const [atlasReady, setAtlasReady] = useState(false);

  // Katalog bagian otak individual (hide/show & lihat satu-persatu)
  const [atlasParts, setAtlasParts] = useState<AtlasPart[]>([]);
  const [partsDrawerOpen, setPartsDrawerOpen] = useState(false);
  const [hiddenPartKeys, setHiddenPartKeys] = useState<Set<string>>(() => new Set());
  const [isolatedPartKey, setIsolatedPartKey] = useState<string | null>(null);
  const [selectedPartKey, setSelectedPartKey] = useState<string | null>(null);
  const [partSearch, setPartSearch] = useState("");
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({ frontal: true });

  const [hoverInfo, setHoverInfo] = useState<{ label: string; color: string; x: number; y: number } | null>(null);
  const [visibleLayers, setVisibleLayers] = useState<Record<string, boolean>>({
    skull: true,
    brain: false,
    ventricles: true,
    iph: true,
    edh: true,
    sdh: true,
    ivh: true,
    uncertainty: true,
  });
  const [loadedLayerNames, setLoadedLayerNames] = useState<string[]>([]);

  // Inisialisasi Scene Three.js + pencahayaan studio medis
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const isLight = themeRef.current === "light";
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(isLight ? 0xeef2f7 : 0x07090d);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      40,
      Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1),
      0.5,
      2500
    );
    camera.position.set(155, 55, -185);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      stencil: true,
      preserveDrawingBuffer: true,
    });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.localClippingEnabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = isLight ? 1.04 : 1.15;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 40;
    controls.maxDistance = 800;
    controls.addEventListener("change", () => {
      needsRenderRef.current = true;
    });
    controlsRef.current = controls;

    // 4-light medical studio rig
    const hemi = new THREE.HemisphereLight(0xf1f5f9, isLight ? 0xcbd5e1 : 0x0f172a, isLight ? 1.15 : 1.05);
    scene.add(hemi);
    hemiLightRef.current = hemi;

    const keyLight = new THREE.DirectionalLight(0xfff7ed, isLight ? 1.18 : 1.35);
    keyLight.position.set(170, 220, -190);
    scene.add(keyLight);
    keyLightRef.current = keyLight;

    const rimLight = new THREE.DirectionalLight(isLight ? 0x64748b : 0x93c5fd, isLight ? 0.45 : 0.72);
    rimLight.position.set(-180, 90, 170);
    scene.add(rimLight);
    rimLightRef.current = rimLight;

    const fillLight = new THREE.DirectionalLight(0xcbd5e1, isLight ? 0.52 : 0.42);
    fillLight.position.set(0, -180, -90);
    scene.add(fillLight);
    fillLightRef.current = fillLight;

    depthPrepassMatRef.current = new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: true,
      transparent: true,
      blending: THREE.NoBlending,
      side: THREE.DoubleSide,
      forceSinglePass: true,
      clippingPlanes: [clipPlaneRef.current],
    });

    const handleResize = () => {
      if (!container || !cameraRef.current || !rendererRef.current) return;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
      needsRenderRef.current = true;
    };

    const obs = new ResizeObserver(handleResize);
    obs.observe(container);

    const onMouseMove = (e: MouseEvent) => {
      if (!cameraRef.current || !rendererRef.current) return;
      if (e.buttons !== 0) return; // Jangan raycast berat saat pengguna menyeret/memutar kamera
      const now = performance.now();
      if (now - lastRaycastMsRef.current < 65) return;
      lastRaycastMsRef.current = now;

      const rect = renderer.domElement.getBoundingClientRect();
      mouseVecRef.current.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouseVecRef.current.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycasterRef.current.setFromCamera(mouseVecRef.current, camera);

      const ctVisible = hitTargetsRef.current
        .filter((t) => layerGroupsRef.current[t.name]?.visible ?? true)
        .map((t) => t.mesh);
      const ctHits = ctVisible.length ? raycasterRef.current.intersectObjects(ctVisible, false) : [];

      let hitObj: THREE.Mesh | null = null;
      let hitLabel = "";
      let hitHex = "#38bdf8";

      if (ctHits.length > 0) {
        const matched = hitTargetsRef.current.find((t) => t.mesh === ctHits[0].object);
        if (matched) {
          hitObj = matched.mesh;
          hitLabel = matched.labelText;
          hitHex = matched.hex;
        }
      } else if (atlasPivotRef.current && !wireframeRef.current) {
        const atlasMeshes = atlasEntriesRef.current.filter((en) => en.mesh.visible).map((en) => en.mesh);
        const atlasHits = atlasMeshes.length ? raycasterRef.current.intersectObjects(atlasMeshes, false) : [];
        if (atlasHits.length > 0) {
          const entry = atlasEntriesRef.current.find((en) => en.mesh === atlasHits[0].object);
          if (entry) {
            const sideText = entry.side === "left" ? " (Kiri)" : entry.side === "right" ? " (Kanan)" : "";
            hitLabel = entry.region ? `${entry.label} · ${entry.region}${sideText}` : `${entry.label}${sideText}`;
            hitHex =
              entry.cat === "arteries"
                ? "#ef4444"
                : entry.cat === "veins_sinuses"
                  ? "#3b82f6"
                  : "#e39b82";
          }
        }
      }

      if (hoveredMeshRef.current && hoveredMeshRef.current !== hitObj) {
        const prevTarget = hitTargetsRef.current.find((t) => t.mesh === hoveredMeshRef.current);
        const prevMat = hoveredMeshRef.current.material as THREE.MeshPhysicalMaterial;
        if (prevMat && prevTarget && "emissiveIntensity" in prevMat) {
          prevMat.emissiveIntensity = prevTarget.baseEmissive;
        }
        hoveredMeshRef.current = null;
        needsRenderRef.current = true;
      }

      if (hitObj) {
        hoveredMeshRef.current = hitObj;
        const prevTarget = hitTargetsRef.current.find((t) => t.mesh === hitObj);
        const mat = hitObj.material as THREE.MeshPhysicalMaterial;
        if (mat && prevTarget && "emissiveIntensity" in mat) {
          mat.emissiveIntensity = prevTarget.baseEmissive + 0.38;
        }
        needsRenderRef.current = true;
      }

      if (hitLabel) {
        setHoverInfo({
          label: hitLabel,
          color: hitHex,
          x: Math.min(rect.width - 180, e.clientX - rect.left + 12),
          y: Math.max(8, e.clientY - rect.top - 12),
        });
      } else {
        setHoverInfo(null);
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!pointerDownPosRef.current || !cameraRef.current || !rendererRef.current) return;
      const dx = e.clientX - pointerDownPosRef.current.x;
      const dy = e.clientY - pointerDownPosRef.current.y;
      pointerDownPosRef.current = null;
      if (Math.hypot(dx, dy) > 5) return; // Abaikan jika pengguna sedang menggeser/orbit kamera

      const rect = renderer.domElement.getBoundingClientRect();
      mouseVecRef.current.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouseVecRef.current.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycasterRef.current.setFromCamera(mouseVecRef.current, camera);

      const atlasMeshes = atlasEntriesRef.current.filter((en) => en.mesh.visible).map((en) => en.mesh);
      const atlasHits = atlasMeshes.length ? raycasterRef.current.intersectObjects(atlasMeshes, false) : [];
      if (atlasHits.length > 0) {
        const entry = atlasEntriesRef.current.find((en) => en.mesh === atlasHits[0].object);
        if (entry) {
          setSelectedPartKey(entry.partKey);
          return;
        }
      }
      setSelectedPartKey(null);
    };

    const onMouseLeave = () => {
      if (hoveredMeshRef.current) {
        const prevTarget = hitTargetsRef.current.find((t) => t.mesh === hoveredMeshRef.current);
        const prevMat = hoveredMeshRef.current.material as THREE.MeshPhysicalMaterial;
        if (prevMat && prevTarget && "emissiveIntensity" in prevMat) {
          prevMat.emissiveIntensity = prevTarget.baseEmissive;
        }
        hoveredMeshRef.current = null;
        needsRenderRef.current = true;
      }
      setHoverInfo(null);
    };

    renderer.domElement.addEventListener("mousemove", onMouseMove);
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);
    renderer.domElement.addEventListener("mouseleave", onMouseLeave);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const moved = controls.update();
      if (moved || autoRotateRef.current || needsRenderRef.current) {
        needsRenderRef.current = false;
        renderer.render(scene, camera);
      }
    };
    needsRenderRef.current = true;
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      obs.disconnect();
      renderer.domElement.removeEventListener("mousemove", onMouseMove);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("mouseleave", onMouseLeave);
      wireMatPoolRef.current.forEach((m) => m.dispose());
      wireMatPoolRef.current.clear();
      depthPrepassMatRef.current?.dispose();
      depthPrepassMatRef.current = null;
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [analysis?.scan_id]);

  const getPooledWireMat = (colorHex: number, opacity: number, transparent: boolean) => {
    const key = `${colorHex}_${transparent ? 1 : 0}_${Math.round(opacity * 100)}`;
    let mat = wireMatPoolRef.current.get(key);
    if (!mat) {
      mat = new THREE.MeshBasicMaterial({
        color: colorHex,
        wireframe: true,
        transparent,
        opacity,
        depthWrite: !transparent,
        clippingPlanes: [clipPlaneRef.current],
      });
      wireMatPoolRef.current.set(key, mat);
    }
    return mat;
  };

  // Sinkronisasi Mode Terang / Gelap pada scene 3D, pencahayaan studio & kontras tengkorak
  useEffect(() => {
    const isLight = theme === "light";
    if (sceneRef.current) {
      sceneRef.current.background = new THREE.Color(isLight ? 0xeef2f7 : 0x07090d);
    }
    if (rendererRef.current) {
      rendererRef.current.toneMappingExposure = isLight ? 1.04 : 1.15;
    }
    if (hemiLightRef.current) {
      hemiLightRef.current.groundColor.setHex(isLight ? 0xcbd5e1 : 0x0f172a);
      hemiLightRef.current.intensity = isLight ? 1.15 : 1.05;
    }
    if (keyLightRef.current) {
      keyLightRef.current.intensity = isLight ? 1.18 : 1.35;
    }
    if (rimLightRef.current) {
      rimLightRef.current.color.setHex(isLight ? 0x64748b : 0x93c5fd);
      rimLightRef.current.intensity = isLight ? 0.45 : 0.72;
    }
    if (fillLightRef.current) {
      fillLightRef.current.intensity = isLight ? 0.52 : 0.42;
    }

    (["skull", "brain"] as const).forEach((shellName) => {
      const grp = layerGroupsRef.current[shellName];
      if (!grp) return;
      grp.traverse((child) => {
        if (!(child as THREE.Mesh).isMesh) return;
        const mesh = child as THREE.Mesh;
        const mat = mesh.userData.solidMat as THREE.MeshPhysicalMaterial | undefined;
        if (!mat) return;
        const nextHex =
          shellName === "skull"
            ? isLight
              ? 0x475569
              : 0xe2e8f0
            : isLight
              ? 0x64748b
              : 0xd8dee9;
        mat.color.setHex(nextHex);
        mat.opacity = shellName === "skull" ? (isLight ? 0.22 : 0.14) : isLight ? 0.20 : 0.18;
        const fu = mat.userData.fresnelUniforms as FresnelUniforms | undefined;
        if (fu) {
          fu.uRimColor.value.setHex(
            shellName === "skull" ? (isLight ? 0x334155 : 0x334761) : isLight ? 0x475569 : 0x334761
          );
          fu.uRimGain.value =
            shellName === "skull" ? (isLight ? 0.28 : 0.42) : isLight ? 0.22 : 0.42;
        }
        mat.needsUpdate = true;
        if (wireframeRef.current) {
          mesh.material = getPooledWireMat(nextHex, 0.3, true);
        }
      });
    });
    needsRenderRef.current = true;
  }, [theme, loadedLayerNames]);

  // Sinkronisasi autoRotate & mode wireframe ringan (unlit + pixel ratio 1x)
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
      controlsRef.current.autoRotateSpeed = 1.6;
    }
    needsRenderRef.current = true;
  }, [autoRotate]);

  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.setPixelRatio(wireframe ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    }
    Object.values(layerGroupsRef.current).forEach((group) => {
      group.traverse((obj) => {
        if (!(obj as THREE.Mesh).isMesh) return;
        const mesh = obj as THREE.Mesh;
        const solidMat = mesh.userData.solidMat as THREE.MeshPhysicalMaterial | undefined;
        if (!solidMat) return; // Lewati mesh bantu stencil cap
        if (wireframe) {
          const isShell = Boolean(mesh.userData.isShell);
          mesh.material = getPooledWireMat(solidMat.color.getHex(), isShell ? 0.3 : 1.0, isShell);
        } else {
          mesh.material = solidMat;
        }
      });
    });
    needsRenderRef.current = true;
  }, [wireframe, loadedLayerNames]);

  // Sinkronisasi visibilitas, mode warna, isolasi, sorotan & wireframe per bagian otak
  useEffect(() => {
    atlasEntriesRef.current.forEach((en) => {
      const isBrainPart = ATLAS_BRAIN_CATS.has(en.cat);
      const isVessel = ATLAS_VESSEL_CATS.has(en.cat);
      const sideAllowed =
        hemisphereMode === "both" ||
        en.side === "median" ||
        en.side === hemisphereMode;

      const isIsolated = isolatedPartKey !== null;
      const visible = isIsolated
        ? en.partKey === isolatedPartKey
        : sideAllowed &&
          ((isBrainPart && showAtlasBrain) || (isVessel && showAtlasVessels)) &&
          !hiddenPartKeys.has(en.partKey);

      en.mesh.visible = visible;

      const mat = en.solidMat;
      const app = resolveAtlasAppearance(en.cat, en.region, brainColorMode);
      const isSelected = selectedPartKey === en.partKey;
      mat.color.setHex(app.color);
      mat.emissive.setHex(isSelected ? 0x38bdf8 : app.emissive);
      mat.emissiveIntensity = isSelected
        ? Math.max(app.emissiveIntensity, 0.14) + 0.32
        : app.emissiveIntensity;
      mat.roughness = app.roughness;
      mat.clearcoat = app.clearcoat;
      mat.depthFunc = THREE.LessEqualDepth;

      if (isIsolated && en.partKey === isolatedPartKey) {
        mat.opacity = 1.0;
        mat.transparent = false;
        mat.depthWrite = true;
        en.depthMesh.visible = false;
        en.mesh.renderOrder = 6;
      } else if (en.cat === "cortex" || en.cat === "cerebellum") {
        const op = cortexOpacity;
        const isTranslucent = op < 0.98;
        mat.opacity = op;
        mat.transparent = isTranslucent;
        mat.depthWrite = !isTranslucent;
        mat.depthFunc = isTranslucent ? THREE.EqualDepth : THREE.LessEqualDepth;
        en.depthMesh.visible = !wireframe && visible && isTranslucent;
        en.mesh.renderOrder = isTranslucent ? 11 : 4;
      } else if (isVessel) {
        mat.opacity = 0.95;
        mat.transparent = false;
        mat.depthWrite = true;
        en.depthMesh.visible = false;
        en.mesh.renderOrder = 6;
      } else {
        const op = Math.min(1.0, Math.max(0.75, cortexOpacity + 0.15));
        const isTranslucent = op < 0.98;
        mat.opacity = op;
        mat.transparent = isTranslucent;
        mat.depthWrite = !isTranslucent;
        mat.depthFunc = isTranslucent ? THREE.EqualDepth : THREE.LessEqualDepth;
        en.depthMesh.visible = !wireframe && visible && isTranslucent;
        en.mesh.renderOrder = isTranslucent ? 11 : 5;
      }
      mat.needsUpdate = true;

      if (wireframe) {
        en.depthMesh.visible = false;
        if (!en.wireGeo) {
          en.wireGeo = buildCappedWireGeometry(en.solidGeo, 2500);
        }
        if (en.mesh.geometry !== en.wireGeo) {
          en.mesh.geometry = en.wireGeo;
        }
        en.mesh.material = getPooledWireMat(isSelected ? 0x38bdf8 : app.color, 1.0, false);
        en.mesh.renderOrder = 6;
      } else {
        if (en.mesh.geometry !== en.solidGeo) {
          en.mesh.geometry = en.solidGeo;
        }
        if (en.mesh.material !== mat) {
          en.mesh.material = mat;
        }
      }
    });
    if (atlasPivotRef.current) atlasPivotRef.current.visible = true;
    needsRenderRef.current = true;
  }, [
    brainColorMode,
    hemisphereMode,
    cortexOpacity,
    showAtlasBrain,
    showAtlasVessels,
    atlasReady,
    hiddenPartKeys,
    isolatedPartKey,
    selectedPartKey,
    wireframe,
  ]);

  // Update bidang potong + cap stencil
  const applyClipPlane = (axis: ClipAxis, fraction: number) => {
    const plane = clipPlaneRef.current;
    const { min, max } = boundsRef.current;
    let constant = 1e6;

    if (axis === "axial") {
      plane.normal.set(0, -1, 0);
      constant = fraction >= 0.995 ? 1e6 : min[1] + fraction * (max[1] - min[1]);
    } else if (axis === "coronal") {
      plane.normal.set(0, 0, -1);
      constant = fraction >= 0.995 ? 1e6 : min[2] + fraction * (max[2] - min[2]);
    } else {
      plane.normal.set(-1, 0, 0);
      constant = fraction >= 0.995 ? 1e6 : min[0] + fraction * (max[0] - min[0]);
    }
    plane.constant = constant;

    stencilObjsRef.current.forEach((obj) => {
      if (obj.userData.isCapPlane) {
        if (constant > 1e5) {
          obj.visible = false;
        } else {
          obj.visible = true;
          obj.position.set(0, 0, 0);
          obj.rotation.set(0, 0, 0);
          if (axis === "axial") {
            obj.rotation.x = -Math.PI / 2;
            obj.position.y = constant;
          } else if (axis === "coronal") {
            obj.position.z = constant;
          } else {
            obj.rotation.y = Math.PI / 2;
            obj.position.x = constant;
          }
        }
      }
    });
    needsRenderRef.current = true;
  };

  useEffect(() => {
    applyClipPlane(clipAxis, clipFraction);
  }, [clipAxis, clipFraction]);

  useEffect(() => {
    if (!sync2D) return;
    const targetFrac =
      clipAxis === "axial"
        ? sliceFractions.axial
        : clipAxis === "coronal"
          ? sliceFractions.coronal
          : sliceFractions.sagittal;
    setClipFraction(targetFrac);
  }, [sync2D, clipAxis, sliceFractions]);

  const setCameraPreset = (preset: "iso" | "top" | "front" | "side") => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    const r = modelRadiusRef.current;
    ctrl.target.set(0, 0, 0);
    if (preset === "top") cam.position.set(0, r * 1.18, -r * 0.04);
    else if (preset === "front") cam.position.set(0, r * 0.06, -r * 1.15);
    else if (preset === "side") cam.position.set(r * 1.15, r * 0.06, 0);
    else cam.position.set(r * 0.72, r * 0.28, -r * 0.86);
    ctrl.update();
    needsRenderRef.current = true;
  };

  const focusOnPart = (partKey: string | null) => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    if (!partKey) {
      ctrl.target.set(0, 0, 0);
      ctrl.update();
      needsRenderRef.current = true;
      return;
    }
    const box = new THREE.Box3();
    let count = 0;
    atlasEntriesRef.current.forEach((en) => {
      if (en.partKey === partKey) {
        box.expandByObject(en.mesh);
        count++;
      }
    });
    if (count > 0 && !box.isEmpty()) {
      const center = box.getCenter(new THREE.Vector3());
      ctrl.target.copy(center);
      ctrl.update();
      needsRenderRef.current = true;
    }
  };

  // Muat mesh pasien CT + registrasi atlas Z-Anatomy 1:1 ke rongga intrakranial pasien
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    Object.values(layerGroupsRef.current).forEach((g) => {
      scene.remove(g);
      g.traverse((c) => {
        const m = c as THREE.Mesh;
        m.geometry?.dispose();
        const solidMat = m.userData?.solidMat as THREE.Material | undefined;
        solidMat?.dispose();
        const curMat = m.material as THREE.Material | undefined;
        if (curMat && curMat !== solidMat && !(curMat as THREE.MeshBasicMaterial).wireframe) {
          curMat.dispose();
        }
      });
    });
    if (atlasPivotRef.current) {
      scene.remove(atlasPivotRef.current);
      atlasEntriesRef.current.forEach((en) => {
        en.solidMat.dispose();
        if (en.wireGeo && en.wireGeo !== en.solidGeo) {
          en.wireGeo.deleteAttribute("position");
          en.wireGeo.dispose();
        }
        en.wireGeo = null;
      });
      atlasPivotRef.current = null;
    }
    stencilObjsRef.current.forEach((o) => {
      scene.remove(o);
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      (m.material as THREE.Material | undefined)?.dispose();
    });
    layerGroupsRef.current = {};
    atlasEntriesRef.current = [];
    stencilObjsRef.current = [];
    hitTargetsRef.current = [];
    hoveredMeshRef.current = null;
    setHoverInfo(null);
    setLoadedLayerNames([]);
    setAtlasParts([]);
    setHiddenPartKeys(new Set());
    setIsolatedPartKey(null);
    setSelectedPartKey(null);
    setPartSearch("");
    setAtlasReady(false);

    if (!analysis) return;
    boundsRef.current = {
      min: analysis.mesh_manifest.bounds_min_mm,
      max: analysis.mesh_manifest.bounds_max_mm,
    };

    const available = Object.keys(analysis.mesh_manifest.meshes);
    const loader = new GLTFLoader();
    let order = 1;

    const buildStencilCap = (geo: THREE.BufferGeometry, colorHex: number, renderOrder: number, group: THREE.Group) => {
      const plane = clipPlaneRef.current;
      const backMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        side: THREE.BackSide,
        clippingPlanes: [plane],
        stencilWrite: true,
        stencilFunc: THREE.AlwaysStencilFunc,
        stencilFail: THREE.KeepStencilOp,
        stencilZFail: THREE.KeepStencilOp,
        stencilZPass: THREE.IncrementWrapStencilOp,
      });
      const backMesh = new THREE.Mesh(geo, backMat);
      backMesh.renderOrder = renderOrder;
      group.add(backMesh);
      stencilObjsRef.current.push(backMesh);

      const frontMat = new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        side: THREE.FrontSide,
        clippingPlanes: [plane],
        stencilWrite: true,
        stencilFunc: THREE.AlwaysStencilFunc,
        stencilFail: THREE.KeepStencilOp,
        stencilZFail: THREE.KeepStencilOp,
        stencilZPass: THREE.DecrementWrapStencilOp,
      });
      const frontMesh = new THREE.Mesh(geo, frontMat);
      frontMesh.renderOrder = renderOrder;
      group.add(frontMesh);
      stencilObjsRef.current.push(frontMesh);

      const capGeo = new THREE.PlaneGeometry(800, 800);
      const capMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        stencilWrite: true,
        stencilRef: 0,
        stencilFunc: THREE.NotEqualStencilFunc,
        stencilFail: THREE.ZeroStencilOp,
        stencilZFail: THREE.ZeroStencilOp,
        stencilZPass: THREE.ZeroStencilOp,
      });
      const cap = new THREE.Mesh(capGeo, capMat);
      cap.renderOrder = renderOrder + 0.1;
      cap.userData.isCapPlane = true;
      cap.visible = false;
      group.add(cap);
      stencilObjsRef.current.push(cap);
    };

    let cancelled = false;
    (async () => {
      const loaded: string[] = [];
      const loadOrder = ["ventricles", "iph", "edh", "sdh", "ivh", "uncertainty", "brain", "skull"];

      for (const name of loadOrder) {
        if (!available.includes(name) || cancelled) continue;
        const style = LAYER_STYLES[name];
        const isLightNow = themeRef.current === "light";
        try {
          const gltf = await loader.loadAsync(`/api/scans/${analysis.scan_id}/mesh/${name}`);
          if (cancelled) break;
          const group = new THREE.Group();
          group.name = name;
          group.visible = visibleLayers[name] ?? true;

          const currentOrder = style.isShell ? (name === "skull" ? 14 : name === "brain" ? 12 : 8) : order;
          if (!style.isShell) order += 2;

          gltf.scene.traverse((child) => {
            if (!(child as THREE.Mesh).isMesh) return;
            const mesh = child as THREE.Mesh;
            mesh.geometry.computeVertexNormals();

            const shellColor =
              name === "skull" && isLightNow
                ? 0x475569
                : name === "brain" && isLightNow
                  ? 0x64748b
                  : style.color;
            const shellOpacity =
              name === "skull" && isLightNow
                ? 0.22
                : name === "brain" && isLightNow
                  ? 0.20
                  : style.opacity;

            const mat = new THREE.MeshPhysicalMaterial({
              color: shellColor,
              transparent: shellOpacity < 1.0,
              opacity: shellOpacity,
              side: style.isShell ? THREE.FrontSide : THREE.DoubleSide,
              roughness: style.isShell ? 0.38 : 0.22,
              metalness: 0.03,
              clearcoat: style.isShell ? 0.25 : 0.65,
              clearcoatRoughness: 0.16,
              emissive: style.emissive ?? 0x000000,
              emissiveIntensity: style.emissiveIntensity ?? 0,
              clippingPlanes: [clipPlaneRef.current],
              depthWrite: !style.isShell,
            });

            if (style.fresnelEdge) {
              const rimColorHex =
                name === "skull" && isLightNow
                  ? 0x334155
                  : name === "brain" && isLightNow
                    ? 0x475569
                    : 0x334761;
              const rimGain = name === "skull" && isLightNow ? 0.28 : name === "brain" && isLightNow ? 0.22 : 0.42;
              applyFresnelGlassShader(mat, style.fresnelEdge, rimColorHex, rimGain, `fresnel-${name}`);
            }

            mesh.userData.solidMat = mat;
            mesh.userData.isShell = Boolean(style.isShell);
            mesh.material = wireframeRef.current
              ? getPooledWireMat(shellColor, style.isShell ? 0.3 : 1.0, Boolean(style.isShell))
              : mat;
            mesh.renderOrder = currentOrder + 0.5;

            if (!style.isShell) {
              const volMap = analysis.measurements.subtype_volumes_ml;
              const volVal = name in volMap ? volMap[name] : undefined;
              const labelText =
                volVal !== undefined
                  ? `${style.label} · ${volVal.toFixed(1).replace(".", ",")} mL`
                  : style.label;
              hitTargetsRef.current.push({
                mesh,
                name,
                labelText,
                hex: style.hex,
                baseEmissive: style.emissiveIntensity ?? 0,
              });
              if (name !== "ventricles") {
                buildStencilCap(mesh.geometry, style.color, currentOrder, group);
              }
            }
          });

          group.add(gltf.scene);
          scene.add(group);
          layerGroupsRef.current[name] = group;
          loaded.push(name);
        } catch {
          // Lewati layer yang gagal dimuat
        }
      }

      // Muat dan registrasikan Atlas Otak Z-Anatomy ke bounding box intrakranial pasien
      try {
        const atlasGltf = await loadAtlasBrainOnce();
        if (!cancelled) {
          const atlasClone = atlasGltf.scene.clone(true);
          atlasClone.rotation.y = Math.PI;
          atlasClone.updateMatrixWorld(true);

          const entries: AtlasMeshEntry[] = [];
          const partMap = new Map<string, AtlasPart>();
          const defaultHidden = new Set<string>();
          const coreBox = new THREE.Box3();
          const sourceMeshes: THREE.Mesh[] = [];

          atlasClone.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              sourceMeshes.push(obj as THREE.Mesh);
            }
          });

          const prepassMat = depthPrepassMatRef.current;
          if (!prepassMat) return;

          sourceMeshes.forEach((mesh) => {
            const ex = getAtlasExtras(mesh);
            const cat = ex.bx_cat || "other";
            const isBrainPart = ATLAS_BRAIN_CATS.has(cat);
            const isVessel = ATLAS_VESSEL_CATS.has(cat);

            if (!isBrainPart && !isVessel) {
              mesh.visible = false;
              return;
            }

            const side = ex.bx_side || "median";
            const region = ex.bx_region || "";
            const label = ex.bx_label || mesh.name || cat;
            const groupId = classifyAtlasGroup(cat, region);
            const partKey = ex.bx_id != null ? String(ex.bx_id) : `${cat}:${label}:${side}`;
            const app = resolveAtlasAppearance(cat, region, brainColorMode);

            mesh.frustumCulled = false;
            mesh.geometry.computeBoundingSphere();

            const mat = new THREE.MeshPhysicalMaterial({
              color: app.color,
              emissive: app.emissive,
              emissiveIntensity: app.emissiveIntensity,
              roughness: app.roughness,
              metalness: 0.02,
              clearcoat: app.clearcoat,
              clearcoatRoughness: 0.18,
              side: THREE.DoubleSide,
              forceSinglePass: true,
              clippingPlanes: [clipPlaneRef.current],
              transparent: true,
              opacity: cortexOpacity,
              depthWrite: false,
            });
            mesh.material = mat;

            const depthMesh = new THREE.Mesh(mesh.geometry, prepassMat);
            depthMesh.name = "__depth_prepass";
            depthMesh.position.copy(mesh.position);
            depthMesh.quaternion.copy(mesh.quaternion);
            depthMesh.scale.copy(mesh.scale);
            depthMesh.renderOrder = 10;
            depthMesh.frustumCulled = false;

            depthMesh.visible = false;
            mesh.parent?.add(depthMesh);

            if (cat === "cortex" || cat === "cerebellum") {
              coreBox.expandByObject(mesh);
            }
            if (cat === "white_matter") {
              // Substansia alba (291 ribu segitiga) berada di dalam korteks; sembunyikan default agar performa ringan dan dapat dibuka dari Daftar Bagian Otak
              defaultHidden.add(partKey);
            }
            const partInfo: AtlasPart = { partKey, groupId, cat, side, region, label };
            entries.push({ ...partInfo, mesh, depthMesh, solidMat: mat, solidGeo: mesh.geometry, wireGeo: null });
            if (!partMap.has(partKey)) {
              partMap.set(partKey, partInfo);
            }
          });

          const sortedParts = Array.from(partMap.values()).sort((a, b) => {
            const gr = GROUP_RANK[a.groupId] - GROUP_RANK[b.groupId];
            if (gr !== 0) return gr;
            const lr = a.label.localeCompare(b.label);
            if (lr !== 0) return lr;
            return sideRank(a.side) - sideRank(b.side);
          });

          const bMin = analysis.mesh_manifest.brain_bounds_min_mm ?? [-64, -46, -82];
          const bMax = analysis.mesh_manifest.brain_bounds_max_mm ?? [64, 52, 82];
          const targetCenter = new THREE.Vector3(
            (bMin[0] + bMax[0]) / 2,
            (bMin[1] + bMax[1]) / 2,
            (bMin[2] + bMax[2]) / 2
          );
          const targetSize = new THREE.Vector3(
            Math.max(40, bMax[0] - bMin[0]),
            Math.max(40, bMax[1] - bMin[1]),
            Math.max(40, bMax[2] - bMin[2])
          );

          const atlasCenter = new THREE.Vector3();
          const atlasSize = new THREE.Vector3(1, 1, 1);
          coreBox.getCenter(atlasCenter);
          coreBox.getSize(atlasSize);

          const sx = targetSize.x / Math.max(atlasSize.x, 1e-4);
          const sy = targetSize.y / Math.max(atlasSize.y, 1e-4);
          const sz = targetSize.z / Math.max(atlasSize.z, 1e-4);
          const sMean = (sx + sy + sz) / 3;

          const pivot = new THREE.Group();
          pivot.name = "anatomical_atlas";
          atlasClone.scale.set(
            sx * 0.65 + sMean * 0.35,
            sy * 0.65 + sMean * 0.35,
            sz * 0.65 + sMean * 0.35
          );
          atlasClone.updateMatrixWorld(true);

          const scaledCore = new THREE.Box3();
          entries.forEach((en) => {
            if (en.cat === "cortex" || en.cat === "cerebellum") scaledCore.expandByObject(en.mesh);
          });
          const scaledCenter = new THREE.Vector3();
          scaledCore.getCenter(scaledCenter);
          atlasClone.position.add(targetCenter.clone().sub(scaledCenter));

          pivot.add(atlasClone);
          pivot.visible = false;
          scene.add(pivot);
          atlasPivotRef.current = pivot;
          atlasEntriesRef.current = entries;
          setAtlasParts(sortedParts);
          setHiddenPartKeys(defaultHidden);
          setAtlasReady(true);
          needsRenderRef.current = true;
        }
      } catch (err) {
        console.warn("Gagal memuat atlas otak detail:", err);
      }

      if (!cancelled) {
        const box = new THREE.Box3();
        Object.values(layerGroupsRef.current).forEach((g) => box.expandByObject(g));
        if (!box.isEmpty()) {
          const size = box.getSize(new THREE.Vector3());
          const maxDim = Math.max(size.x, size.y, size.z);
          modelRadiusRef.current = Math.max(120, maxDim * 1.45);
        }
        setLoadedLayerNames(loaded);
        setClipFraction(1.0);
        applyClipPlane(clipAxis, 1.0);
        setCameraPreset("iso");
        needsRenderRef.current = true;
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [analysis?.scan_id]);

  // Helper visibilitas per bagian otak (konsisten antara 3D & panel daftar bagian)
  const isPartVisible = (part: AtlasPart) => {
    if (isolatedPartKey !== null) return part.partKey === isolatedPartKey;
    const isBrainPart = ATLAS_BRAIN_CATS.has(part.cat);
    const isVessel = ATLAS_VESSEL_CATS.has(part.cat);
    const sideAllowed =
      hemisphereMode === "both" ||
      part.side === "median" ||
      part.side === hemisphereMode;
    return (
      sideAllowed &&
      ((isBrainPart && showAtlasBrain) || (isVessel && showAtlasVessels)) &&
      !hiddenPartKeys.has(part.partKey)
    );
  };

  const visiblePartCount = useMemo(
    () => atlasParts.filter((p) => isPartVisible(p)).length,
    [atlasParts, isolatedPartKey, hemisphereMode, showAtlasBrain, showAtlasVessels, hiddenPartKeys]
  );

  const filteredParts = useMemo(() => {
    const q = partSearch.trim().toLowerCase();
    if (!q) return atlasParts;
    return atlasParts.filter((p) => {
      const grpLabel = ATLAS_GROUPS.find((g) => g.id === p.groupId)?.label.toLowerCase() ?? "";
      return (
        p.label.toLowerCase().includes(q) ||
        p.region.toLowerCase().includes(q) ||
        grpLabel.includes(q) ||
        sideLong(p.side).toLowerCase().includes(q)
      );
    });
  }, [atlasParts, partSearch]);

  const groupedParts = useMemo(() => {
    const map = new Map<AtlasGroupId, AtlasPart[]>();
    ATLAS_GROUPS.forEach((g) => map.set(g.id, []));
    filteredParts.forEach((p) => {
      map.get(p.groupId)?.push(p);
    });
    return ATLAS_GROUPS.map((g) => ({
      ...g,
      items: map.get(g.id) ?? [],
    })).filter((g) => g.items.length > 0);
  }, [filteredParts]);

  const isolatedPart = useMemo(
    () => (isolatedPartKey ? atlasParts.find((p) => p.partKey === isolatedPartKey) ?? null : null),
    [atlasParts, isolatedPartKey]
  );
  const selectedPart = useMemo(
    () => (selectedPartKey ? atlasParts.find((p) => p.partKey === selectedPartKey) ?? null : null),
    [atlasParts, selectedPartKey]
  );

  const stepList = filteredParts.length > 0 ? filteredParts : atlasParts;
  const isolatedIndex = isolatedPartKey ? stepList.findIndex((p) => p.partKey === isolatedPartKey) : -1;

  const togglePartHidden = (partKey: string) => {
    if (isolatedPartKey === partKey) {
      setIsolatedPartKey(null);
      focusOnPart(null);
    }
    setHiddenPartKeys((prev) => {
      const next = new Set(prev);
      if (next.has(partKey)) next.delete(partKey);
      else next.add(partKey);
      return next;
    });
  };

  const toggleGroupHidden = (items: AtlasPart[]) => {
    setIsolatedPartKey(null);
    const keys = items.map((i) => i.partKey);
    const anyVisible = items.some((i) => !hiddenPartKeys.has(i.partKey));
    setHiddenPartKeys((prev) => {
      const next = new Set(prev);
      if (anyVisible) {
        keys.forEach((k) => next.add(k));
      } else {
        keys.forEach((k) => next.delete(k));
      }
      return next;
    });
  };

  const isolateSinglePart = (partKey: string) => {
    if (isolatedPartKey === partKey) {
      setIsolatedPartKey(null);
      focusOnPart(null);
      return;
    }
    setIsolatedPartKey(partKey);
    setSelectedPartKey(partKey);
    focusOnPart(partKey);
  };

  const stepIsolatedPart = (delta: number) => {
    if (stepList.length === 0) return;
    const baseIdx = isolatedIndex >= 0 ? isolatedIndex : delta > 0 ? -1 : 0;
    const nextIdx = (baseIdx + delta + stepList.length) % stepList.length;
    const target = stepList[nextIdx];
    setIsolatedPartKey(target.partKey);
    setSelectedPartKey(target.partKey);
    focusOnPart(target.partKey);
  };

  const showAllParts = () => {
    setIsolatedPartKey(null);
    setSelectedPartKey(null);
    setHiddenPartKeys(new Set());
    setShowAtlasBrain(true);
    setShowAtlasVessels(true);
    setHemisphereMode("both");
    focusOnPart(null);
  };

  const hideAllParts = () => {
    setIsolatedPartKey(null);
    setSelectedPartKey(null);
    setHiddenPartKeys(new Set(atlasParts.map((p) => p.partKey)));
    focusOnPart(null);
  };

  const toggleLayer = (name: string) => {
    setVisibleLayers((prev) => {
      const nextVal = !(prev[name] ?? true);
      const grp = layerGroupsRef.current[name];
      if (grp) grp.visible = nextVal;
      needsRenderRef.current = true;
      return { ...prev, [name]: nextVal };
    });
  };

  useImperativeHandle(ref, () => ({
    captureSnapshotDataUrl() {
      const renderer = rendererRef.current;
      const scene = sceneRef.current;
      const camera = cameraRef.current;
      if (!renderer || !scene || !camera) return null;
      renderer.render(scene, camera);
      return renderer.domElement.toDataURL("image/png");
    },

    async record360VideoMp4() {
      const t0 = performance.now();
      const renderer = rendererRef.current;
      const scene = sceneRef.current;
      const camera = cameraRef.current;
      const controls = controlsRef.current;

      const canWebCodecs =
        typeof VideoEncoder !== "undefined" && typeof VideoFrame !== "undefined";

      if (canWebCodecs && renderer && scene && camera && controls) {
        const w = 640;
        const h = 480;
        const fps = 20;
        const totalFrames = 200; // 10.0 detik

        const prevSize = renderer.getSize(new THREE.Vector2());
        const prevPixelRatio = renderer.getPixelRatio();
        const prevPos = camera.position.clone();
        const prevAutoRotate = controls.autoRotate;

        try {
          controls.autoRotate = false;
          renderer.setPixelRatio(1);
          renderer.setSize(w, h, false);
          camera.aspect = w / h;
          camera.updateProjectionMatrix();

          const target = new ArrayBufferTarget();
          const muxer = new Muxer({
            target,
            video: { codec: "avc", width: w, height: h },
            fastStart: "in-memory",
          });

          const encoder = new VideoEncoder({
            output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
            error: (e) => console.error("VideoEncoder error:", e),
          });

          encoder.configure({
            codec: "avc1.42001f",
            width: w,
            height: h,
            bitrate: 1_800_000,
            framerate: fps,
          });

          const radius = modelRadiusRef.current * 1.02;
          const elevY = radius * 0.32;
          for (let i = 0; i < totalFrames; i++) {
            const theta = (2 * Math.PI * i) / totalFrames - Math.PI * 0.75;
            camera.position.set(
              Math.sin(theta) * radius,
              elevY,
              Math.cos(theta) * radius
            );
            camera.lookAt(0, 0, 0);
            renderer.render(scene, camera);

            const frame = new VideoFrame(renderer.domElement, {
              timestamp: Math.round((i * 1_000_000) / fps),
              duration: Math.round(1_000_000 / fps),
            });
            encoder.encode(frame, { keyFrame: i % 40 === 0 });
            frame.close();
          }

          await encoder.flush();
          encoder.close();
          muxer.finalize();

          const blob = new Blob([target.buffer], { type: "video/mp4" });
          return {
            blob,
            elapsedMs: Math.round(performance.now() - t0),
            method: "WebCodecs 3D WebGL (10 dtk · 20 fps)",
          };
        } catch (err) {
          console.warn("WebCodecs fallback ke server:", err);
        } finally {
          renderer.setPixelRatio(prevPixelRatio);
          renderer.setSize(prevSize.x, prevSize.y, false);
          camera.position.copy(prevPos);
          camera.aspect = prevSize.x / Math.max(prevSize.y, 1);
          camera.updateProjectionMatrix();
          controls.autoRotate = prevAutoRotate;
          controls.update();
          renderer.render(scene, camera);
        }
      }

      if (!analysis) throw new Error("Tidak ada pemeriksaan aktif.");
      const resp = await fetch(`/api/scans/${analysis.scan_id}/export/video`, {
        method: "POST",
      });
      if (!resp.ok) throw new Error("Gagal membuat video 3D.");
      const blob = await resp.blob();
      return {
        blob,
        elapsedMs: Math.round(performance.now() - t0),
        method: "Server MP4 Encoder (10 dtk)",
      };
    },
  }));

  return (
    <section className="flex h-full min-h-0 flex-col overflow-hidden bg-[var(--bg-surface)]">
      {/* Header Kontrol 3D */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-2.5 py-1.5">
        <div className="min-w-0" title="Seret putar · Gulir zoom · Klik struktur otak untuk isolasi / sembunyikan">
          <h2 className="text-xs font-semibold tracking-tight text-[var(--text-primary)]">
            Rekonstruksi 3D Anatomis
          </h2>
          <p className="hidden truncate text-[10px] text-[var(--text-secondary)] 2xl:block">
            Seret putar · Gulir zoom · Klik struktur otak untuk isolasi / sembunyikan
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 text-[11px]">
          <div
            role="group"
            aria-label="Sudut kamera 3D"
            className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5"
          >
            {(["iso", "front", "top", "side"] as const).map((p) => (
              <button
                key={p}
                onClick={() => setCameraPreset(p)}
                className="btn-press rounded px-2 py-0.5 text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              >
                {p === "iso" ? "3/4" : p === "top" ? "Atas" : p === "front" ? "Depan" : "Samping"}
              </button>
            ))}
          </div>
          <button
            onClick={() => setWireframe((v) => !v)}
            aria-pressed={wireframe}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              wireframe
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Grid className="h-3 w-3" aria-hidden="true" /> Wireframe
          </button>
          <button
            onClick={() => setAutoRotate((v) => !v)}
            aria-pressed={autoRotate}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              autoRotate
                ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] ring-1 ring-[var(--border-strong)]"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <RotateCw className="h-3 w-3" aria-hidden="true" /> Putar
          </button>
        </div>
      </div>

      {/* Bar Eksplorasi Anatomi (Mode Warna, Hemisfer, Opasitas, Daftar Bagian Otak) */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <div
            role="group"
            aria-label="Mode warna otak"
            className="inline-flex rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5"
          >
            <button
              onClick={() => setBrainColorMode("anatomical")}
              className={`btn-press rounded px-2 py-0.5 font-medium ${
                brainColorMode === "anatomical"
                  ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              Anatomis
            </button>
            <button
              onClick={() => setBrainColorMode("lobes")}
              className={`btn-press rounded px-2 py-0.5 font-medium ${
                brainColorMode === "lobes"
                  ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              Lobus
            </button>
          </div>

          <div
            role="group"
            aria-label="Kupas hemisfer otak"
            className="inline-flex rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5"
          >
            {(["both", "left", "right"] as HemisphereMode[]).map((hm) => (
              <button
                key={hm}
                onClick={() => setHemisphereMode(hm)}
                className={`btn-press rounded px-2 py-0.5 font-medium ${
                  hemisphereMode === hm
                    ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {hm === "both" ? "Utuh" : hm === "left" ? "Kiri" : "Kanan"}
              </button>
            ))}
          </div>

          {atlasParts.length > 0 && (
            <button
              type="button"
              onClick={() => setPartsDrawerOpen((o) => !o)}
              aria-expanded={partsDrawerOpen}
              className={`btn-press inline-flex items-center gap-1 rounded border px-2 py-0.5 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                partsDrawerOpen || isolatedPartKey !== null || hiddenPartKeys.size > 0
                  ? "border-sky-500/60 bg-sky-50 text-sky-800 dark:border-sky-600/70 dark:bg-sky-950/60 dark:text-sky-200"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
              }`}
            >
              <ListTree className="h-3 w-3" aria-hidden="true" />
              <span>Bagian Otak</span>
              <span className="tabular-nums font-mono text-[10px] opacity-80">
                {visiblePartCount}/{atlasParts.length}
              </span>
            </button>
          )}
        </div>

        <label className="flex items-center gap-2 text-[var(--text-secondary)]">
          <span>Opasitas Otak</span>
          <input
            type="range"
            aria-label="Opasitas korteks otak"
            min={0.2}
            max={1.0}
            step={0.05}
            value={cortexOpacity}
            onChange={(e) => setCortexOpacity(Number(e.target.value))}
            className="pacs-slider w-18"
          />
          <span className="tabular-nums w-8 text-right font-mono text-[var(--text-primary)]">
            {Math.round(cortexOpacity * 100)}%
          </span>
        </label>
      </div>

      {/* Toggle Layer */}
      <div className="flex shrink-0 flex-wrap gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1">
        <button
          onClick={() => setShowAtlasBrain((v) => !v)}
          aria-pressed={showAtlasBrain}
          className={`btn-press inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
            showAtlasBrain
              ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-strong)]"
              : "bg-transparent text-[var(--text-muted)] opacity-65 hover:opacity-95"
          }`}
        >
          <span className="h-2 w-2 rounded-full bg-[#e39b82]" aria-hidden="true" />
          Otak Detail
        </button>

        <button
          onClick={() => setShowAtlasVessels((v) => !v)}
          aria-pressed={showAtlasVessels}
          className={`btn-press inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
            showAtlasVessels
              ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-strong)]"
              : "bg-transparent text-[var(--text-muted)] opacity-65 hover:opacity-95"
          }`}
        >
          <span className="h-2 w-2 rounded-full bg-gradient-to-r from-red-500 to-blue-500" aria-hidden="true" />
          Pembuluh Darah
        </button>

        {loadedLayerNames.map((name) => {
          const st = LAYER_STYLES[name];
          if (!st) return null;
          const active = visibleLayers[name] ?? true;
          return (
            <button
              key={name}
              onClick={() => toggleLayer(name)}
              aria-pressed={active}
              className={`btn-press inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                active
                  ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-strong)]"
                  : "bg-transparent text-[var(--text-muted)] opacity-65 hover:opacity-95"
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: st.hex }}
                aria-hidden="true"
              />
              {st.label}
            </button>
          );
        })}
      </div>

      {/* Kanvas 3D Three.js + Drawer Bagian Otak */}
      <div className="relative min-h-[300px] flex-1 overflow-hidden bg-[#eef2f7] lg:min-h-0 dark:bg-[#07090d]">
        <div ref={containerRef} className="h-full w-full" />

        {/* Hover Tooltip */}
        {hoverInfo && (
          <div
            className="pointer-events-none absolute z-10 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)]/95 px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] shadow-lg tabular-nums"
            style={{
              left: hoverInfo.x,
              top: hoverInfo.y,
            }}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: hoverInfo.color }}
              aria-hidden="true"
            />
            {hoverInfo.label}
          </div>
        )}

        {/* Banner Mode Isolasi (Lihat 1 per 1 dengan Tombol Sebelumnya/Berikutnya) */}
        {isolatedPart && (
          <div className="popover-enter absolute top-2.5 left-2.5 z-10 flex max-w-[calc(100%-20px)] flex-wrap items-center gap-1.5 rounded-md border border-sky-400/70 bg-[var(--bg-surface)]/95 px-2.5 py-1.5 text-[11px] shadow-lg backdrop-blur-xs dark:border-sky-600/70">
            <span className="rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-sky-800 dark:bg-sky-950 dark:text-sky-300">
              Isolasi {isolatedIndex >= 0 ? `${isolatedIndex + 1}/${stepList.length}` : "1"}
            </span>
            <span className="max-w-[180px] truncate font-semibold text-[var(--text-primary)]" title={isolatedPart.label}>
              {isolatedPart.label}
            </span>
            <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-1 py-0.2 text-[10px] text-[var(--text-secondary)]">
              {sideLong(isolatedPart.side)}
            </span>
            <div className="ml-auto flex items-center gap-1">
              <button
                type="button"
                onClick={() => stepIsolatedPart(-1)}
                aria-label="Bagian otak sebelumnya"
                title="Sebelumnya"
                className="btn-press rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-1 text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
              >
                <ChevronLeft className="h-3 w-3" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => stepIsolatedPart(1)}
                aria-label="Bagian otak berikutnya"
                title="Berikutnya"
                className="btn-press rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-1 text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
              >
                <ChevronRight className="h-3 w-3" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsolatedPartKey(null);
                  focusOnPart(null);
                }}
                className="btn-press rounded bg-[#0284c7] px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-[#0369a1]"
              >
                Tampilkan Semua
              </button>
            </div>
          </div>
        )}

        {/* Aksi cepat saat pengguna mengklik satu struktur otak langsung di 3D */}
        {selectedPart && !isolatedPart && (
          <div className="popover-enter absolute bottom-2.5 left-2.5 z-10 flex max-w-[calc(100%-20px)] flex-wrap items-center gap-2 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)]/95 px-2.5 py-1.5 text-[11px] shadow-lg backdrop-blur-xs">
            <span className="max-w-[170px] truncate font-semibold text-[var(--text-primary)]" title={selectedPart.label}>
              {selectedPart.label}
            </span>
            <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-1 py-0.2 text-[10px] text-[var(--text-secondary)]">
              {sideLong(selectedPart.side)}
            </span>
            <button
              type="button"
              onClick={() => isolateSinglePart(selectedPart.partKey)}
              className="btn-press inline-flex items-center gap-1 rounded bg-[#0284c7] px-2 py-0.5 text-[10px] font-medium text-white hover:bg-[#0369a1]"
            >
              <Crosshair className="h-3 w-3" aria-hidden="true" /> Lihat Sendiri
            </button>
            <button
              type="button"
              onClick={() => togglePartHidden(selectedPart.partKey)}
              className="btn-press inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              <EyeOff className="h-3 w-3" aria-hidden="true" /> Sembunyikan
            </button>
            <button
              type="button"
              onClick={() => setSelectedPartKey(null)}
              aria-label="Tutup pilihan struktur"
              className="rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}

        {/* Panel Inspeksi Bagian Otak (Dock Overlay Kanan) */}
        {partsDrawerOpen && atlasParts.length > 0 && (
          <BrainPartsDrawer
            totalParts={atlasParts.length}
            visiblePartCount={visiblePartCount}
            groupedParts={groupedParts}
            partSearch={partSearch}
            onSearchChange={setPartSearch}
            expandedGroups={expandedGroups}
            onToggleExpandGroup={(id, nextOpen) =>
              setExpandedGroups((prev) => ({ ...prev, [id]: nextOpen }))
            }
            isolatedPartKey={isolatedPartKey}
            selectedPartKey={selectedPartKey}
            isPartVisible={isPartVisible}
            onShowAllParts={showAllParts}
            onHideAllParts={hideAllParts}
            onStepIsolatedPart={() => stepIsolatedPart(1)}
            onToggleGroupHidden={toggleGroupHidden}
            onSelectPart={(key) => {
              setSelectedPartKey(key);
              focusOnPart(key);
            }}
            onIsolatePart={isolateSinglePart}
            onTogglePartHidden={togglePartHidden}
            onClose={() => setPartsDrawerOpen(false)}
          />
        )}
      </div>

      {/* Slider Bidang Potong + Sinkron 2D + Catatan Sumber */}
      <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]">
        <div className="flex flex-wrap items-center gap-2 px-2.5 py-1.5 text-xs">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]">
            <Scissors className="h-3.5 w-3.5 text-[var(--text-secondary)]" aria-hidden="true" />
            <span>Bidang Potong</span>
          </div>

          <div
            role="group"
            aria-label="Sumbu bidang potong 3D"
            className="inline-flex rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5"
          >
            {(["axial", "coronal", "sagittal"] as ClipAxis[]).map((ax) => (
              <button
                key={ax}
                onClick={() => setClipAxis(ax)}
                className={`btn-press rounded px-2 py-0.5 text-[11px] capitalize focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                  clipAxis === ax
                    ? "bg-[var(--bg-control-active)] text-[var(--text-primary)] shadow-xs ring-1 ring-[var(--border-hairline)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {ax}
              </button>
            ))}
          </div>

          <input
            type="range"
            aria-label="Posisi bidang potong 3D"
            min={0.05}
            max={1.0}
            step={0.01}
            value={clipFraction}
            onChange={(e) => {
              const val = Number(e.target.value);
              setClipFraction(val);
              if (sync2D && val < 0.995) {
                onClipFractionChange(clipAxis, val);
              }
            }}
            className="pacs-slider min-w-[110px] flex-1"
          />

          <span className="w-11 text-right font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
            {clipFraction >= 0.995 ? "Utuh" : `${Math.round(clipFraction * 100)}%`}
          </span>

          <button
            onClick={onToggleSync2D}
            aria-pressed={sync2D}
            className={`btn-press inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
              sync2D
                ? "bg-sky-100 text-sky-800 ring-1 ring-sky-300 dark:bg-sky-950/60 dark:text-sky-300 dark:ring-sky-700/60"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Link2 className="h-3 w-3" aria-hidden="true" /> Sinkron 2D
          </button>
        </div>

        <div
          className="truncate border-t border-[var(--border-subtle)] px-2.5 py-0.5 text-[10px] text-[var(--text-muted)]"
          title="Perdarahan, ventrikel & tengkorak dari CT pasien · Permukaan korteks & vaskular memakai atlas referensi (Z-Anatomy / BodyParts3D, CC BY-SA 4.0)"
        >
          Perdarahan, ventrikel &amp; tengkorak dari CT pasien · Permukaan korteks &amp; vaskular memakai atlas referensi (Z-Anatomy / BodyParts3D, CC&nbsp;BY-SA&nbsp;4.0)
        </div>
      </div>
    </section>
  );
});

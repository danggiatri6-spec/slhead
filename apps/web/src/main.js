import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import "./style.css";

const api = import.meta.env.VITE_SLHEAD_API || "";
const status = document.querySelector("#status");
const controlsRoot = document.querySelector("#controls");
const count = document.querySelector("#count");
const diagnostics = document.querySelector("#diagnostics");
let sessionId = null;
let parameterValues = {};
let updateTimer = null;
let requestVersion = 0;
let activeTextureUrl = null;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x171b22);
const meshGroup = new THREE.Group();
// Linden avatar meshes use a Z-up frame with +X as avatar-forward.
// Rotate the complete native scene into Three.js Y-up while preserving +X front.
meshGroup.rotation.x = -Math.PI / 2;
scene.add(meshGroup);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
camera.up.set(0, 1, 0);
camera.position.set(2.4, 0, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.querySelector("#viewer").appendChild(renderer.domElement);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x667080, 2));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
keyLight.position.set(2, 3, 4);
scene.add(keyLight);
const material = new THREE.MeshStandardMaterial({
  color: 0xc8a88e, roughness: 0.82, metalness: 0, side: THREE.DoubleSide,
});
const eyeMaterial = new THREE.MeshStandardMaterial({
  color: 0xe9e5dc, roughness: 0.28, metalness: 0, side: THREE.DoubleSide,
});
const eyelashMaterial = new THREE.MeshStandardMaterial({
  color: 0x302722, roughness: 0.92, metalness: 0, side: THREE.DoubleSide,
});
const grid = new THREE.GridHelper(2, 20, 0x3a414d, 0x282e38);
grid.position.y = -0.9;
scene.add(grid);

function resize() {
  const host = document.querySelector("#viewer");
  const w = host.clientWidth || 1;
  const h = host.clientHeight || 1;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
new ResizeObserver(resize).observe(document.querySelector("#viewer"));
resize();
renderer.setAnimationLoop(() => {
  orbit.update();
  renderer.render(scene, camera);
});

function setStatus(message, error = false) {
  status.textContent = message;
  status.classList.toggle("error", error);
}

function showPreview(data, fitCamera = false) {
  for (const child of [...meshGroup.children]) {
    meshGroup.remove(child);
    child.geometry.dispose();
  }
  for (const item of data.meshes || []) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(item.positions.flat(), 3));
    if (item.uvs?.length) {
      geometry.setAttribute("uv", new THREE.Float32BufferAttribute(item.uvs.flat(), 2));
    }
    geometry.setIndex(item.faces.flat());
    if (item.normals?.length) {
      geometry.setAttribute("normal", new THREE.Float32BufferAttribute(item.normals.flat(), 3));
      geometry.normalizeNormals();
    } else {
      geometry.computeVertexNormals();
    }
    const objectMaterial = item.mesh_file === "avatar_eye.llm"
      ? eyeMaterial
      : item.mesh_file === "avatar_eyelashes.llm" ? eyelashMaterial : material;
    const object = new THREE.Mesh(geometry, objectMaterial);
    object.name = item.instance_id || item.mesh_file;
    const transform = item.transform || {};
    const position = transform.position || [0, 0, 0];
    const rotation = transform.rotation_degrees_xyz || [0, 0, 0];
    const scale = transform.scale || [1, 1, 1];
    object.position.set(...position);
    // The pinned Viewer reader explicitly forces LLM rotation order to XYZ
    // before constructing mayaQ; values in the file are degrees.
    object.rotation.set(...rotation.map(value => THREE.MathUtils.degToRad(value)), "XYZ");
    object.scale.set(...scale);
    meshGroup.add(object);
  }
  if (fitCamera && meshGroup.children.length) {
    meshGroup.position.set(0, 0, 0);
    const bounds = new THREE.Box3().setFromObject(meshGroup);
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3()).length();
    meshGroup.position.sub(center);
    camera.position.set(Math.max(size * 1.65, 0.5), 0, 0);
    orbit.target.set(0, 0, 0);
    orbit.update();
  }
}

function renderControls(parameters) {
  controlsRoot.replaceChildren();
  parameterValues = {};
  count.textContent = `${parameters.length} available`;
  if (!parameters.length) {
    controlsRoot.innerHTML = '<p class="empty">No editable avatar_lad Morphs were found in the selected meshes.</p>';
    return;
  }
  const groups = new Map();
  for (const p of parameters) {
    const group = p.group || "Other";
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(p);
    parameterValues[p.id] = p.default;
  }
  for (const [name, items] of groups) {
    const section = document.createElement("details");
    section.open = name.toLowerCase().includes("face") || name.toLowerCase().includes("head");
    const summary = document.createElement("summary");
    summary.textContent = name;
    section.append(summary);
    for (const p of items) {
      const row = document.createElement("label");
      row.className = "slider-row";
      const heading = document.createElement("span");
      heading.className = "slider-heading";
      const title = document.createElement("span");
      title.textContent = p.label || p.name;
      const value = document.createElement("output");
      value.textContent = Number(p.default).toFixed(2);
      heading.append(title, value);
      const input = document.createElement("input");
      input.type = "range";
      input.min = p.minimum;
      input.max = p.maximum;
      input.step = (p.maximum - p.minimum) / 200 || 0.01;
      input.value = p.default;
      input.addEventListener("input", () => {
        parameterValues[p.id] = Number(input.value);
        value.textContent = Number(input.value).toFixed(2);
        scheduleMorphUpdate();
      });
      row.append(heading, input);
      section.append(row);
    }
    controlsRoot.append(section);
  }
}

function scheduleMorphUpdate() {
  clearTimeout(updateTimer);
  const version = ++requestVersion;
  updateTimer = setTimeout(async () => {
    if (!sessionId) return;
    try {
      const response = await fetch(`${api}/api/sessions/${sessionId}/morphs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ values: parameterValues }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Morph update failed");
      if (version === requestVersion) showPreview(result);
    } catch (error) {
      if (version === requestVersion) setStatus(error.message, true);
    }
  }, 90);
}

async function importAvatar(meshFiles, lad, skeleton) {
  if (!meshFiles.length || !lad || !skeleton) {
    setStatus("Select at least one base mesh, avatar_lad.xml and avatar_skeleton.xml", true);
    return;
  }
  const body = new FormData();
  for (const mesh of meshFiles) body.append("meshes", mesh);
  body.append("avatar_lad", lad);
  body.append("skeleton", skeleton);
  setStatus("Parsing and skinning native Linden meshes…");
  document.querySelector("#load").disabled = true;
  document.querySelector("#load-default").disabled = true;
  try {
    if (sessionId) await fetch(`${api}/api/sessions/${sessionId}`, { method: "DELETE" });
    const response = await fetch(`${api}/api/sessions`, { method: "POST", body });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Import failed");
    sessionId = result.session_id;
    requestVersion++;
    renderControls(result.parameters);
    showPreview(result.preview, true);
    const missing = result.missing_morphs.length;
    const missingMeshes = result.missing_meshes.length;
    diagnostics.hidden = missing === 0 && missingMeshes === 0;
    diagnostics.innerHTML = missing || missingMeshes
      ? `<h3>Incomplete source set</h3><p>${missing} Morph records and ${missingMeshes} mesh references are unavailable in the selected files. Missing targets are not exposed as sliders.</p>`
      : "";
    setStatus(`Loaded ${result.mesh_files.length} meshes · ${result.preview.vertex_count.toLocaleString()} vertices · native skinning`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    document.querySelector("#load").disabled = false;
    document.querySelector("#load-default").disabled = false;
  }
}

document.querySelector("#load").addEventListener("click", async () => {
  const meshFiles = [...document.querySelector("#mesh").files];
  const lad = document.querySelector("#lad").files[0];
  const skeleton = document.querySelector("#skeleton").files[0];
  await importAvatar(meshFiles, lad, skeleton);
});

async function loadBuiltInAvatar() {
  setStatus("Loading built-in Linden Head from local app assets…");
  document.querySelector("#load-default").disabled = true;
  try {
    const manifestResponse = await fetch(`${api}/api/default-avatar`);
    if (!manifestResponse.ok) {
      throw new Error(`Default avatar request failed (HTTP ${manifestResponse.status})`);
    }
    const manifest = await manifestResponse.json();
    if (!manifest.available) {
      const missing = (manifest.missing || []).join(", ") || "unknown assets";
      diagnostics.hidden = false;
      diagnostics.innerHTML = "";
      const heading = document.createElement("h3");
      heading.textContent = "Official Linden avatar could not be prepared";
      const detail = document.createElement("p");
      detail.textContent = `Missing: ${missing}. The bundled asset set is incomplete. Reinstall or rebuild from a complete source checkout; no runtime download is attempted. You can also load matching custom files under Advanced Import.`;
      diagnostics.append(heading, detail);
      throw new Error(`Built-in avatar unavailable: ${missing}`);
    }
    diagnostics.hidden = true;
    const base = manifest.asset_base;
    const fetchAsset = async name => {
      const response = await fetch(`${base}/${name}`);
      if (!response.ok) throw new Error(`Cannot load bundled asset: ${name}`);
      return new File([await response.blob()], name);
    };
    const meshes = await Promise.all(manifest.meshes.map(fetchAsset));
    const [lad, skeleton] = await Promise.all([
      fetchAsset(manifest.avatar_lad),
      fetchAsset(manifest.skeleton),
    ]);
    await importAvatar(meshes, lad, skeleton);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    document.querySelector("#load-default").disabled = false;
  }
}


document.querySelector("#auto-rig").addEventListener("click", async () => {
  const mesh = document.querySelector("#rig-mesh").files[0];
  const blenderPath = document.querySelector("#blender-path").value.trim();
  const rigStatus = document.querySelector("#rigging-status");
  const button = document.querySelector("#auto-rig");
  if (!mesh) {
    rigStatus.textContent = "Choose a mesh file first.";
    return;
  }
  const body = new FormData();
  body.append("mesh", mesh);
  body.append("blender_executable", blenderPath);
  button.disabled = true;
  rigStatus.textContent = "Running Blender in background: importing mesh, building Linden skeleton and calculating automatic weights…";
  try {
    const response = await fetch(`${api}/api/rigging/auto`, { method: "POST", body });
    if (!response.ok) {
      let detail = `Auto-rig failed (HTTP ${response.status})`;
      try {
        const result = await response.json();
        detail = result.detail || detail;
      } catch {}
      throw new Error(detail);
    }
    const blob = await response.blob();
    if (blob.size < 512) throw new Error("The exported DAE is unexpectedly small.");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "slhead_rigged.dae";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    rigStatus.textContent = `Rigged DAE exported (${(blob.size / 1024).toFixed(1)} KiB). Verify deformation and SL upload before use.`;
    setStatus("Automatic Linden rigging complete · DAE downloaded");
  } catch (error) {
    rigStatus.textContent = error.message;
    setStatus(error.message, true);
  } finally {
    button.disabled = false;
  }
});

document.querySelector("#load-default").addEventListener("click", loadBuiltInAvatar);
loadBuiltInAvatar();


if (typeof window !== "undefined") {
  // Read-only diagnostics for browser-level smoke tests and support reports.
  Object.defineProperty(window, "__SLHEAD_DEBUG__", {
    configurable: false,
    value: Object.freeze({
      get meshCount() { return meshGroup.children.length; },
      get sessionReady() { return Boolean(sessionId); },
      get vertexCount() {
        return meshGroup.children.reduce((sum, mesh) => sum + (mesh.geometry.getAttribute("position")?.count || 0), 0);
      },
      get geometryChecksum() {
        let checksum = 0;
        for (const mesh of meshGroup.children) {
          const array = mesh.geometry.getAttribute("position")?.array || [];
          for (let i = 0; i < array.length; i++) checksum += array[i] * array[i] * (1 + (i % 11));
        }
        return checksum;
      },
      get meshInfo() {
        return meshGroup.children.map(mesh => {
          const box = new THREE.Box3().setFromObject(mesh);
          return {
            name: mesh.name,
            position: mesh.position.toArray(),
            rotation: mesh.rotation.toArray(),
            scale: mesh.scale.toArray(),
            min: box.min.toArray(),
            max: box.max.toArray(),
            size: box.getSize(new THREE.Vector3()).toArray(),
          };
        });
      },
      get camera() {
        return {
          position: camera.position.toArray(),
          target: orbit.target.toArray(),
          groupPosition: meshGroup.position.toArray(),
          groupRotation: meshGroup.rotation.toArray(),
        };
      },
      get bounds() {
        const bounds = new THREE.Box3().setFromObject(meshGroup);
        return {
          min: bounds.min.toArray(),
          max: bounds.max.toArray(),
          size: bounds.getSize(new THREE.Vector3()).toArray(),
        };
      },
    }),
  });
}

const textureInput = document.querySelector("#texture");
textureInput.addEventListener("change", () => {
  const file = textureInput.files[0];
  if (!file) return;
  if (activeTextureUrl) URL.revokeObjectURL(activeTextureUrl);
  activeTextureUrl = URL.createObjectURL(file);
  new THREE.TextureLoader().load(activeTextureUrl, texture => {
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.flipY = true;
    material.map?.dispose();
    material.map = texture;
    material.needsUpdate = true;
  }, undefined, error => setStatus(`Texture load failed: ${error.message}`, true));
});

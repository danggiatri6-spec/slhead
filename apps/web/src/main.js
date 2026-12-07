import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import "./style.css";

const api = import.meta.env.VITE_SLHEAD_API || "http://127.0.0.1:8000";
const status = document.querySelector("#status");
const controlsRoot = document.querySelector("#controls");
const count = document.querySelector("#count");
const diagnostics = document.querySelector("#diagnostics");
let sessionId = null;
let parameterValues = {};
let geometry = null;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x171b22);
const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 1000);
camera.position.set(0, 0, 2.4);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.querySelector("#viewer").appendChild(renderer.domElement);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x667080, 2));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
keyLight.position.set(2, 3, 4);
scene.add(keyLight);
const material = new THREE.MeshStandardMaterial({ color: 0xc8a88e, roughness: 0.82, metalness: 0, side: THREE.DoubleSide });
const meshObject = new THREE.Mesh(new THREE.BufferGeometry(), material);
scene.add(meshObject);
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
renderer.setAnimationLoop(() => { orbit.update(); renderer.render(scene, camera); });

function setStatus(message, error = false) {
  status.textContent = message;
  status.classList.toggle("error", error);
}

function showPreview(data) {
  const positions = new Float32Array(data.positions.flat());
  const indices = data.faces.flat();
  if (geometry) geometry.dispose();
  geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (data.uvs?.length) geometry.setAttribute("uv", new THREE.Float32BufferAttribute(data.uvs.flat(), 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  const center = geometry.boundingBox.getCenter(new THREE.Vector3());
  geometry.translate(-center.x, -center.y, -center.z);
  meshObject.geometry = geometry;
  const size = geometry.boundingBox.getSize(new THREE.Vector3()).length();
  camera.position.set(0, 0, Math.max(size * 1.65, 0.5));
  orbit.target.set(0, 0, 0);
  orbit.update();
}

function renderControls(parameters) {
  controlsRoot.replaceChildren();
  count.textContent = `${parameters.length} available`;
  if (!parameters.length) {
    controlsRoot.innerHTML = '<p class="empty">No editable avatar_lad Morphs were found for this mesh.</p>';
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

let updateTimer = null;
function scheduleMorphUpdate() {
  clearTimeout(updateTimer);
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
      showPreview(result);
    } catch (error) { setStatus(error.message, true); }
  }, 90);
}

document.querySelector("#load").addEventListener("click", async () => {
  const mesh = document.querySelector("#mesh").files[0];
  const lad = document.querySelector("#lad").files[0];
  const skeleton = document.querySelector("#skeleton").files[0];
  if (!mesh || !lad || !skeleton) {
    setStatus("Select all three source files", true);
    return;
  }
  const body = new FormData();
  body.append("mesh", mesh);
  body.append("avatar_lad", lad);
  body.append("skeleton", skeleton);
  setStatus("Parsing Linden source data…");
  document.querySelector("#load").disabled = true;
  try {
    if (sessionId) await fetch(`${api}/api/sessions/${sessionId}`, { method: "DELETE" });
    const response = await fetch(`${api}/api/sessions`, { method: "POST", body });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Import failed");
    sessionId = result.session_id;
    parameterValues = {};
    renderControls(result.parameters);
    showPreview(result.preview);
    const missing = result.missing_morphs.length;
    diagnostics.hidden = missing === 0 && result.missing_meshes.length === 0;
    diagnostics.innerHTML = missing
      ? `<h3>Unavailable Morphs</h3><p>${missing} declared Morphs are not present in this mesh. They are excluded from the controls.</p>`
      : "";
    setStatus(`Loaded ${result.mesh_file} · ${result.preview.vertex_count.toLocaleString()} vertices`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    document.querySelector("#load").disabled = false;
  }
});

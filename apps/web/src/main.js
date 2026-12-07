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
const scene = new THREE.Scene();
const meshGroup = new THREE.Group();
scene.add(meshGroup);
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

function showPreview(data, fitCamera = false) {
  for (const child of [...meshGroup.children]) {
    meshGroup.remove(child);
    child.geometry.dispose();
  }
  for (const item of data.meshes || []) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(item.positions.flat(), 3));
    if (item.uvs?.length) geometry.setAttribute("uv", new THREE.Float32BufferAttribute(item.uvs.flat(), 2));
    geometry.setIndex(item.faces.flat());
    // Recompute normals after Morph and skin deformation; this keeps lighting
    // consistent with the deformed surface even when LLM normal deltas exist.
    geometry.computeVertexNormals();
    const object = new THREE.Mesh(geometry, material);
    object.name = item.mesh_file;
    meshGroup.add(object);
  }
  if (fitCamera && meshGroup.children.length) {
    meshGroup.position.set(0, 0, 0);
    const bounds = new THREE.Box3().setFromObject(meshGroup);
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3()).length();
    meshGroup.position.sub(center);
    camera.position.set(0, 0, Math.max(size * 1.65, 0.5));
    orbit.target.set(0, 0, 0);
    orbit.update();
  }
}


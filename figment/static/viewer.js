import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const BACKDROP = 0x3a3e44;
// The ball shows the light's direction at a fixed radius, so it stays in view however far away the light is.
const HANDLE = 0.6;
const rad = THREE.MathUtils.degToRad, deg = THREE.MathUtils.radToDeg;

export class Viewer {
  constructor(host) {
    this.host = host;
    this.flags = { wire: false, clay: false, spin: false };
    this.clay = new THREE.MeshStandardMaterial({ color: 0xb9b4aa, roughness: 0.75, side: THREE.DoubleSide });
    this.onLightMoved = () => {};
    this.lit = null;
  }

  start() {
    if (this.renderer) return;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.host.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKDROP);
    this.scene.environment = new THREE.PMREMGenerator(this.renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotateSpeed = 2.5;
    this.buildLights();
    this.watchDrag();
    let then = performance.now();
    this.renderer.setAnimationLoop(now => {
      const dt = Math.min(0.1, (now - then) / 1000);
      then = now;
      if (this.host.hidden) return;
      this.controls.autoRotate = this.flags.spin;
      this.controls.update();
      if (this.lit?.orbit && !this.dragging) this.moveLight(this.lit.azimuth + this.lit.speed * dt, this.lit.elevation, false);
      this.renderer.render(this.scene, this.camera);
    });
    if (this.lit) this.light(this.lit);
  }

  // ---- lighting. Models are scaled so their longest side is 1, which is what distances are measured in.

  buildLights() {
    this.key = new THREE.SpotLight(0xffffff, 0, 0, rad(50), 0.6, 2);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.camera.near = 0.05;
    this.key.shadow.camera.far = 8;
    this.key.shadow.normalBias = 0.004;
    this.key.shadow.bias = -0.0004;
    this.rim = new THREE.DirectionalLight(0xffffff, 0);
    this.floor = new THREE.Mesh(new THREE.CircleGeometry(4, 64), new THREE.ShadowMaterial({ opacity: 0.45 }));
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.receiveShadow = true;
    this.ball = new THREE.Mesh(new THREE.SphereGeometry(0.02, 24, 16), new THREE.MeshBasicMaterial({ toneMapped: false, depthTest: false, transparent: true }));
    this.ball.renderOrder = 10;
    this.halo = new THREE.Mesh(new THREE.SphereGeometry(0.034, 24, 16), new THREE.MeshBasicMaterial({ toneMapped: false, depthTest: false, transparent: true, opacity: 0.25 }));
    this.halo.renderOrder = 9;
    this.ball.add(this.halo);
    this.rig = new THREE.Group();
    this.rig.add(this.key, this.key.target, this.rim, this.rim.target, this.floor, this.ball);
    this.rig.visible = false;
    this.scene.add(this.rig);
  }

  /** Apply lighting settings, or null for the plain viewer. */
  light(values) {
    this.lit = values && { ...values };
    if (!this.renderer) return;
    this.rig.visible = !!values;
    this.scene.background.set(values ? values.backdrop : BACKDROP);
    this.scene.environmentIntensity = values ? values.ambient : 1;
    this.renderer.toneMappingExposure = values ? values.exposure : 1;
    if (!values) return;
    this.key.color.set(values.colour);
    this.ball.material.color.set(values.colour);
    this.halo.material.color.set(values.colour);
    this.ball.visible = values.marker;
    this.key.castShadow = this.floor.visible = values.shadows;
    this.key.shadow.radius = values.softness;
    this.rim.intensity = values.rim;
    this.placeLight();
  }

  moveLight(azimuth, elevation, byHand) {
    this.lit.azimuth = THREE.MathUtils.euclideanModulo(azimuth + 180, 360) - 180;
    this.lit.elevation = THREE.MathUtils.clamp(elevation, -85, 85);
    this.placeLight();
    this.onLightMoved(this.lit.azimuth, this.lit.elevation, byHand);
  }

  placeLight() {
    const { azimuth, elevation, distance, brightness } = this.lit, e = rad(elevation), a = rad(azimuth);
    const dir = new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
    const centre = this.controls.target;
    this.key.position.copy(centre).addScaledVector(dir, distance);
    this.key.target.position.copy(centre);
    // inverse-square falloff, scaled so moving the light changes the shading rather than the overall exposure
    this.key.intensity = brightness * distance * distance;
    this.key.angle = Math.min(rad(80), Math.atan(0.75 / distance) + 0.12);
    this.rim.position.copy(centre).addScaledVector(new THREE.Vector3(-dir.x, Math.max(0.35, dir.y), -dir.z), 3);
    this.rim.target.position.copy(centre);
    this.ball.position.copy(centre).addScaledVector(dir, HANDLE);
    this.floor.position.set(centre.x, this.bottom ?? 0, centre.z);
  }

  watchDrag() {
    const canvas = this.renderer.domElement, ray = new THREE.Raycaster(), hit = new THREE.Vector3();
    const aim = e => {
      const r = canvas.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), this.camera);
    };
    const near = e => {
      if (!this.rig.visible || !this.ball.visible) return false;
      const r = canvas.getBoundingClientRect(), p = this.ball.position.clone().project(this.camera);
      return p.z < 1 && Math.hypot((p.x + 1) / 2 * r.width - (e.clientX - r.left), (1 - p.y) / 2 * r.height - (e.clientY - r.top)) < 24;
    };
    canvas.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !near(e)) return;
      e.stopImmediatePropagation();
      canvas.setPointerCapture(e.pointerId);
      const c = this.controls.target;
      // which half of its sphere the light is on: facing us, or round the back
      this.behind = this.ball.position.clone().sub(c).dot(this.camera.position.clone().sub(c)) < HANDLE ** 2;
      this.outside = false;
      this.dragging = true;
    }, true);
    canvas.addEventListener('pointermove', e => {
      if (!this.dragging) { canvas.style.cursor = near(e) ? 'grab' : ''; return; }
      e.stopImmediatePropagation();
      canvas.style.cursor = 'grabbing';
      aim(e);
      const c = this.controls.target;
      const mid = ray.ray.closestPointToPoint(c, new THREE.Vector3()), off = mid.distanceTo(c);
      if (off >= HANDLE) {
        this.outside = true;
        hit.copy(mid);
      } else {
        if (this.outside) { this.behind = !this.behind; this.outside = false; }
        const half = Math.sqrt(HANDLE ** 2 - off ** 2);
        hit.copy(mid).addScaledVector(ray.ray.direction, this.behind ? half : -half);
      }
      const d = hit.sub(c).normalize();
      this.moveLight(deg(Math.atan2(d.x, d.z)), deg(Math.asin(THREE.MathUtils.clamp(d.y, -1, 1))), true);
    }, true);
    for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, e => {
      if (!this.dragging) return;
      e.stopImmediatePropagation();
      this.dragging = false;
      canvas.style.cursor = '';
    }, true);
  }

  // ---- models

  resize() {
    if (!this.renderer || !this.host.clientWidth) return;
    this.renderer.setSize(this.host.clientWidth, this.host.clientHeight);
    this.camera.aspect = this.host.clientWidth / this.host.clientHeight;
    this.camera.updateProjectionMatrix();
  }

  async load(src) {
    this.start();
    const ticket = this.ticket = {};
    const gltf = await new GLTFLoader().loadAsync(src);
    if (ticket !== this.ticket) return this.dispose(gltf.scene);
    this.put(gltf.scene);
  }

  /** A binary STL in mm, Z up. parts: triangle counts of the figure, added material and base, in file order. */
  async loadStl(src, thin, parts) {
    this.start();
    const ticket = this.ticket = {};
    const data = new DataView(await (await fetch(src)).arrayBuffer());
    if (ticket !== this.ticket) return;
    const n = data.getUint32(80, true), pos = new Float32Array(n * 9), normal = new Float32Array(n * 9);
    for (let i = 0; i < n; i++) for (let k = 0; k < 9; k++) {
      pos[i * 9 + k] = data.getFloat32(84 + i * 50 + 12 + k * 4, true);
      normal[i * 9 + k] = data.getFloat32(84 + i * 50 + (k % 3) * 4, true);
    }
    const root = new THREE.Group(), turn = new THREE.Group();
    turn.rotation.x = -Math.PI / 2;
    let from = 0;
    for (const [i, count] of (parts || [n]).entries()) {
      if (!count) continue;
      const m = new THREE.BufferGeometry();
      m.setAttribute('position', new THREE.BufferAttribute(pos.subarray(from * 9, (from + count) * 9), 3));
      m.setAttribute('normal', new THREE.BufferAttribute(normal.subarray(from * 9, (from + count) * 9), 3));
      const paint = this.clay.clone();
      if (i === 1) paint.color.set(0xe08a2e);
      turn.add(new THREE.Mesh(m, paint));
      from += count;
    }
    for (const [points, colour, size] of [[thin.tips, 0xe2c14b, 3], [thin.weak, 0xff3b30, 4]]) {
      if (!points?.length) continue;
      const p = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(points.flat()), 3));
      turn.add(new THREE.Points(p, new THREE.PointsMaterial({ color: colour, size, sizeAttenuation: false, depthTest: false, transparent: true, toneMapped: false })));
    }
    root.add(turn);
    this.put(root);
  }

  put(root) {
    this.resize();
    if (this.model) { this.scene.remove(this.model); this.dispose(this.model); }
    const box = new THREE.Box3().setFromObject(root), longest = Math.max(...box.getSize(new THREE.Vector3()).toArray());
    this.model = root;
    root.scale.multiplyScalar(1 / longest);
    root.traverse(o => {
      if (!o.isMesh) return;
      o.userData.original = o.material;
      o.castShadow = o.receiveShadow = true;
    });
    this.scene.add(root);
    root.updateMatrixWorld(true);
    box.setFromObject(root);
    const size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3());
    const far = Math.max(size.y, size.x / this.camera.aspect) / 2 / Math.tan(rad(17.5)) * 1.2 + size.z / 2;
    this.bottom = box.min.y;
    this.controls.target.copy(mid);
    this.camera.position.set(mid.x + far * 0.35, mid.y + size.y * 0.1, mid.z + far * 0.94);
    this.apply();
    if (this.lit) this.placeLight();
  }

  dispose(root) {
    root.traverse(o => {
      if (!o.geometry) return;
      o.geometry.dispose();
      const m = o.userData.original || o.material;
      for (const v of Object.values(m)) if (v?.isTexture) v.dispose();
      m.dispose();
    });
  }

  apply() {
    this.model?.traverse(o => {
      if (!o.isMesh) return;
      o.material = this.flags.clay ? this.clay : o.userData.original;
      o.material.wireframe = this.flags.wire;
    });
  }

  toggle(name) {
    this.flags[name] = !this.flags[name];
    this.apply();
    return this.flags[name];
  }
}

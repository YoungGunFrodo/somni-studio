// The workspace inside the 3D brain (docs/sentient-design.md, 7). Each center is a cloud of light placed where its
// work happens, and every animation is something that really happened, pushed by the server as it happened:
//   * workspace.tick (each look): every center that offered something sends a spark to the stage, sized by how much
//     it matters; the center holding the stage keeps a thread to it, as strong as its hold (it fades as it fades).
//   * workspace.broadcast (a new winner): the stage flares and a wave goes out to every center.
//   * workspace.primed: memories that came to mind by meaning light up, a spark from Memory to each.
//   * chat.start with the awareness note on, or the mind starting a thought while something holds the stage: what is
//     on the stage travels into the model's input.
//   * Primed recall on: a standing thread from the stage to the recall hub (off: none, because there is no such path).
// Nothing else moves except a slow drift of each cloud's particles. Click a cloud or its name for that center.

import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

const CENTERS = {
  senses: ["Senses", 0x7aa2ff],
  body: ["Body", 0x4fd6a0],
  drives: ["Wants", 0xffb86b],
  affect: ["Feelings", 0xff7aa8],
  memory: ["Memory", 0xb796ff],
  people: ["People", 0xffd36b],
  habits: ["Habits", 0x8be9fd],
  jobs: ["Time", 0xc0c6d8],
};
const PARTICLES = 320;
const CLOUD_R = 15;               // world units (the expert strands are about this wide)
const REST = 0.22;
const FALL = 0.5;                 // per second, a cloud's glow settling back

function softTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.25, "rgba(255,255,255,0.6)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function gaussian() {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export class Regions {
  /** Called with a center's id when the user clicks its cloud or its name. */
  onPick = null;
  #group = new THREE.Group();
  #clouds = new Map();
  #stage;
  #stagePos = new THREE.Vector3(-130, 35, 0);
  #recall = new THREE.Vector3(-60, 0, 0);
  #input = new THREE.Vector3(-200, -140, 0);
  #caption;
  #captionObj;
  #thread;
  #recallThread;
  #effects;
  #view;
  #texture = softTexture();
  #active = false;
  #pulse = 0;
  #strength = 0;
  #held = null;
  #focus = null;
  #note = false;
  #time = 0;
  #lastTick = 0;

  constructor(stage, effects, view) {
    this.#effects = effects;
    this.#view = view;
    stage.scene.add(this.#group);
    this.#group.visible = false;
    for (const [id, [label, colour]] of Object.entries(CENTERS)) this.#clouds.set(id, this.#cloud(id, label, colour));
    this.#stage = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.#texture, color: 0xcfd8ff, transparent: true,
      depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false, opacity: 0.5 }));
    this.#group.add(this.#stage);
    const stageTag = document.createElement("div");
    stageTag.className = "region-label region-stage";
    stageTag.textContent = "Stage";
    stageTag.title = "What holds Somni's attention: what every center competes for";
    const stageLabel = new CSS2DObject(stageTag);
    stageLabel.position.set(0, 0.45, 0);
    this.#stage.add(stageLabel);
    this.#stageTag = stageTag;
    this.#caption = document.createElement("div");
    this.#caption.className = "region-caption";
    this.#captionObj = new CSS2DObject(this.#caption);
    this.#group.add(this.#captionObj);
    this.#thread = this.#line(0xffffff);
    this.#recallThread = this.#line(0xb796ff);
    stage.onTick((dt) => this.#tick(dt));
  }

  #stageTag;

  #line(colour) {
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.AdditiveBlending, toneMapped: false }));
    line.frustumCulled = false;
    this.#group.add(line);
    return line;
  }

  #cloud(id, label, colour) {
    const pos = new Float32Array(PARTICLES * 3);
    const col = new Float32Array(PARTICLES * 3);
    const base = new THREE.Color(colour);
    const shell = id === "memory";                  // Memory wraps around the recall hub: a shell, not a ball
    for (let i = 0; i < PARTICLES; i++) {
      const v = new THREE.Vector3(gaussian(), gaussian() * 0.8, gaussian());
      if (shell) v.setLength(CLOUD_R * (1.1 + 0.15 * gaussian()));
      else v.multiplyScalar(CLOUD_R * 0.42);
      pos.set([v.x, v.y, v.z], i * 3);
      const c = base.clone().offsetHSL((Math.random() - 0.5) * 0.04, 0, (Math.random() - 0.5) * 0.25);
      col.set([c.r, c.g, c.b], i * 3);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const points = new THREE.Points(geo, new THREE.PointsMaterial({ map: this.#texture, size: 3.4, vertexColors: true,
      transparent: true, opacity: 0.5, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
      sizeAttenuation: true }));
    points.frustumCulled = false;
    const hit = new THREE.Mesh(new THREE.SphereGeometry(CLOUD_R * 1.15, 12, 8),
      new THREE.MeshBasicMaterial({ visible: false }));
    hit.userData.center = id;
    points.add(hit);
    const tag = document.createElement("div");
    tag.className = "region-label";
    tag.textContent = label;
    tag.style.color = `#${colour.toString(16).padStart(6, "0")}`;
    tag.title = `${label}: click to see what it is doing`;
    tag.addEventListener("click", (e) => {
      e.stopPropagation();
      this.onPick?.(id);
    });
    const text = new CSS2DObject(tag);
    text.position.set(0, CLOUD_R * (shell ? 1.6 : 1.15), 0);
    points.add(text);
    this.#group.add(points);
    return { id, points, hit, tag, colour, level: REST, spin: 0.08 + Math.random() * 0.08, offering: [] };
  }

  /** Place the clouds where their work happens, from the graph's own nodes. */
  setFrame() {
    const at = (id) => this.#view.positionOf(id);
    const input = at("brain:embed") ?? new THREE.Vector3(-200, -140, 0);
    const output = at("brain:head") ?? new THREE.Vector3(-200, 140, 0);
    const recall = at("hub:recall") ?? new THREE.Vector3(-60, 0, 0);
    const tools = at("hub:tools") ?? new THREE.Vector3(-130, 130, 0);
    const people = at("tag:people") ?? at("tag:the-user") ?? recall.clone().add(new THREE.Vector3(140, -30, 0));
    const towerMid = input.clone().lerp(output, 0.5);
    this.#stagePos.set((input.x + recall.x) / 2 + 5, recall.y + 38, recall.z);
    const away = people.clone().sub(recall).setY(0).normalize().multiplyScalar(CLOUD_R * 2.2);
    const place = {
      senses: input.clone().add(new THREE.Vector3(62, -12, 22)),       // where happenings come in
      body: towerMid.clone().add(new THREE.Vector3(-58, 18, 0)),        // beside the model it reads
      affect: this.#stagePos.clone().add(new THREE.Vector3(-5, -62, 28)),
      drives: this.#stagePos.clone().add(new THREE.Vector3(62, 38, 16)),
      memory: recall.clone(),                                           // wrapped around recall
      people: people.clone().add(away).add(new THREE.Vector3(0, -14, 0)),
      habits: tools.clone().add(new THREE.Vector3(48, 22, 0)),          // routines run tools
      jobs: tools.clone().add(new THREE.Vector3(96, -8, 0)),            // scheduled jobs run tools
    };
    for (const [id, p] of Object.entries(place)) this.#clouds.get(id).points.position.copy(p);
    this.#stage.position.copy(this.#stagePos);
    this.#captionObj.position.copy(this.#stagePos).add(new THREE.Vector3(0, -CLOUD_R * 1.3, 0));
    this.#recall = recall;
    this.#input = input;
  }

  set active(on) {
    this.#active = !!on;
    this.#group.visible = this.#active;
    for (const c of this.#clouds.values()) c.tag.hidden = !this.#active;
    this.#stageTag.hidden = !this.#active;
    this.#caption.hidden = !this.#active;
  }

  get active() {
    return this.#active;
  }

  /** The center under the pointer (raycaster already set from the camera), or null. */
  pick(raycaster) {
    if (!this.#active) return null;
    const hit = raycaster.intersectObjects([...this.#clouds.values()].map((c) => c.hit), false)[0];
    return hit ? hit.object.userData.center : null;
  }

  /** workspace.tick: one look, as it happened. */
  tick(e) {
    this.#lastTick = performance.now();
    if (!this.#active) this.active = true;
    const best = new Map();
    for (const c of this.#clouds.values()) c.offering = [];
    for (const p of e.proposals ?? []) {
      const c = this.#clouds.get(p.center);
      if (!c) continue;
      c.offering.push(p.content);
      best.set(p.center, Math.max(best.get(p.center) ?? 0, p.salience));
    }
    let k = 0;
    for (const [id, s] of best) {
      const c = this.#clouds.get(id);
      c.level = Math.max(c.level, 0.35 + 0.65 * s);
      this.#effects.spark(c.points.position, this.#stagePos, c.colour, { delay: 0.08 * k++, seconds: 0.9,
        size: 5 + 12 * s });
    }
    for (const c of this.#clouds.values()) {
      c.tag.title = `${c.tag.textContent}: ${c.offering[0] ?? "nothing to offer right now"} (click for more)`;
    }
    this.#focus = e.focus;
    this.#strength = e.strength ?? 0;
    this.#held = e.focus ? this.#clouds.get(e.focus.center) ?? null : null;
    this.#note = !!e.note;
    this.#recallThread.material.opacity = e.priming ? 0.22 : 0;
    const text = e.focus?.content ?? "";
    this.#caption.textContent = text ? (text.length > 90 ? `${text.slice(0, 88)}…` : text) : "";
    this.#caption.style.opacity = String(0.35 + 0.65 * Math.min(1, this.#strength));
  }

  /** workspace.broadcast: a new winner flares and the stage sends it to every center. */
  broadcast(event) {
    if (!this.#active) return;
    const from = this.#clouds.get(event?.item?.center);
    if (from) from.level = 1;
    let k = 0;
    for (const c of this.#clouds.values()) {
      if (c === from) continue;
      this.#effects.spark(this.#stagePos, c.points.position, 0xffffff, { delay: 0.25 + 0.03 * k++, seconds: 0.8,
        size: 9 });
      c.level = Math.max(c.level, 0.5);
    }
    this.#pulse = 1;
  }

  /** workspace.primed: the memories that came to mind light up. */
  primed(e) {
    if (!this.#active) return;
    const mem = this.#clouds.get("memory");
    mem.level = Math.max(mem.level, 0.8);
    (e.memories ?? []).slice(0, 8).forEach((m, k) => {
      const id = `mem:${m.id}`;
      const to = this.#view.positionOf(id);
      if (!to) return;
      this.#effects.spark(mem.points.position, to, mem.colour, { delay: 0.1 * k, seconds: 1.0, size: 7 });
      setTimeout(() => this.#view.pulse(id, 1.4), 1000 + 100 * k);
    });
  }

  /** What is on the stage going into the model's input: an answer with the awareness note, or a thought. */
  intoModel(kind) {
    if (!this.#active || !this.#focus) return;
    if (kind === "chat" && !this.#note) return;
    this.#effects.spark(this.#stagePos, this.#input, 0xffe7a3, { seconds: 1.1, size: 14 });
    this.#pulse = Math.max(this.#pulse, 0.6);
  }

  #tick(dt) {
    if (!this.#active) return;
    if (performance.now() - this.#lastTick > 15000) {      // no looks for a while: the workspace is off
      this.active = false;
      return;
    }
    this.#time += dt;
    this.#pulse = Math.max(0, this.#pulse - dt * 0.9);
    const s = this.#held ? Math.min(1, this.#strength) : 0;
    this.#stage.scale.setScalar(CLOUD_R * (1.2 + 1.2 * s + 1.4 * this.#pulse));
    this.#stage.material.opacity = 0.25 + 0.45 * s + 0.3 * this.#pulse;
    for (const c of this.#clouds.values()) {
      c.level += (REST - c.level) * Math.min(1, FALL * dt);
      const held = c === this.#held;
      const level = held ? Math.max(c.level, 0.4 + 0.5 * s) : c.level;
      c.points.material.opacity = 0.2 + 0.75 * level;
      c.points.material.size = 2.6 + 2.6 * level;
      c.points.rotation.y += c.spin * dt * (0.5 + level);
      c.points.scale.setScalar(0.9 + 0.25 * level);
    }
    if (this.#held) {
      this.#thread.geometry.setFromPoints([this.#stagePos, this.#held.points.position]);
      this.#thread.material.color.setHex(this.#held.colour);
      this.#thread.material.opacity = s * (0.55 + 0.25 * Math.sin(this.#time * 3));
    } else {
      this.#thread.material.opacity = 0;
    }
    this.#recallThread.geometry.setFromPoints([this.#stagePos, this.#recall]);
  }
}

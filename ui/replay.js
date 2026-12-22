"use strict";

const byId = id => document.getElementById(id);
const {config, clips} = motionData;
const views = document.querySelectorAll("[data-view]");
function highlightView(name) {
  views.forEach(button => button.setAttribute("aria-pressed", button.dataset.view === name));
}
const scene = new ArmScene(byId("scene"), () => highlightView(null));
views.forEach(button => button.onclick = () => {
  scene.setView(button.dataset.view);
  highlightView(button.dataset.view);
});

const levels = byId("levels");
levels.append(document.createElement("span"));
for (let i = 1; i <= 4; i++) {
  const heading = document.createElement("span");
  heading.textContent = "通道 " + i;
  levels.append(heading);
}
const meters = [];
for (let i = 0; i < config.section_count; i++) {
  const label = document.createElement("span");
  label.textContent = "第 " + (i + 1) + " 段";
  label.style.color = "rgb(" + COLORS[i].body + ")";
  label.style.lineHeight = "32px";
  levels.append(label);
  for (let channel = 0; channel < 4; channel++) {
    const meter = document.createElement("output");
    meter.style.setProperty("--tone", "rgba(" + COLORS[i].body + ",.65)");
    meters.push(meter);
    levels.append(meter);
  }
}

const seek = byId("seek");
const dt = config.control_dt_s;
let selected = 0;
let elapsed = 0;
let playing = true;
let previous = null;
let displayed = -1;

function render(index) {
  if (displayed === index) return;
  displayed = index;
  const clip = clips[selected];
  const nodes = clip.nodes[index];
  const lengths = Array(config.section_count).fill(0);
  for (let i = 0; i < nodes.length - 1; i++) {
    lengths[Math.floor(i / config.elements_per_segment)] += Math.hypot(...subtract(nodes[i + 1], nodes[i]));
  }
  scene.display(config, {
    nodes_m: nodes, element_rotations: clip.rotations[index],
    yaw_rotation: IDENTITY, swing_rotation: IDENTITY,
    max_length_ratio: config.max_length_ratio, section_lengths_m: lengths
  }, 0);
  seek.value = index;
  byId("time").textContent = (index * dt).toFixed(2) + " / " + (seek.max * dt).toFixed(2) + " s";
  document.querySelector("#tip p").textContent = nodes.at(-1).map((v, i) =>
    "XYZ"[i] + " " + (v * 1000).toFixed(1)).join("　");
  clip.activation[index].flat().forEach((value, i) => {
    meters[i].value = Math.round(value * 100);
    meters[i].style.setProperty("--fill", value * 100 + "%");
  });
}

function selectClip(index) {
  selected = index;
  elapsed = 0;
  displayed = -1;
  previous = null;
  byId("title").textContent = clips[index].name;
  seek.max = clips[index].nodes.length - 1;
  buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  render(0);
}

const buttons = clips.map((clip, index) => {
  const button = document.createElement("button");
  button.className = "button secondary";
  button.textContent = clip.name;
  button.onclick = () => {
    selectClip(index);
    setPlaying(true);
  };
  byId("clips").append(button);
  return button;
});

function setPlaying(value) {
  playing = value;
  previous = null;
  byId("play").textContent = playing ? "暂停" : "播放";
}
byId("play").onclick = () => setPlaying(!playing);
seek.oninput = () => {
  setPlaying(false);
  elapsed = Number(seek.value) * dt;
  render(Number(seek.value));
};

function tick(now) {
  if (playing) {
    if (previous !== null) elapsed += Math.min(now - previous, 100) * byId("speed").value / 1000;
    previous = now;
    if (elapsed >= clips[selected].nodes.length * dt) {
      selectClip(byId("cycle").checked ? (selected + 1) % clips.length : selected);
    } else {
      render(Math.floor(elapsed / dt));
    }
  }
  requestAnimationFrame(tick);
}
selectClip(0);
requestAnimationFrame(tick);

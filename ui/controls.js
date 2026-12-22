"use strict";

const select = selector => document.querySelector(selector);
const cameras = Array.from(document.querySelectorAll("[data-view]"));
const sectionTabs = select("#sections");
const sectionCountButtons = select("#section-count");
const segmentStyles = ["seg-one", "seg-two", "seg-three", "seg-four"];
const scene = new ArmScene(select("#scene"), () => {
  cameras.forEach(button => button.setAttribute("aria-pressed", "false"));
});
const play = select("#play");
const reset = select("#reset");
const preset = select("#preset");
const gravityPreset = select("#gravity-preset");
const upperBendPreset = select("#upper-bend-preset");
const status = select("#status");
const error = select("#error");
const sceneMessage = select("#scene-message");
const angles = [0, 0, 0];
const arm = [];
const angleControls = [];
const channelControls = [];

let config = null;
let section = 0;
let mode = "connecting";
let timer = null;
let inFlight = null;
let materialControl = null;
let modulusMpa = null;
let bendingScales = [];
let sectionMassKg = null;
let maxLengthRatio = null;

async function request(path, payload) {
  const options = {signal: AbortSignal.timeout(12000), cache: "no-store"};
  if (payload !== undefined) {
    options.method = "POST";
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw Object.assign(new Error(data.error || `HTTP ${response.status}`), {status: response.status});
  }
  return data;
}

function setMode(value) {
  mode = value;
  const labels = {
    connecting: ["idle", "连接中", "运行"],
    ready: ["idle", "已暂停", "运行"],
    running: ["live", "正在运行", "暂停"],
    resetting: ["idle", "复位中", "运行"],
    switching: ["idle", "切换中", "运行"],
    error: ["error", "连接中断", "重连"],
  };
  const [kind, label, action] = labels[value];
  status.dataset.state = kind;
  status.textContent = label;
  play.textContent = action;
  const busy = ["connecting", "resetting", "switching"].includes(value);
  play.disabled = busy;
  reset.disabled = !config || busy;
  preset.disabled = !config || busy || value === "error";
  gravityPreset.disabled = preset.disabled;
  upperBendPreset.disabled = preset.disabled;
  for (const button of sectionCountButtons.children) button.disabled = preset.disabled;
}

function showError(cause) {
  setMode("error");
  error.textContent = cause.message;
  error.hidden = false;
  sceneMessage.hidden = Boolean(config);
  sceneMessage.textContent = "连接中断";
}

function readout(value) {
  return (Math.round(value * 10) / 10).toFixed(1);
}

function display(state, duration = 0) {
  scene.display(config, state, duration);
  sceneMessage.hidden = true;
  const {tip_position_m: tip, section_lengths_m: lengths, angles_deg: actual} = state;
  ["x", "y", "z"].forEach((axis, i) => {
    select(`#tip-${axis}`).textContent = readout(tip[i] * 1000);
    angleControls[i].actual.textContent = `${readout(actual[i])}°`;
  });
  lengths.forEach((length, i) => {
    select(`#length-${i + 1}`).textContent = readout(length * 1000);
  });
  const mass = state.section_mass_kg * config.section_count;
  const freeLength = 1000 * config.segment_length_m * state.max_length_ratio;
  select("#mass-and-length").textContent = `总质量 ${mass.toFixed(2)} kg · 满输入自由长度 ${freeLength.toFixed(2)} mm/段`;
  select("#time").textContent = readout(state.time_s);
}

function slider({id, title, min, max, step, unit: suffix, onChange, value}) {
  const top = document.createElement("div");
  top.className = "control-top";
  const label = document.createElement("label");
  label.htmlFor = id;
  label.textContent = title;
  const box = document.createElement("span");
  box.className = "number-wrap";
  const number = document.createElement("input");
  const range = document.createElement("input");
  range.type = "range";
  range.className = "range";
  range.id = id;
  number.type = "number";
  number.className = "number";
  number.setAttribute("aria-label", `${title}目标值 (${suffix})`);
  for (const input of [number, range]) {
    input.min = min;
    input.max = max;
    input.step = step;
  }
  box.append(number, suffix);
  top.append(label, box);

  function set(next) {
    value = clamp(next, min, max);
    range.value = value;
    number.value = value;
    range.style.setProperty("--progress", `${100 * (value - min) / (max - min)}%`);
  }
  range.addEventListener("input", () => {
    set(range.valueAsNumber);
    onChange(value);
  });
  number.addEventListener("change", () => {
    set(Number.isFinite(number.valueAsNumber) ? number.valueAsNumber : value);
    onChange(value);
  });
  number.addEventListener("keydown", event => {
    if (event.key === "Enter") number.blur();
  });
  set(value);
  return {top, range, set};
}

function initAngles() {
  const titles = ["角 1 · Z 轴回转", "角 2 · 前后摆动", "角 3 · 软臂自转"];
  const signs = [["左", "右"], ["后", "前"], ["左", "右"]];
  const parent = select("#angles");
  parent.replaceChildren();
  angleControls.length = 0;
  config.angle_limits_deg.forEach((limit, i) => {
    const row = document.createElement("div");
    row.className = "angle-row";
    const control = slider({
      id: `angle-${i + 1}`, title: titles[i], min: -limit, max: limit, step: .1,
      unit: "°", value: angles[i], onChange: value => { angles[i] = value; },
    });
    const actual = document.createElement("output");
    actual.className = "actual";
    actual.setAttribute("aria-label", `${titles[i]}当前值`);
    control.top.append(actual);
    const bounds = document.createElement("div");
    bounds.className = "range-bounds";
    bounds.innerHTML = `<span>${signs[i][0]} −${limit}°</span><span>${signs[i][1]} +${limit}°</span>`;
    row.append(control.top, control.range, bounds);
    parent.append(row);
    angleControls.push({...control, actual});
  });
}

function initSectionViews() {
  const count = config.section_count;
  sectionCountButtons.innerHTML = config.section_count_options.map(option =>
    `<button type="button" data-count="${option}" aria-pressed="${option === count}">${option} 段</button>`
  ).join("");
  sectionTabs.innerHTML = segmentStyles.slice(0, count).map((style, i) =>
    `<button type="button" class="${style}" data-section="${i}" aria-pressed="false"><i></i>第 ${i + 1} 段</button>`
  ).join("");
  const telemetry = select("#telemetry");
  telemetry.style.setProperty("--readout-columns", count + 1);
  telemetry.innerHTML = segmentStyles.slice(0, count).map((style, i) => `
    <div class="telemetry-cell ${style}">
      <span class="metric-label"><i></i>第 ${i + 1} 段长度</span>
      <strong id="length-${i + 1}">—</strong><small> mm</small>
    </div>`).join("") + `
    <div class="telemetry-cell elapsed">
      <span class="metric-label">仿真时间</span>
      <strong id="time">—</strong><small> s</small>
    </div>`;
  sectionTabs.hidden = false;
  sectionCountButtons.hidden = false;
  telemetry.hidden = false;
}

function initChannels() {
  const parent = select("#channels");
  parent.replaceChildren();
  channelControls.length = 0;
  for (const button of sectionTabs.children) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.section) === section));
  }
  const positions = config.drive_points_m.map(([x, y], i) => ({x, y, i}));
  positions.sort((a, b) => a.y - b.y || a.x - b.x);
  for (const {x, y, i} of positions) {
    const index = section * 4 + i;
    const tile = document.createElement("div");
    tile.className = `channel ${segmentStyles[section]}`;
    const control = slider({
      id: `channel-${section + 1}-${i + 1}`,
      title: `通道 ${i + 1}`, min: 0, max: 100, step: 1, unit: "%",
      value: Math.round(100 * arm[index]), onChange: value => { arm[index] = value / 100; },
    });
    const position = document.createElement("small");
    position.textContent = (x < 0 ? "左" : "右") + (y > 0 ? "前" : "后");
    tile.append(control.top, position, control.range);
    parent.append(tile);
    channelControls.push({index, ...control});
  }
}

function initMaterial(value) {
  const [min, max] = config.youngs_modulus_limits_mpa;
  modulusMpa = value;
  materialControl = slider({
    id: "modulus", title: "等效杨氏模量", min, max, step: .1, unit: "MPa",
    value, onChange: next => { modulusMpa = next; },
  });
  const bounds = document.createElement("div");
  bounds.className = "range-bounds";
  bounds.innerHTML = `<span>柔软 ${min} MPa</span><span>刚硬 ${max} MPa</span>`;
  select("#material").replaceChildren(materialControl.top, materialControl.range, bounds);
}

function initArmParameters(state) {
  function bind(selector, units, limits, value, change) {
    const field = select(selector);
    const [min, max] = limits;
    field.min = units * min;
    field.max = units * max;
    field.step = "any";
    field.value = Number((units * value).toPrecision(8));
    field.onchange = () => {
      if (Number.isFinite(field.valueAsNumber)) {
        value = clamp(field.valueAsNumber / units, min, max);
        change(value);
      }
      field.value = Number((units * value).toPrecision(8));
    };
    field.onkeydown = event => {
      if (event.key === "Enter") field.blur();
    };
  }
  sectionMassKg = state.section_mass_kg;
  maxLengthRatio = state.max_length_ratio;
  bind("#section-mass-g", 1000, config.section_mass_limits_kg, sectionMassKg, value => { sectionMassKg = value; });
  bind("#max-length-percent", 100, config.max_length_ratio_limits, maxLengthRatio, value => { maxLengthRatio = value; });
  select("#arm-parameters").hidden = false;
}

function setBendingScales(scales) {
  bendingScales = [...scales];
  bendingScales.forEach((scale, i) => {
    const field = select(`#bend-scale-${i + 1}`);
    field.value = Number((100 * scale).toPrecision(8));
  });
}

function initBendingScales(scales) {
  const [min, max] = config.section_bending_scale_limits;
  const fields = select("#bending-fields");
  fields.style.setProperty("--bend-columns", scales.length);
  fields.replaceChildren();
  scales.forEach((_, i) => {
    const label = document.createElement("label");
    label.className = `bending-field ${segmentStyles[i]}`;
    const caption = document.createElement("span");
    caption.className = "metric-label";
    caption.append(document.createElement("i"), `第 ${i + 1} 段`);
    const number = document.createElement("input");
    number.id = `bend-scale-${i + 1}`;
    number.className = "number";
    number.type = "number";
    number.min = 100 * min;
    number.max = 100 * max;
    number.step = "any";
    number.setAttribute("aria-label", `第 ${i + 1} 段弯曲刚度（%）`);
    number.addEventListener("change", () => {
      if (Number.isFinite(number.valueAsNumber)) {
        bendingScales[i] = clamp(number.valueAsNumber / 100, min, max);
      }
      number.value = Number((100 * bendingScales[i]).toPrecision(8));
    });
    number.addEventListener("keydown", event => {
      if (event.key === "Enter") number.blur();
    });
    const box = document.createElement("span");
    box.className = "number-wrap";
    box.append(number, "%");
    label.append(caption, box);
    fields.append(label);
  });
  setBendingScales(scales);
  select("#bending-controls").hidden = false;
}

function controlsTo(targetAngles, targetArm) {
  angles.splice(0, angles.length, ...targetAngles);
  arm.splice(0, arm.length, ...targetArm);
  angleControls.forEach((control, i) => control.set(angles[i]));
  channelControls.forEach(({index, set}) => set(Math.round(100 * arm[index])));
}

function materialSettings() {
  return {
    youngs_modulus_mpa: modulusMpa,
    section_bending_scales: bendingScales,
    section_mass_kg: sectionMassKg,
    max_length_ratio: maxLengthRatio,
  };
}

async function advance() {
  if (mode !== "running" || inFlight) return;
  const start = performance.now();
  const frameMs = 1000 * config.frame_dt_s;
  inFlight = request("/api/step", {
    section_count: config.section_count, angles_deg: angles, arm, ...materialSettings(),
  });
  try {
    const state = await inFlight;
    display(state, mode === "running" ? Math.min(150, Math.max(frameMs, performance.now() - start)) : 0);
  } catch (cause) {
    if (cause.status === 409) await connect(false);
    else showError(cause);
  } finally {
    inFlight = null;
  }
  if (mode === "running") {
    timer = setTimeout(advance, Math.max(0, start + frameMs - performance.now()));
  }
}

function pause() {
  clearTimeout(timer);
  setMode("ready");
}

function resume() {
  setMode("running");
  advance();
}

function applyInfo(info) {
  config = info.config;
  section = Math.min(section, config.section_count - 1);
  initSectionViews();
  channelControls.length = 0;
  controlsTo(info.command.angles_deg, info.command.arm);
  initAngles();
  initChannels();
  initMaterial(info.state.youngs_modulus_mpa);
  initBendingScales(info.state.section_bending_scales);
  initArmParameters(info.state);
  display(info.state);
}

async function connect(startRunning = true) {
  setMode("connecting");
  error.hidden = true;
  sceneMessage.textContent = "正在连接仿真求解器";
  try {
    const info = await request("/api/info");
    applyInfo(info);
    if (startRunning) resume();
    else setMode("ready");
  } catch (cause) {
    showError(cause);
  }
}

sectionCountButtons.addEventListener("click", async event => {
  const button = event.target.closest("button[data-count]");
  if (!button || !config || button.disabled) return;
  const count = Number(button.dataset.count);
  if (count === config.section_count) return;
  const wasRunning = mode === "running";
  clearTimeout(timer);
  setMode("switching");
  try {
    if (inFlight) await inFlight.catch(() => {});
    const info = await request("/api/sections", {
      previous_section_count: config.section_count, section_count: count, ...materialSettings(),
    });
    applyInfo(info);
    error.hidden = true;
    if (wasRunning) resume();
    else setMode("ready");
  } catch (cause) {
    if (cause.status === 409) await connect(false);
    else showError(cause);
  }
});

play.addEventListener("click", () => {
  if (mode === "running") pause();
  else if (mode === "ready") resume();
  else if (mode === "error") connect();
});
reset.addEventListener("click", async () => {
  const wasRunning = mode === "running";
  clearTimeout(timer);
  setMode("resetting");
  try {
    if (inFlight) await inFlight.catch(() => {});
    const state = await request("/api/reset", {section_count: config.section_count});
    controlsTo([0, 0, 0], Array(arm.length).fill(0));
    modulusMpa = state.youngs_modulus_mpa;
    materialControl.set(modulusMpa);
    setBendingScales(state.section_bending_scales);
    initArmParameters(state);
    display(state);
    error.hidden = true;
    if (wasRunning) resume();
    else setMode("ready");
  } catch (cause) {
    if (cause.status === 409) await connect(false);
    else showError(cause);
  }
});
preset.addEventListener("click", () => {
  const demo = [.22, .38, .44, .04, .59, .13, .10, .73, .08, .32, .51, .15, .12, .22, .08, .37];
  controlsTo([34, 22, 31], demo.slice(0, arm.length));
  if (mode === "ready") resume();
});
function setView(name) {
  scene.setView(name);
  cameras.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.view === name)));
}

gravityPreset.addEventListener("click", () => {
  controlsTo([0, 90, 0], Array(arm.length).fill(0));
  setView("side");
  if (mode === "ready") resume();
});
upperBendPreset.addEventListener("click", () => {
  const command = Array(arm.length).fill(0);
  command[0] = 1;
  command[1] = 1;
  controlsTo([0, 0, 0], command);
  section = 0;
  initChannels();
  setView("side");
  if (mode === "ready") resume();
});
cameras.forEach(button => button.addEventListener("click", () => setView(button.dataset.view)));
sectionTabs.addEventListener("click", event => {
  const button = event.target.closest("button[data-section]");
  if (!button || !config) return;
  section = Number(button.dataset.section);
  initChannels();
});
connect();

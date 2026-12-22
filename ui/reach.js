"use strict";
const el = id => document.getElementById(id);
const mpc = Boolean(el("horizon"));
const fields = [...document.querySelectorAll(".fields:not(#settings) input")];
const startLabel = el("run").textContent;
const views = document.querySelectorAll("[data-view]");
const scene = new ArmScene(el("scene"), () => markView(null));
let config, initial, target, frames = [], historyRows = [];
let playing = false, lastTime = null, seconds = 0, index = 0;
let running = false;
const cells = [];

function markView(view) {
  for (const button of views) button.setAttribute("aria-pressed", button.dataset.view === view);
}
for (const button of views) button.onclick = () => {
  markView(button.dataset.view);
  scene.setView(button.dataset.view);
};

scene.drawOverlay = (ctx, project, state) => {
  const tip = project(state.tip_position_m);
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#f2b979";
  ctx.beginPath();
  for (let i = 0; i <= index && i < frames.length; i++) {
    const [x,y] = project(frames[i].tip_position_m);
    ctx.lineTo(x,y);
  }
  ctx.stroke();
  if (mpc && index > 0) {
    const prediction = historyRows[index].prediction;
    ctx.save();
    ctx.setLineDash([3,3]);
    ctx.strokeStyle = ctx.fillStyle = "#80adff";
    ctx.beginPath();
    const start = project(frames[index-1].tip_position_m);
    ctx.moveTo(start[0],start[1]);
    for (const point of prediction) {
      const [x,y] = project(point.map(v => v / 1000));
      ctx.lineTo(x,y);
      ctx.fillRect(x-2,y-2,4,4);
    }
    ctx.stroke();
    ctx.restore();
  }
  if (target) {
    const [x,y] = project(target.map(v => v / 1000));
    ctx.beginPath();
    ctx.setLineDash([4,4]);
    ctx.moveTo(tip[0], tip[1]);
    ctx.lineTo(x,y);
    ctx.strokeStyle = "#ff9ba4";
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x,y,10,0,TAU);
    ctx.strokeStyle = "#ff737e";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = "#ff737e";
    ctx.fillRect(x-2,y-2,4,4);
  }
  ctx.fillStyle = "#66d9c1";
  ctx.beginPath();
  ctx.arc(tip[0],tip[1],5,0,TAU);
  ctx.fill();
  ctx.restore();
};

function status(message, pass) {
  el("status").textContent = message;
  el("status").dataset.pass = String(pass);
}

function plot() {
  const canvas = el("curve");
  const ctx = canvas.getContext("2d");
  const points = historyRows.map(row => row.error);
  const max = Math.max(6,...points);
  const y = value => 144 - 126 * value / max;
  ctx.clearRect(0,0,640,162);
  ctx.font = "21px sans-serif";
  ctx.fillStyle = "#abbccc";
  ctx.fillText(max.toFixed(1),0,25);
  ctx.fillText("0",0,150);
  for (const value of [0,max/2,max,5]) {
    ctx.strokeStyle = value === 5 ? "#ae8456" : "#344354";
    ctx.beginPath();
    ctx.moveTo(85,y(value));
    ctx.lineTo(632,y(value));
    ctx.stroke();
  }
  ctx.lineWidth = 3;
  ctx.strokeStyle = ctx.fillStyle = "#66d9c1";
  ctx.beginPath();
  points.forEach((v,i) => ctx.lineTo(90 + 530*i/Math.max(1,points.length-1),y(v)));
  ctx.stroke();
  points.forEach((v,i) => {
    ctx.beginPath();
    ctx.arc(90 + 530*i/Math.max(1,points.length-1),y(v),5,0,TAU);
    ctx.fill();
  });
}

function display(i) {
  index = i;
  const state = frames[i] || initial;
  scene.display(config,state,0);
  const xyz = state.tip_position_m.map(v => v * 1000);
  el("xyz").textContent = xyz.map((v,j) => "XYZ"[j] + " " + v.toFixed(1)).join("　");
  el("distance").textContent = target ? "距目标 " + Math.hypot(...subtract(xyz,target)).toFixed(2) + " mm" : "";
  el("seek").value = i;
  const duration = mpc ? Number(el("seek").max)*config.control_dt_s : 2;
  el("clock").textContent = (i*config.control_dt_s).toFixed(2) + " / " + duration.toFixed(2) + " s";
  if (mpc && historyRows[i]) {
    const row = historyRows[i];
    el("heading").textContent = i ? "闭环执行 · 第 " + i + " 步" : "初始姿态";
    el("iteration").textContent = i + " / " + el("seek").max;
    el("elapsed").textContent = row.elapsed.toFixed(1) + " s";
    updateRow(row);
  }
}

function setPlaying(value) {
  playing = value;
  lastTime = null;
  el("play").textContent = value ? "暂停" : index && index === frames.length-1 ? "重播" : "播放";
}
function tick(now) {
  if (playing) {
    if (lastTime !== null) seconds += Math.min(100,now-lastTime)*Number(el("speed").value)/1000;
    lastTime = now;
    const next = Math.min(frames.length-1, Math.floor(seconds/config.control_dt_s));
    if (next !== index) display(next);
    if (index === frames.length-1) setPlaying(false);
  }
  requestAnimationFrame(tick);
}
el("play").onclick = () => {
  if (index === frames.length-1) seconds = 0;
  setPlaying(!playing);
};
el("seek").oninput = () => {
  display(Number(el("seek").value));
  seconds = index*config.control_dt_s;
  setPlaying(false);
};

function updateRow(row) {
  el("final").textContent = row.error.toFixed(2) + " mm";
  el("hold").textContent = row.hold == null ? "—" : row.hold.toFixed(2) + " mm";
  el("gradient").textContent = row.gradient == null ? "—" : row.gradient.toExponential(2);
  row.command.flat().forEach((v,i) => {
    cells[i].textContent = (100*v).toFixed(1);
    cells[i].style.setProperty("--level",100*v + "%");
  });
}
function clearResult() {
  if (!initial) return;
  frames = [];
  historyRows = [];
  seconds = 0;
  setPlaying(false);
  el("heading").textContent = "初始姿态";
  el("play").disabled = el("seek").disabled = true;
  target = fields.every(field => field.validity.valid) ? fields.map(field => field.valueAsNumber) : null;
  el("run").disabled = !target;
  for (const id of ["final","hold","iteration","gradient","elapsed"]) el(id).textContent = "—";
  for (const cell of cells) {
    cell.textContent = "—";
    cell.style.setProperty("--level","0%");
  }
  status(target ? "从初始姿态出发，末 0.5 秒内误差保持在 5 mm 以内即达标。" : "请填写有效的 XYZ 坐标。");
  if (mpc) {
    el("seek").max = el("steps").value || 0;
    if (target) {
      frames.push(initial);
      historyRows.push({error:Math.hypot(...subtract(initial.tip_position_m.map(v => v*1000),target)),
                        command:cells.map(() => 0),elapsed:0});
      status("每步 " + Math.round(config.control_dt_s*1000) + " ms，执行第一条指令后重新预测。计算期间可查看每步结果。");
    }
  }
  plot();
  display(0);
}
for (const field of fields) field.oninput = clearResult;
if (mpc) {
  el("settings").oninput = clearResult;
  el("stop").onclick = async () => {
    el("stop").disabled = true;
    try {
      const response = await fetch("/mpc/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
      if (!response.ok) throw Error();
      if (running) status("将在当前控制步完成后停止。");
    } catch {
      status("停止请求失败，请重试。",false);
      el("stop").disabled = false;
    }
  };
}
el("resetGoal").onclick = () => {
  el("goal").reset();
  scene.setView("iso");
  markView("iso");
  clearResult();
};

function receive(row) {
  if (row.failure) throw Error(row.failure);
  if (mpc) {
    row.hold = Math.hypot(...subtract(row.prediction.at(-1),target));
    historyRows.push(row);
    frames.push(row.frame);
    display(row.iteration);
    plot();
    if (!el("stop").disabled) status("已执行 " + row.iteration + " 步，正在根据原模型状态重新规划。");
    return;
  }
  if (!row.frames) {
    historyRows.push(row);
    el("iteration").textContent = row.iteration;
    el("elapsed").textContent = row.elapsed.toFixed(1) + " s";
    updateRow(row);
    plot();
    status("正在用原始动力学验证恒定驱动，当前末端误差 " + row.error.toFixed(2) + " mm");
    return;
  }
  const best = historyRows[row.best];
  frames = row.frames;
  el("seek").max = frames.length-1;
  el("play").disabled = el("seek").disabled = false;
  el("heading").textContent = "原模型回放 · 第 " + row.best + " 次迭代";
  updateRow(best);
  const pass = best.hold <= 5;
  status(pass ? "已达标 · 回放末 0.5 秒内的误差均在 5 mm 以内。" :
    "未达到 5 mm 标准，正在回放本次最佳结果。可尝试调整目标。",pass);
  display(0);
  setPlaying(true);
}

el("goal").onsubmit = async event => {
  event.preventDefault();
  if (running || !target) return;
  clearResult();
  running = true;
  for (const control of el("goal").elements) control.disabled = true;
  status("正在启动 PyTorch，计算静力平衡梯度…");
  el("run").textContent = "优化中…";
  let request = target;
  if (mpc) {
    request = {target, horizon:el("horizon").valueAsNumber, steps:el("steps").valueAsNumber,
               iterations:el("iterations").valueAsNumber};
    el("stop").hidden = false;
    el("stop").disabled = false;
    status("正在对 " + request.horizon + " 个控制步的动力学反向传播…");
  }
  try {
    const response = await fetch(mpc ? "/mpc" : "/reach",{method:"POST",headers:{"Content-Type":"application/json"},
                                          body:JSON.stringify(request)});
    if (!response.ok) throw Error(response.status === 409 ? "另一项优化正在运行，请稍后重试。" : "坐标请求失败。");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line) receive(JSON.parse(line));
    }
    if (!frames.length) throw Error("连接中断，请检查启动窗口。");
    if (mpc) {
      const summary = index === request.steps ? "运行完成" : "已停止";
      status(summary + " · 共 " + index + " 步，最终误差 " + historyRows[index].error.toFixed(2) + " mm。");
    }
  } catch (error) {
    status("优化失败 · " + error.message,false);
  } finally {
    running = false;
    for (const control of el("goal").elements) control.disabled = false;
    el("run").textContent = startLabel;
    if (mpc) {
      el("stop").hidden = true;
      el("play").disabled = el("seek").disabled = frames.length < 2;
      el("seek").max = frames.length-1;
      seconds = index*config.control_dt_s;
      display(index);
      setPlaying(false);
    }
  }
};

async function init() {
  const data = await (await fetch("/initial")).json();
  config = data.config;
  initial = data.state;
  const grid = el("commands");
  for (const name of ["","CH1","CH2","CH3","CH4"]) {
    const label = document.createElement("span");
    label.textContent = name;
    grid.append(label);
  }
  for (let i=0;i<config.section_count;i++) {
    const label = document.createElement("span");
    label.textContent = "第 " + (i+1) + " 段";
    label.style.color = "rgb(" + COLORS[i].body + ")";
    grid.append(label);
    for (let j=0;j<4;j++) {
      const cell = document.createElement("output");
      cell.style.setProperty("--tone","rgba(" + COLORS[i].body + ",.5)");
      cells.push(cell);
      grid.append(cell);
    }
  }
  clearResult();
  requestAnimationFrame(tick);
}
init().catch(() => status("载入失败，请双击 start_reach.cmd 启动。",false));

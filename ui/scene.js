"use strict";

const TAU = 2 * Math.PI;
const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const COLORS = [
  {body: [74, 186, 168], edge: [146, 217, 197]},
  {body: [78, 134, 216], edge: [149, 188, 246]},
  {body: [136, 104, 204], edge: [192, 165, 239]},
  {body: [201, 102, 135], edge: [248, 157, 182]},
];

const add = (a, b) => a.map((value, i) => value + b[i]);
const subtract = (a, b) => a.map((value, i) => value - b[i]);
const scale = (a, factor) => a.map(value => value * factor);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
];
const unit = vector => scale(vector, 1 / (Math.hypot(...vector) || 1));
const transform = (position, rotation, local) => add(position, rotation.map(row => dot(row, local)));
const mix = (a, b, fraction) => a.map((value, i) => value + (b[i] - value) * fraction);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function mixMatrix(a, b, weight) {
  return a.map((row, i) => mix(row, b[i], weight));
}

function blendState(a, b, weight) {
  return {
    nodes_m: a.nodes_m.map((point, i) => mix(point, b.nodes_m[i], weight)),
    element_rotations: a.element_rotations.map((frame, i) => mixMatrix(frame, b.element_rotations[i], weight)),
    yaw_rotation: mixMatrix(a.yaw_rotation, b.yaw_rotation, weight),
    swing_rotation: mixMatrix(a.swing_rotation, b.swing_rotation, weight),
  };
}

function outline(width, depth) {
  const x = width / 2;
  const y = depth / 2;
  const c = Math.min(x, y) * 0.16;
  return [[x, y - c], [x - c, y], [-x + c, y], [-x, y - c],
          [-x, -y + c], [-x + c, -y], [x - c, -y], [x, -y + c]];
}

function face(points, color, edge = null) {
  return {points, color, edge};
}

function shell(faces, top, bottom, color, edge, caps = false) {
  for (let i = 0; i < top.length; i += 1) {
    const next = (i + 1) % top.length;
    faces.push(face([top[i], bottom[i], bottom[next], top[next]], color, edge));
  }
  if (caps) {
    faces.push(face(top, color, edge), face([...bottom].reverse(), color, edge));
  }
}

function rectangularPart(faces, center, rot, size, color, edge = null) {
  const xy = outline(size[0], size[1]);
  const ring = z => xy.map(([x, y]) => transform(center, rot, [x, y, z]));
  shell(faces, ring(size[2] / 2), ring(-size[2] / 2), color, edge, true);
}

function cylinder(faces, center, rot, radius, height, color) {
  const circle = Array.from({length: 18}, (_, i) => [
    radius * Math.cos(i * TAU / 18), radius * Math.sin(i * TAU / 18),
  ]);
  const ring = z => circle.map(([x, y]) => transform(center, rot, [x, y, z]));
  shell(faces, ring(height / 2), ring(-height / 2), color, null, true);
}

function armMesh(config, state) {
  const faces = [];
  const pivot = config.pivot_m;
  const yaw = state.yaw_rotation;
  const swing = state.swing_rotation;
  const flange = state.nodes_m[0];
  const flangeRotation = state.element_rotations[0];

  rectangularPart(faces, add(pivot, [0, 0, .106]), IDENTITY, [.324, .062, .029], [126, 150, 174], "#323f50");
  for (const side of [-1, 1]) {
    rectangularPart(faces, add(pivot, [0, side * .025, .108]), IDENTITY, [.326, .004, .010], [49, 66, 86]);
  }
  cylinder(faces, add(pivot, [0, 0, .071]), yaw, .043, .041, [122, 144, 165]);
  cylinder(faces, add(pivot, [0, 0, .048]), yaw, .037, .010, [45, 65, 82]);
  rectangularPart(faces, add(pivot, [0, 0, .019]), yaw, [.097, .065, .054], [108, 132, 156], "#354355");
  for (const side of [-1, 1]) {
    const shoulder = transform(pivot, yaw, [side * .080, 0, .002]);
    rectangularPart(faces, shoulder, yaw, [.077, .048, .045], [92, 111, 136], "#3c4c60");
    rectangularPart(faces, transform(shoulder, yaw, [side * .037, 0, 0]), yaw,
      [.014, .051, .048], [147, 166, 186], "#4f6073");
  }
  const accent = [241, 172, 95];
  rectangularPart(faces, transform(pivot, yaw, [0, .033, .027]), yaw, [.023, .006, .006], accent);
  const linkLength = Math.hypot(...config.flange_offset_m);
  rectangularPart(faces, mix(pivot, flange, .48), swing, [.038, .042, linkLength + .005], [98, 124, 148], "#354355");
  cylinder(faces, transform(flange, flangeRotation, [0, 0, .013]), flangeRotation,
    .030, .016, [145, 168, 183]);
  rectangularPart(faces, transform(flange, flangeRotation, [0, 0, .003]), flangeRotation,
    [config.width_m * 1.08, config.depth_m * 1.08, .008], [107, 137, 158], "#425367");

  const width = config.width_m;
  const depth = config.depth_m;
  const profile = [[0, 1], [.09, 1], [.32, .71], [.67, .69], [.91, 1], [1, 1]];
  const rotations = state.element_rotations;
  for (let element = 0; element < rotations.length; element += 1) {
    const segment = Math.floor(element / config.elements_per_segment);
    const color = COLORS[segment];
    const start = state.nodes_m[element];
    const end = state.nodes_m[element + 1];
    const rotation = rotations[element];
    const endRotation = rotations[Math.min(element + 1, rotations.length - 1)];
    const rings = profile.map(([fraction, size]) => {
      const center = mix(start, end, fraction);
      const basis = mixMatrix(rotation, endRotation, fraction);
      const vertices = outline(width * size, depth * size)
        .map(([x, y]) => transform(center, basis, [x, y, 0]));
      const front = [-.003, .003].map(x => transform(center, basis, [x, depth * size / 2 + .0009, 0]));
      return {vertices, front};
    });
    const edge = `rgba(${color.edge.join(",")},.19)`;
    for (let layer = 1; layer < rings.length; layer += 1) {
      const prior = rings[layer - 1];
      const next = rings[layer];
      shell(faces, prior.vertices, next.vertices, color.body, edge);
      faces.push(face([prior.front[0], next.front[0], next.front[1], prior.front[1]], accent));
    }
  }
  const tip = state.nodes_m.at(-1);
  rectangularPart(faces, tip, rotations.at(-1), [width * 1.02, depth * 1.02, .006], [160, 157, 189], "#6b6681");
  return faces;
}

function projection(camera, width, height, config, reach) {
  const aim = add(config.pivot_m, [0, 0, -.4 * reach]);
  const distance = camera.distance * Math.max(.72, reach / .56);
  const eye = add(aim, scale([
    Math.cos(camera.azimuth) * Math.cos(camera.elevation),
    Math.sin(camera.azimuth) * Math.cos(camera.elevation),
    Math.sin(camera.elevation),
  ], distance));
  const forward = unit(subtract(aim, eye));
  const right = unit(cross(forward, [0, 0, 1]));
  const up = cross(right, forward);
  const focal = Math.min(width * 1.18, height * 1.41);
  return {
    right, up,
    project(point) {
      const delta = subtract(point, eye);
      const depth = dot(forward, delta);
      const magnification = focal / Math.max(depth, .02);
      return [width * .5 + magnification * dot(right, delta),
              height * .504 - magnification * dot(up, delta), depth];
    },
  };
}

function grid(context, camera, config, reach) {
  const {project} = camera;
  const origin = add(config.pivot_m, [0, 0, -reach - .032]);
  const lineCount = Math.max(5, Math.ceil(reach * 10));
  const span = lineCount / 10;
  for (let index = -lineCount; index <= lineCount; index += 1) {
    const coordinate = index * .10;
    const axisLines = [[[coordinate, -span, 0], [coordinate, span, 0]],
                       [[-span, coordinate, 0], [span, coordinate, 0]]];
    for (const [a, b] of axisLines) {
      const start = project(add(origin, a));
      const end = project(add(origin, b));
      context.beginPath();
      context.moveTo(start[0], start[1]);
      context.lineTo(end[0], end[1]);
      context.strokeStyle = index === 0 ? "#50657a9c" : "#4355695d";
      context.lineWidth = 1;
      context.stroke();
    }
  }
}

function drawModel(context, project, faces) {
  const light = unit([-.32, .5, 1]);
  const surfaces = faces.map(({points, color, edge}) => {
    const vertices = points.map(project);
    const depth = vertices.reduce((sum, p) => sum + p[2], 0) / vertices.length;
    const normal = unit(cross(subtract(points[1], points[0]), subtract(points[2], points[0])));
    const intensity = .53 + .49 * Math.max(0, dot(normal, light));
    const fill = `rgb(${color.map(value => Math.round(value * intensity)).join(",")})`;
    return {vertices, depth, fill, edge};
  }).sort((a, b) => b.depth - a.depth);
  for (const {vertices, fill, edge} of surfaces) {
    context.beginPath();
    context.moveTo(vertices[0][0], vertices[0][1]);
    for (const [x, y] of vertices.slice(1)) context.lineTo(x, y);
    context.closePath();
    context.fillStyle = fill;
    context.fill();
    context.lineWidth = edge ? .57 : .42;
    context.strokeStyle = edge || fill;
    context.stroke();
  }
}

function compass(context, camera, height) {
  const origin = [45, height - 84];
  const axes = [
    [[1, 0, 0], "#ffa597", "X"], [[0, 1, 0], "#81ddc3", "Y"], [[0, 0, 1], "#95b9ff", "Z"],
  ];
  for (const [axis, color, name] of axes) {
    const point = [dot(camera.right, axis) * 25, -dot(camera.up, axis) * 25];
    const end = [origin[0] + point[0], origin[1] + point[1]];
    context.beginPath();
    context.moveTo(...origin);
    context.lineTo(...end);
    context.lineWidth = 1.4;
    context.strokeStyle = color;
    context.stroke();
    if (Math.hypot(...point) > 5) {
      context.fillStyle = color;
      context.font = '600 11px Inter, "Microsoft YaHei UI", sans-serif';
      context.fillText(name, end[0] + 2, end[1] - 2);
    }
  }
}

class ArmScene {
  constructor(canvas, onOrbit) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.state = null;
    this.config = null;
    this.pending = null;
    this.setView("iso");
    new ResizeObserver(() => this.queueDraw()).observe(canvas);
    let drag = null;
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      drag = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (!drag) return;
      this.orbit(event.clientX - drag[0], event.clientY - drag[1]);
      drag = [event.clientX, event.clientY];
      onOrbit();
    });
    for (const type of ["pointerup", "lostpointercapture"]) {
      canvas.addEventListener(type, () => { drag = null; });
    }
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.zoom(Math.exp(event.deltaY * .001));
    }, {passive: false});
    canvas.addEventListener("keydown", event => {
      const directions = {ArrowLeft: [-13, 0], ArrowRight: [13, 0], ArrowUp: [0, -13], ArrowDown: [0, 13]};
      if (event.key in directions) {
        this.orbit(...directions[event.key]);
        onOrbit();
      } else if (event.key === "+" || event.key === "=") {
        this.zoom(.90);
      } else if (event.key === "-") {
        this.zoom(1.1);
      } else {
        return;
      }
      event.preventDefault();
    });
  }

  setView(name) {
    const views = {
      iso: [.87, .34, 1.46],
      front: [Math.PI / 2, .045, 1.48],
      side: [0, .045, 1.48],
      top: [Math.PI / 2, 1.558, 1.48],
    };
    const [azimuth, elevation, distance] = views[name];
    this.camera = {azimuth, elevation, distance};
    this.queueDraw();
  }

  orbit(dx, dy) {
    this.camera.azimuth += dx * .007;
    this.camera.elevation = clamp(this.camera.elevation + dy * .007, -1.25, 1.558);
    this.queueDraw();
  }

  zoom(scaleFactor) {
    this.camera.distance = clamp(this.camera.distance * scaleFactor, .61, 3.1);
    this.queueDraw();
  }

  display(config, state, transitionMs) {
    this.config = config;
    const sameTopology = this.state?.nodes_m.length === state.nodes_m.length;
    this.previous = transitionMs && sameTopology ? this.visibleState(performance.now()) : state;
    this.state = state;
    this.transition = sameTopology ? transitionMs : 0;
    this.start = performance.now();
    this.queueDraw();
  }

  visibleState(now) {
    if (!this.transition || now - this.start >= this.transition) return this.state;
    return blendState(this.previous, this.state, Math.max(0, (now - this.start) / this.transition));
  }

  queueDraw() {
    if (this.pending !== null) return;
    this.pending = requestAnimationFrame(now => {
      this.pending = null;
      if (!this.state) return;
      this.draw(this.visibleState(now));
      if (now - this.start < this.transition) this.queueDraw();
    });
  }

  draw(state) {
    const {canvas, context, config} = this;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const nominal = config.section_count * config.segment_length_m * this.state.max_length_ratio;
    const measured = this.state.section_lengths_m.reduce((sum, value) => sum + value, 0);
    const reach = Math.hypot(...config.flange_offset_m) + Math.max(nominal, measured);
    const camera = projection(this.camera, width, height, config, reach);
    grid(context, camera, config, reach);
    drawModel(context, camera.project, armMesh(config, state));
    this.drawOverlay?.(context, camera.project, state);
    compass(context, camera, height);
  }
}

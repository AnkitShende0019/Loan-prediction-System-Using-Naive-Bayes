"""Self-contained interactive 3D HTML5 Canvas engine for Streamlit."""

from __future__ import annotations

import json


def build_3d_core_html(
    *,
    prediction: int,
    prob_approved: float,
    prob_rejected: float,
    credit_score: int,
    loan_pct_income: float,
    interest_rate: float,
    loan_amount: float,
    height: int = 390,
) -> str:
    """Return a self-contained HTML document rendering an interactive 3D Risk Core."""
    state = json.dumps(
        {
            "approved": bool(prediction == 1),
            "probApproved": round(float(prob_approved) * 100.0, 1),
            "probRejected": round(float(prob_rejected) * 100.0, 1),
            "confidence": round(max(float(prob_approved), float(prob_rejected)) * 100.0, 1),
            "creditScore": int(credit_score),
            "dti": round(float(loan_pct_income) * 100.0, 1),
            "rate": round(float(interest_rate), 2),
            "amount": int(round(float(loan_amount))),
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height}px;
    overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", sans-serif;
    user-select: none;
  }}
  .stage {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 20px;
    overflow: hidden;
    background:
      radial-gradient(circle at 50% 44%, rgba(22, 68, 84, 0.72) 0%, rgba(8, 25, 34, 0.94) 55%, rgba(4, 14, 20, 0.99) 100%);
    box-shadow: inset 0 1px 0 rgba(232, 193, 112, 0.22), inset 0 -1px 0 rgba(46, 230, 197, 0.14);
  }}
  canvas {{
    display: block;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute;
    top: 16px;
    left: 20px;
    right: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    pointer-events: none;
  }}
  .hud-label {{
    font-size: 10.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: rgba(201, 221, 228, 0.78);
    font-weight: 600;
    white-space: nowrap;
  }}
  .hud-badge {{
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    backdrop-filter: blur(8px);
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .hud-bottom {{
    position: absolute;
    bottom: 16px;
    left: 20px;
    right: 20px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    pointer-events: none;
  }}
  .big-prob {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 30px;
    font-weight: 700;
    line-height: 1;
    color: #F2F5F7;
  }}
  .sub-note {{
    margin-top: 4px;
    font-size: 11px;
    color: rgba(160, 189, 199, 0.85);
    letter-spacing: 0.04em;
  }}
  .meta-stack {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    line-height: 1.55;
    color: rgba(212, 228, 234, 0.85);
  }}
  .hint {{
    position: absolute;
    bottom: 16px;
    left: 50%;
    transform: translateX(-50%);
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: rgba(152, 180, 190, 0.56);
    pointer-events: none;
  }}
  @media (max-width: 520px) {{
    .hint {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="stage">
  <canvas id="scene"></canvas>
  <div class="hud-top">
    <div class="hud-label">3D Decision Core</div>
    <div class="hud-badge" id="statusBadge"></div>
  </div>
  <div class="hud-bottom">
    <div>
      <div class="big-prob" id="probReadout">--%</div>
      <div class="sub-note" id="subReadout">Approval Probability</div>
    </div>
    <div class="meta-stack" id="metaStack"></div>
  </div>
  <div class="hint">Drag to orbit · Scroll to zoom</div>
</div>

<script>
const STATE = {state};

const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");
const statusBadge = document.getElementById("statusBadge");
const probReadout = document.getElementById("probReadout");
const subReadout = document.getElementById("subReadout");
const metaStack = document.getElementById("metaStack");

// Hydrate HUD
if (STATE.approved) {{
  statusBadge.textContent = "Approved · Class 1";
  statusBadge.style.background = "rgba(28, 232, 160, 0.14)";
  statusBadge.style.color = "#5FF7C2";
  statusBadge.style.border = "1px solid rgba(28, 232, 160, 0.35)";
  probReadout.style.color = "#5FF7C2";
}} else {{
  statusBadge.textContent = "Not Approved · Class 0";
  statusBadge.style.background = "rgba(255, 107, 107, 0.14)";
  statusBadge.style.color = "#FF9999";
  statusBadge.style.border = "1px solid rgba(255, 107, 107, 0.35)";
  probReadout.style.color = "#FF9999";
}}
probReadout.textContent = `${{STATE.probApproved.toFixed(1)}}%`;
subReadout.textContent = `Approval Likelihood (${{STATE.confidence.toFixed(1)}}% conf.)`;
metaStack.innerHTML = `Score: ${{STATE.creditScore}}<br/>LTI Ratio: ${{STATE.dti.toFixed(1)}}%<br/>Rate: ${{STATE.rate.toFixed(2)}}%`;

// Colors (Midnight Teal + Champagne Gold + Glacier Aqua / Terracotta Coral)
const PALETTE = STATE.approved
  ? {{
      coreRgb: [28, 224, 168],
      edgeRgb: [130, 250, 220],
      rimRgb: [232, 193, 112],
      glowCss: "rgba(28, 232, 160, 0.28)",
      ringA: "rgba(232, 193, 112, 0.62)",
      ringB: "rgba(46, 230, 197, 0.55)",
      particleRgb: [232, 193, 112],
      particleAlt: [46, 230, 197],
      speed: 0.0055,
    }}
  : {{
      coreRgb: [238, 98, 104],
      edgeRgb: [255, 178, 152],
      rimRgb: [232, 193, 112],
      glowCss: "rgba(255, 107, 107, 0.26)",
      ringA: "rgba(255, 128, 112, 0.62)",
      ringB: "rgba(232, 193, 112, 0.45)",
      particleRgb: [255, 130, 115],
      particleAlt: [232, 193, 112],
      speed: 0.0095,
    }};

// Build subdivided icosahedron
function norm(v) {{
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}}
const t = (1 + Math.sqrt(5)) / 2;
let baseVerts = [
  [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
].map(norm);

let faces = [
  [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
  [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
  [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
  [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
];

// Subdivide once for a sleek faceted gem core (80 faces)
const midCache = new Map();
function midpoint(i, j) {{
  const key = i < j ? `${{i}}_${{j}}` : `${{j}}_${{i}}`;
  if (midCache.has(key)) return midCache.get(key);
  const a = baseVerts[i], b = baseVerts[j];
  const m = norm([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]);
  const idx = baseVerts.length;
  baseVerts.push(m);
  midCache.set(key, idx);
  return idx;
}}
const subFaces = [];
for (const [a, b, c] of faces) {{
  const ab = midpoint(a, b);
  const bc = midpoint(b, c);
  const ca = midpoint(c, a);
  subFaces.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
}}
faces = subFaces;

// Subtle crystalline relief modulated by confidence
const crystalScale = 1.0 + (STATE.confidence - 50) * 0.0022;
baseVerts = baseVerts.map((v, i) => {{
  const ridge = 1 + 0.045 * Math.sin(i * 1.9);
  return [v[0] * ridge * crystalScale, v[1] * ridge * crystalScale, v[2] * ridge * crystalScale];
}});

// Inner wireframe core
const innerVerts = baseVerts.slice(0, 12).map(v => [v[0] * 0.58, v[1] * 0.58, v[2] * 0.58]);

// Orbiting data nodes
const particles = Array.from({{ length: 76 }}, (_, i) => {{
  const theta = Math.random() * Math.PI * 2;
  const phi = Math.acos(2 * Math.random() - 1);
  const r = 1.48 + Math.random() * 1.15;
  return {{
    theta,
    phi,
    r,
    speed: (0.0018 + Math.random() * 0.0038) * (i % 2 === 0 ? 1 : -1),
    size: 1.2 + Math.random() * 2.2,
    alt: i % 3 === 0,
    phase: Math.random() * Math.PI * 2,
  }};
}});

// Camera / interaction state
let rotY = 0.4;
let rotX = 0.28;
let targetZoom = 1.0;
let zoom = 1.0;
let dragging = false;
let lastX = 0, lastY = 0;
let velY = 0, velX = 0;
let time = 0;

function resize() {{
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

canvas.addEventListener("pointerdown", (e) => {{
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
}});
canvas.addEventListener("pointermove", (e) => {{
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  lastX = e.clientX;
  lastY = e.clientY;
  velY = dx * 0.007;
  velX = dy * 0.007;
  rotY += velY;
  rotX = Math.max(-1.25, Math.min(1.25, rotX + velX));
}});
canvas.addEventListener("pointerup", () => {{ dragging = false; }});
canvas.addEventListener("dblclick", () => {{ rotX = 0.28; targetZoom = 1.0; }});
canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  targetZoom = Math.max(0.72, Math.min(1.42, targetZoom - e.deltaY * 0.0008));
}}, {{ passive: false }});

function rot3(p, ax, ay, az = 0) {{
  let [x, y, z] = p;
  if (az) {{
    const cz = Math.cos(az), sz = Math.sin(az);
    [x, y] = [x * cz - y * sz, x * sz + y * cz];
  }}
  const cy = Math.cos(ay), sy = Math.sin(ay);
  [x, z] = [x * cy + z * sy, -x * sy + z * cy];
  const cx = Math.cos(ax), sx = Math.sin(ax);
  [y, z] = [y * cx - z * sx, y * sx + z * cx];
  return [x, y, z];
}}

function project(p, cx, cy, scale) {{
  const dist = 4.6;
  const f = dist / (dist + p[2]);
  return [cx + p[0] * scale * f, cy + p[1] * scale * f, f, p[2]];
}}

function drawRing(cx, cy, scale, radius, tiltX, tiltY, spin, color, dashed = false, ticks = 0) {{
  const segs = 96;
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i <= segs; i++) {{
    const a = (i / segs) * Math.PI * 2 + spin;
    const raw = [Math.cos(a) * radius, 0, Math.sin(a) * radius];
    const r1 = rot3(raw, tiltX, tiltY);
    const pr = project(r1, cx, cy, scale);
    if (i === 0) ctx.moveTo(pr[0], pr[1]);
    else ctx.lineTo(pr[0], pr[1]);
  }}
  if (dashed) ctx.setLineDash([4, 7]);
  ctx.strokeStyle = color;
  ctx.lineWidth = dashed ? 1.15 : 1.45;
  ctx.stroke();
  ctx.setLineDash([]);

  if (ticks > 0) {{
    for (let i = 0; i < ticks; i++) {{
      const a = (i / ticks) * Math.PI * 2 + spin;
      const p1 = project(rot3([Math.cos(a) * (radius - 0.05), 0, Math.sin(a) * (radius - 0.05)], tiltX, tiltY), cx, cy, scale);
      const p2 = project(rot3([Math.cos(a) * (radius + 0.05), 0, Math.sin(a) * (radius + 0.05)], tiltX, tiltY), cx, cy, scale);
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = color;
      ctx.lineWidth = i % 3 === 0 ? 1.8 : 0.9;
      ctx.stroke();
    }}
  }}

  // Glowing orbital beacon
  const ba = spin * 1.8;
  const bp = project(rot3([Math.cos(ba) * radius, 0, Math.sin(ba) * radius], tiltX, tiltY), cx, cy, scale);
  const bg = ctx.createRadialGradient(bp[0], bp[1], 0, bp[0], bp[1], 11);
  bg.addColorStop(0, "rgba(255, 250, 232, 0.95)");
  bg.addColorStop(0.4, color);
  bg.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = bg;
  ctx.beginPath();
  ctx.arc(bp[0], bp[1], 11, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}}

const lightKey = norm([0.65, -0.75, -0.82]);
const lightRim = norm([-0.82, 0.35, -0.45]);

function render() {{
  time += 0.016;
  if (!dragging) {{
    rotY += PALETTE.speed + velY;
    velY *= 0.92;
    velX *= 0.92;
    rotX = Math.max(-1.25, Math.min(1.25, rotX + velX));
  }}
  zoom += (targetZoom - zoom) * 0.08;

  const w = canvas.getBoundingClientRect().width;
  const h = canvas.getBoundingClientRect().height;
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.48;
  const pulse = 1 + Math.sin(time * (STATE.approved ? 1.8 : 3.2)) * 0.025;
  const scale = Math.min(w, h) * 0.255 * zoom * pulse;

  // Ambient halo behind core
  const halo = ctx.createRadialGradient(cx, cy, scale * 0.12, cx, cy, scale * 2.1);
  halo.addColorStop(0, PALETTE.glowCss);
  halo.addColorStop(0.45, "rgba(18, 62, 76, 0.14)");
  halo.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, scale * 2.1, 0, Math.PI * 2);
  ctx.fill();

  // Floor reflection ellipse
  const floor = ctx.createRadialGradient(cx, cy + scale * 1.48, 4, cx, cy + scale * 1.48, scale * 1.15);
  floor.addColorStop(0, PALETTE.glowCss);
  floor.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = floor;
  ctx.save();
  ctx.scale(1, 0.22);
  ctx.beginPath();
  ctx.arc(cx, (cy + scale * 1.48) / 0.22, scale * 1.15, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Prepare particles sorted into back and front layers
  const projectedParticles = particles.map((pt) => {{
    pt.theta += pt.speed;
    const x = pt.r * Math.sin(pt.phi) * Math.cos(pt.theta);
    const y = pt.r * Math.cos(pt.phi) * 0.85;
    const z = pt.r * Math.sin(pt.phi) * Math.sin(pt.theta);
    const r = rot3([x, y, z], rotX * 0.45, rotY * 0.35);
    const pr = project(r, cx, cy, scale);
    return {{ ...pr, pt }};
  }});

  const drawParticles = (list) => {{
    for (const p of list) {{
      const tw = 0.45 + 0.55 * Math.sin(time * 2.4 + p.pt.phase);
      const alpha = Math.max(0.12, Math.min(0.95, tw * (0.45 + p.pt.r * 0.14) * p[2]));
      const rgb = p.pt.alt ? PALETTE.particleAlt : PALETTE.particleRgb;
      ctx.fillStyle = `rgba(${{rgb[0]}}, ${{rgb[1]}}, ${{rgb[2]}}, ${{alpha.toFixed(2)}})`;
      ctx.beginPath();
      ctx.arc(p[0], p[1], Math.max(0.9, p.pt.size * p[2]), 0, Math.PI * 2);
      ctx.fill();
    }}
  }};

  drawParticles(projectedParticles.filter((p) => p[3] >= 0));

  // Back orbital rings
  drawRing(cx, cy, scale, 1.56, rotX + 0.52, rotY * 0.4 + 0.35, time * 0.42, PALETTE.ringA, false, 24);
  drawRing(cx, cy, scale, 1.88, rotX - 0.68, -rotY * 0.3 - 0.4, -time * 0.28, PALETTE.ringB, true, 0);

  // Transform crystal vertices
  const tVerts = baseVerts.map((v) => rot3(v, rotX, rotY, time * 0.08));
  const pVerts = tVerts.map((v) => project(v, cx, cy, scale));

  // Inner glowing pulse orb
  const orb = ctx.createRadialGradient(cx, cy, 0, cx, cy, scale * 0.65);
  orb.addColorStop(0, "rgba(255, 250, 232, 0.55)");
  orb.addColorStop(0.55, PALETTE.glowCss);
  orb.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = orb;
  ctx.beginPath();
  ctx.arc(cx, cy, scale * 0.65, 0, Math.PI * 2);
  ctx.fill();

  // Compute & depth-sort faces
  const renderFaces = [];
  for (const [i, j, k] of faces) {{
    const a = tVerts[i], b = tVerts[j], c = tVerts[k];
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    // Ensure outward normal
    const mx = (a[0] + b[0] + c[0]) / 3;
    const my = (a[1] + b[1] + c[1]) / 3;
    const mz = (a[2] + b[2] + c[2]) / 3;
    if (nx * mx + ny * my + nz * mz < 0) {{ nx = -nx; ny = -ny; nz = -nz; }}

    // Back-face cull softly for translucent gem feel
    const isFront = nz < 0.08;
    const diff = Math.max(0, -(nx * lightKey[0] + ny * lightKey[1] + nz * lightKey[2]));
    const rim = Math.pow(Math.max(0, -(nx * lightRim[0] + ny * lightRim[1] + nz * lightRim[2])), 2.2);
    const spec = Math.pow(diff, 7.5) * 0.55;
    renderFaces.push({{ i, j, k, z: mz, diff, rim, spec, isFront }});
  }}
  renderFaces.sort((a, b) => b.z - a.z);

  for (const f of renderFaces) {{
    const pa = pVerts[f.i], pb = pVerts[f.j], pc = pVerts[f.k];
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.lineTo(pc[0], pc[1]);
    ctx.closePath();

    const base = PALETTE.coreRgb;
    const rimC = PALETTE.rimRgb;
    const kShade = 0.22 + f.diff * 0.72;
    const r = Math.min(255, Math.round(base[0] * kShade + rimC[0] * f.rim * 0.52 + 255 * f.spec));
    const g = Math.min(255, Math.round(base[1] * kShade + rimC[1] * f.rim * 0.48 + 252 * f.spec));
    const b = Math.min(255, Math.round(base[2] * kShade + rimC[2] * f.rim * 0.36 + 240 * f.spec));
    const alpha = f.isFront ? 0.74 : 0.16;

    ctx.fillStyle = `rgba(${{r}}, ${{g}}, ${{b}}, ${{alpha}})`;
    ctx.fill();

    if (f.isFront) {{
      const ec = PALETTE.edgeRgb;
      ctx.strokeStyle = `rgba(${{ec[0]}}, ${{ec[1]}}, ${{ec[2]}}, ${{(0.22 + f.rim * 0.35).toFixed(2)}})`;
      ctx.lineWidth = 0.85;
      ctx.stroke();
    }}
  }}

  // Front orbiting nodes
  drawParticles(projectedParticles.filter((p) => p[3] < 0));

  requestAnimationFrame(render);
}}
requestAnimationFrame(render);
</script>
</body>
</html>
"""

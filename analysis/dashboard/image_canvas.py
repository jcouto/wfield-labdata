"""Browser-side image tools for the dashboard (Streamlit components v2).

Drawing, dragging, sliders, zoom and pan all run in the browser, so the image
follows the mouse with no server round trip. Python only receives the result
when an edit ends (mouse release, slider release, Enter), to keep it for Save.

Four tools share one component (``data.mode``):

- ``manual`` / ``landmarks`` — atlas alignment (Atlas Alignment tab). The math
  matches ``build_atlas_transform`` and ``similarity_from_landmarks``.
- ``circle`` — points on the imaging-window edge and their circle fit
  (Window mask tab); the fit is skimage's ``CircleModel``.
- ``overlay`` — a 2P image placed on the widefield reference
  (Imaging Reference tab); the transform is ``build_alignment_transform``.

Coordinates are pixel indices (pixel centres at integers).
"""
import base64

import numpy as np
import streamlit as st

__all__ = ['available', 'image_url', 'display_rgb', 'jpeg_url', 'contours_payload',
           'manual_canvas', 'landmarks_canvas', 'circle_canvas', 'overlay_canvas']

_CSS = r"""
.wf { font-family: var(--st-font, sans-serif); font-size: 13px; color: var(--st-text-color, #222); }
.wf .controls { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
                gap: 4px 14px; margin-bottom: 6px; align-items: center; }
.wf label { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.wf label span { min-width: 92px; }
.wf input[type=number] { width: 84px; font: inherit; padding: 1px 3px; }
.wf input[type=range] { flex: 1; min-width: 60px; }
.wf .row { display: flex; gap: 8px; }
.wf .pane { flex: 1; min-width: 0; }
.wf .pane .title { font-weight: 600; margin: 2px 0; }
.wf canvas { width: 100%; display: block; background: #000; border-radius: 4px;
             touch-action: none; outline: none; cursor: crosshair; }
.wf canvas:focus { box-shadow: 0 0 0 2px var(--st-primary-color, #ff4b4b); }
.wf .status { margin-top: 4px; font-variant-numeric: tabular-nums; }
.wf .hint { margin-top: 2px; opacity: 0.65; font-size: 12px; }
.wf button { font: inherit; padding: 2px 10px; border-radius: 4px; cursor: pointer;
             border: 1px solid rgba(128, 128, 128, 0.5); background: transparent; color: inherit; }
.wf .bad { color: #d33; font-weight: 600; }
.wf .controls .buttons { display: flex; gap: 6px; }
"""

_JS = r"""
const MIN_ZOOM = 0.2, MAX_ZOOM = 64;

function decodeContours(b64, lengths) {
  // base64 int16 micrometres -> list of Float64Array [x0, y0, x1, y1, ...] in mm
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const all = new Int16Array(bytes.buffer);
  const out = []; let k = 0;
  for (const n of lengths) {
    const c = new Float64Array(2 * n);
    for (let i = 0; i < 2 * n; i++) c[i] = all[k + i] / 1000;
    out.push(c); k += 2 * n;
  }
  return out;
}

function manualMatrix(p) {
  // build_atlas_transform: atlas mm -> image px as [a, b, c, d, e, f]
  const th = p.rot * Math.PI / 180, cs = Math.cos(th), sn = Math.sin(th);
  let sx = p.scale * p.ratio / p.res; const sy = p.scale / p.res;
  if (p.mirror) sx = -sx;
  return [sx * cs, -sy * sn, p.rx, sx * sn, sy * cs, p.ry];
}

function similarityFit(src, dst) {
  // least-squares similarity src -> dst (no reflection); same as skimage's Umeyama in 2-D
  const n = src.length;
  let msx = 0, msy = 0, mdx = 0, mdy = 0;
  for (let i = 0; i < n; i++) { msx += src[i][0]; msy += src[i][1]; mdx += dst[i][0]; mdy += dst[i][1]; }
  msx /= n; msy /= n; mdx /= n; mdy /= n;
  let ss = 0, a = 0, b = 0;
  for (let i = 0; i < n; i++) {
    const xs = src[i][0] - msx, ys = src[i][1] - msy, xd = dst[i][0] - mdx, yd = dst[i][1] - mdy;
    ss += xs * xs + ys * ys; a += xs * xd + ys * yd; b += xs * yd - ys * xd;
  }
  if (!(ss > 0)) return null;
  a /= ss; b /= ss;
  return [a, -b, mdx - (a * msx - b * msy), b, a, mdy - (b * msx + a * msy)];
}

const apply = (M, x, y) => [M[0] * x + M[1] * y + M[2], M[3] * x + M[4] * y + M[5]];
const fin = (v) => typeof v === 'number' && Number.isFinite(v);

class View {
  // image on a canvas with zoom (wheel) and pan (drag on empty space)
  constructor(canvas, onDraw) {
    this.c = canvas; this.ctx = canvas.getContext('2d'); this.onDraw = onDraw;
    this.w = 1; this.h = 1; this.s = 1; this.ox = 0; this.oy = 0; this.dpr = 1;
    this.img = null; this.src = null; this.zoomed = false; this.pending = false;
    new ResizeObserver(() => this.resize()).observe(canvas);
  }
  setImage(src, w, h) {
    const sizeChanged = w !== this.w || h !== this.h;
    this.w = w; this.h = h;
    if (src !== this.src) {
      this.src = src; const img = new Image();
      img.onload = () => { this.img = img; this.redraw(); };
      img.src = src;
    }
    if (sizeChanged) { this.zoomed = false; this.resize(); }
  }
  resize() {
    const cw = this.c.clientWidth || 300;
    const ch = Math.max(120, Math.min(Math.round(cw * this.h / this.w), Math.round(window.innerHeight * 0.8)));
    this.c.style.height = ch + 'px';
    this.dpr = window.devicePixelRatio || 1;
    this.c.width = Math.round(cw * this.dpr); this.c.height = Math.round(ch * this.dpr);
    this.cw = cw; this.ch = ch;
    if (!this.zoomed) this.fit(); else this.redraw();
  }
  fit() {
    this.s = Math.min(this.cw / this.w, this.ch / this.h);
    this.ox = (this.cw - this.w * this.s) / 2 + 0.5 * this.s;
    this.oy = (this.ch - this.h * this.s) / 2 + 0.5 * this.s;
    this.zoomed = false; this.redraw();
  }
  fitBox(x0, y0, x1, y1, pad = 0.4) {
    const bw = (x1 - x0) * (1 + 2 * pad), bh = (y1 - y0) * (1 + 2 * pad);
    const s0 = Math.min(this.cw / this.w, this.ch / this.h);
    this.s = Math.min(Math.max(Math.min(this.cw / bw, this.ch / bh), s0 * MIN_ZOOM), s0 * MAX_ZOOM);
    this.ox = this.cw / 2 - this.s * (x0 + x1) / 2; this.oy = this.ch / 2 - this.s * (y0 + y1) / 2;
    this.zoomed = true; this.redraw();
  }
  X(x) { return this.ox + this.s * x; }
  Y(y) { return this.oy + this.s * y; }
  toImage(X, Y) { return [(X - this.ox) / this.s, (Y - this.oy) / this.s]; }
  zoomAt(X, Y, f) {
    const [x, y] = this.toImage(X, Y), s0 = Math.min(this.cw / this.w, this.ch / this.h);
    this.s = Math.min(Math.max(this.s * f, s0 * MIN_ZOOM), s0 * MAX_ZOOM);
    this.ox = X - this.s * x; this.oy = Y - this.s * y; this.zoomed = true; this.redraw();
  }
  redraw() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.draw(); });
  }
  draw() {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, this.cw, this.ch);
    if (this.img) {
      ctx.imageSmoothingEnabled = this.s < 3;
      ctx.drawImage(this.img, this.ox - 0.5 * this.s, this.oy - 0.5 * this.s, this.w * this.s, this.h * this.s);
    }
    this.onDraw(ctx, this);
  }
  contours(ctx, contours, M, color, width = 1) {
    if (!M || !contours) return;
    ctx.beginPath();
    for (const c of contours) {
      for (let i = 0; i < c.length; i += 2) {
        const X = this.X(M[0] * c[i] + M[1] * c[i + 1] + M[2]), Y = this.Y(M[3] * c[i] + M[4] * c[i + 1] + M[5]);
        if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y);
      }
    }
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  }
  points(ctx, pts, color, active, labels = true) {
    ctx.font = '12px sans-serif'; ctx.textBaseline = 'bottom';
    pts.forEach((p, i) => {
      if (!p) return;
      const X = this.X(p[0]), Y = this.Y(p[1]), r = i === active ? 7 : 5;
      ctx.beginPath(); ctx.arc(X, Y, r, 0, 2 * Math.PI);
      ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = i === active ? 2.5 : 1.5;
      ctx.strokeStyle = labels ? '#fff' : '#000'; ctx.stroke();
      if (!labels) return;
      ctx.lineWidth = 3; ctx.strokeStyle = '#000'; ctx.strokeText(String(i + 1), X + r + 2, Y - r);
      ctx.fillStyle = '#fff'; ctx.fillText(String(i + 1), X + r + 2, Y - r);
    });
  }
}

function attachPointer(view, h) {
  // h: hit(X, Y) -> handle | null, dragStart(handle, x0, y0), drag(handle, x, y),
  //    dragEnd(handle), click(x, y, handle), remove(handle), hover(handle).
  // Dragging a handle moves it; dragging elsewhere (or with shift) pans.
  const c = view.c; let st = null;
  const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  c.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const [X, Y] = pos(e);
    st = { X0: X, Y0: Y, handle: h.hit(X, Y), moved: false, ox: view.ox, oy: view.oy, pan: e.shiftKey };
    c.setPointerCapture(e.pointerId); c.focus({ preventScroll: true }); e.preventDefault();   // no jump under the mouse
  });
  c.addEventListener('pointermove', (e) => {
    const [X, Y] = pos(e);
    if (!st) {
      const hd = h.hit(X, Y);
      c.style.cursor = hd !== null ? 'grab' : 'crosshair';
      if (h.hover) h.hover(hd);
      return;
    }
    if (!st.moved && Math.hypot(X - st.X0, Y - st.Y0) < 3) return;
    if (!st.moved && st.handle !== null && !st.pan && h.dragStart) h.dragStart(st.handle, ...view.toImage(st.X0, st.Y0));
    st.moved = true;
    if (st.handle !== null && !st.pan) { c.style.cursor = 'grabbing'; const [x, y] = view.toImage(X, Y); h.drag(st.handle, x, y); }
    else { view.ox = st.ox + X - st.X0; view.oy = st.oy + Y - st.Y0; view.zoomed = true; view.redraw(); }
  });
  const end = () => {
    if (!st) return;
    const s = st; st = null;
    if (!s.moved) { const [x, y] = view.toImage(s.X0, s.Y0); h.click(x, y, s.handle); }
    else if (s.handle !== null && !s.pan) h.dragEnd(s.handle);
  };
  c.addEventListener('pointerup', end);
  c.addEventListener('pointercancel', () => { st = null; });
  c.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    const [X, Y] = pos(e), hd = h.hit(X, Y);
    if (hd !== null && h.remove) h.remove(hd);
  });
  c.addEventListener('wheel', (e) => {
    e.preventDefault();
    const [X, Y] = pos(e);
    view.zoomAt(X, Y, Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)));
  }, { passive: false });
}

const fmt = (v, d) => (fin(v) ? v.toFixed(d) : '–');

class ManualApp {
  constructor(root, api) {
    this.api = api; this.p = null; this.rev = null;
    root.innerHTML = `
      <div class="controls">
        <label><span>Bregma x (px)</span><input type="number" data-k="rx" step="0.5"></label>
        <label><span>Bregma y (px)</span><input type="number" data-k="ry" step="0.5"></label>
        <label><span>Resolution (mm/px)</span><input type="number" data-k="res" step="0.0001" min="0.00001"></label>
        <label><span>Mirror X</span><input type="checkbox" data-k="mirror"></label>
        <label><span>Rotation (°)</span><input type="range" data-k="rot" min="-180" max="180" step="0.1"><input type="number" data-k="rot" step="0.1"></label>
        <label><span>Scale</span><input type="range" data-k="scale" min="0.2" max="5" step="0.001"><input type="number" data-k="scale" step="0.001"></label>
        <label><span>X/Y ratio</span><input type="range" data-k="ratio" min="0.5" max="2" step="0.001"><input type="number" data-k="ratio" step="0.001"></label>
        <label><button data-act="fit">Fit view</button></label>
      </div>
      <canvas tabindex="0"></canvas>
      <div class="status"></div>
      <div class="hint">Click or drag the red cross to place bregma · arrow keys nudge it (shift ×10) ·
        scroll to zoom, drag to pan · values are kept when you release (Save below).</div>`;
    this.inputs = [...root.querySelectorAll('input[data-k]')];
    this.status = root.querySelector('.status');
    this.view = new View(root.querySelector('canvas'), (ctx, v) => this.draw(ctx, v));
    root.querySelector('[data-act=fit]').onclick = () => this.view.fit();
    for (const el of this.inputs) {
      const k = el.dataset.k;
      el.addEventListener('input', () => {
        const val = k === 'mirror' ? el.checked : parseFloat(el.value);
        if (k !== 'mirror' && !fin(val)) return;
        if (k === 'res' && !(val > 0)) return;
        this.p[k] = val; this.sync(el); this.view.redraw();
      });
      el.addEventListener('change', () => this.commit());
    }
    attachPointer(this.view, {
      hit: (X, Y) => (this.p && Math.hypot(X - this.view.X(this.p.rx), Y - this.view.Y(this.p.ry)) < 14 ? 'bregma' : null),
      drag: (_, x, y) => this.move(x, y),
      dragEnd: () => this.commit(),
      click: (x, y) => { this.move(x, y); this.commit(); },
    });
    const c = this.view.c;
    c.addEventListener('keydown', (e) => {
      const d = e.shiftKey ? 10 : 1;
      const k = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, -d], ArrowDown: [0, d] }[e.key];
      if (!k || !this.p) return;
      e.preventDefault(); this.move(this.p.rx + k[0], this.p.ry + k[1]);
    });
    c.addEventListener('keyup', (e) => { if (e.key.startsWith('Arrow')) this.commit(); });
  }
  update(data, fresh) {
    if (data.contours_b64 !== this.contoursKey) {
      this.contoursKey = data.contours_b64; this.contours = decodeContours(data.contours_b64, data.lengths);
    }
    this.circle = data.circle;
    if (fresh || data.rev !== this.rev) { this.p = { ...data.params }; this.rev = data.rev; this.sync(); }
    this.view.setImage(data.image, data.w, data.h);
    this.view.redraw();
  }
  move(x, y) { this.p.rx = Math.round(x * 10) / 10; this.p.ry = Math.round(y * 10) / 10; this.sync(); this.view.redraw(); }
  sync(except) {
    for (const el of this.inputs) {
      if (el === except) continue;
      const v = this.p[el.dataset.k];
      if (el.type === 'checkbox') el.checked = !!v;
      else el.value = el.dataset.k === 'res' ? Number(v).toFixed(5) : (el.type === 'range' ? v : Number(v).toFixed(el.dataset.k.startsWith('r') && el.dataset.k !== 'ratio' ? 1 : 3));
    }
    const M = manualMatrix(this.p), ppm = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
    this.status.textContent = `bregma (${fmt(this.p.rx, 1)}, ${fmt(this.p.ry, 1)}) px · rotation ${fmt(this.p.rot, 1)}° · ` +
      `${fmt(ppm, 1)} px/mm (${fmt(1 / ppm, 5)} mm/px)${this.p.mirror ? ' · mirrored' : ''}`;
  }
  commit() { if (this.p) this.api.setStateValue('params', { ...this.p }); }
  draw(ctx, v) {
    if (!this.p) return;
    if (this.circle) {
      ctx.beginPath(); ctx.arc(v.X(this.circle[0]), v.Y(this.circle[1]), this.circle[2] * v.s, 0, 2 * Math.PI);
      ctx.strokeStyle = 'rgba(0, 200, 255, 0.8)'; ctx.lineWidth = 1.5; ctx.stroke();
    }
    v.contours(ctx, this.contours, manualMatrix(this.p), '#ffa500', 1.2);
    const X = v.X(this.p.rx), Y = v.Y(this.p.ry);
    for (const [col, w] of [['#fff', 4], ['#f00', 2]]) {
      ctx.beginPath(); ctx.moveTo(X - 11, Y); ctx.lineTo(X + 11, Y); ctx.moveTo(X, Y - 11); ctx.lineTo(X, Y + 11);
      ctx.strokeStyle = col; ctx.lineWidth = w; ctx.stroke();
    }
  }
}

class LandmarksApp {
  constructor(root, api) {
    this.api = api; this.pairs = []; this.rev = null; this.M = null; this.err = []; this.active = null;
    root.innerHTML = `
      <div class="row">
        <div class="pane"><div class="title">Widefield (blue) · fitted atlas with ≥ 2 pairs</div><canvas tabindex="0" data-v="wf"></canvas></div>
        <div class="pane"><div class="title">Atlas (orange)</div><canvas tabindex="0" data-v="at"></canvas></div>
      </div>
      <div class="status"></div>
      <div class="hint">Click a point on each image to add a pair (numbers match) · drag a point to move it ·
        right-click a point to remove it (the next click on that image re-places it) ·
        scroll to zoom, drag to pan · <button data-act="fit">Fit views</button> <button data-act="clear">Clear all</button></div>`;
    this.status = root.querySelector('.status');
    this.wf = new View(root.querySelector('[data-v=wf]'), (ctx, v) => this.drawWf(ctx, v));
    this.at = new View(root.querySelector('[data-v=at]'), (ctx, v) => this.drawAt(ctx, v));
    root.querySelector('[data-act=fit]').onclick = () => { this.wf.fit(); this.at.fit(); };
    root.querySelector('[data-act=clear]').onclick = () => { this.pairs = []; this.changed(); this.commit(); };
    this.bind(this.wf, 0, (x, y) => [x, y], (x, y) => [x, y]);
    this.bind(this.at, 2, (x, y) => this.pxToMm(x, y), (x, y) => this.mmToPx(x, y));
  }
  pxToMm(x, y) { return [(x - this.ref[0]) * this.res, (y - this.ref[1]) * this.res]; }
  mmToPx(x, y) { return [x / this.res + this.ref[0], y / this.res + this.ref[1]]; }
  side(i, o) { const r = this.pairs[i]; return fin(r[o]) && fin(r[o + 1]) ? [r[o], r[o + 1]] : null; }
  bind(view, o, toStore, toView) {
    attachPointer(view, {
      hit: (X, Y) => {
        let best = null, bd = 12;
        this.pairs.forEach((_, i) => {
          const p = this.side(i, o); if (!p) return;
          const [x, y] = toView(p[0], p[1]), d = Math.hypot(X - view.X(x), Y - view.Y(y));
          if (d < bd) { bd = d; best = i; }
        });
        return best;
      },
      drag: (i, x, y) => { [this.pairs[i][o], this.pairs[i][o + 1]] = toStore(x, y); this.changed(); },
      dragEnd: () => this.commit(),
      click: (x, y, hd) => {
        if (hd !== null) return;                     // a click on a point does nothing
        const v = toStore(x, y);
        let r = this.pairs.find((r) => !(fin(r[o]) && fin(r[o + 1])));
        if (!r) { r = [NaN, NaN, NaN, NaN]; this.pairs.push(r); }
        r[o] = v[0]; r[o + 1] = v[1];
        this.changed(); this.commit();
      },
      remove: (i) => {
        this.pairs[i][o] = NaN; this.pairs[i][o + 1] = NaN;
        if (!this.pairs[i].some(fin)) this.pairs.splice(i, 1);
        this.changed(); this.commit();
      },
      hover: (i) => { if (i !== this.active) { this.active = i; this.wf.redraw(); this.at.redraw(); } },
    });
  }
  update(data, fresh) {
    if (data.contours_b64 !== this.contoursKey) {
      this.contoursKey = data.contours_b64; this.contours = decodeContours(data.contours_b64, data.lengths);
    }
    this.ref = data.atlas_ref; this.res = data.atlas_res;
    this.T = [1 / this.res, 0, this.ref[0], 0, 1 / this.res, this.ref[1]];   // atlas mm -> atlas px
    if (fresh || data.rev !== this.rev) {
      this.rev = data.rev;
      this.pairs = (data.pairs || []).map((r) => r.map((v) => (v === null ? NaN : v)));
    }
    this.wf.setImage(data.image, data.w, data.h);
    this.at.setImage(data.atlas_image, data.aw, data.ah);
    this.changed();
  }
  changed() {
    const done = this.pairs.map((r, i) => i).filter((i) => this.pairs[i].every(fin));
    this.M = done.length >= 2 ? similarityFit(done.map((i) => [this.pairs[i][2], this.pairs[i][3]]),
                                              done.map((i) => [this.pairs[i][0], this.pairs[i][1]])) : null;
    this.err = this.pairs.map((r, i) => {
      if (!this.M || !r.every(fin)) return NaN;
      const [x, y] = apply(this.M, r[2], r[3]); return Math.hypot(x - r[0], y - r[1]);
    });
    const e = this.err.filter(fin), rms = e.length ? Math.sqrt(e.reduce((a, b) => a + b * b, 0) / e.length) : NaN;
    const worst = e.length >= 3 && Math.max(...e) > 1 ? this.err.indexOf(Math.max(...e)) : -1;
    const nwf = this.pairs.filter((r) => fin(r[0])).length, nat = this.pairs.filter((r) => fin(r[2])).length;
    let html = `Image points <b>${nwf}</b> · atlas points <b>${nat}</b> · pairs <b>${done.length}</b>`;
    if (this.M) {
      const ppm = Math.sqrt(Math.abs(this.M[0] * this.M[4] - this.M[1] * this.M[3]));
      html += ` · RMS <b>${fmt(rms, 1)} px</b> · ${fmt(ppm, 1)} px/mm · errors: ` +
        this.err.map((v, i) => (fin(v) ? `<span class="${i === worst ? 'bad' : ''}">${i + 1}: ${v.toFixed(1)}</span>` : null))
          .filter((s) => s).join(' · ');
    } else html += ' — add at least 2 complete pairs to fit the atlas';
    this.status.innerHTML = html;
    this.wf.redraw(); this.at.redraw();
  }
  commit() {
    this.api.setStateValue('pairs', this.pairs.map((r) => r.map((v) => (fin(v) ? v : null))));
  }
  drawWf(ctx, v) {
    v.contours(ctx, this.contours, this.M, '#ffa500', 1.2);
    v.points(ctx, this.pairs.map((_, i) => this.side(i, 0)), '#008cff', this.active);
  }
  drawAt(ctx, v) {
    v.contours(ctx, this.contours, this.T, 'rgba(90, 200, 255, 0.9)', 1);
    v.points(ctx, this.pairs.map((_, i) => { const p = this.side(i, 2); return p && this.mmToPx(p[0], p[1]); }),
             '#ff7800', this.active);
  }
}

function circleFit(pts) {
  // skimage CircleModel.estimate: algebraic least-squares centre, radius = RMS distance
  const n = pts.length; if (n < 3) return null;
  let mx = 0, my = 0;
  for (const [x, y] of pts) { mx += x; my += y; }
  mx /= n; my /= n;
  let sxx = 0, sxy = 0, syy = 0, sxf = 0, syf = 0;
  for (const [x0, y0] of pts) {
    const x = x0 - mx, y = y0 - my, f = x * x + y * y;
    sxx += x * x; sxy += x * y; syy += y * y; sxf += x * f; syf += y * f;
  }
  const det = sxx * syy - sxy * sxy;
  if (!(Math.abs(det) > 1e-9 * (sxx + syy) ** 2)) return null;      // collinear
  const cx = 0.5 * (syy * sxf - sxy * syf) / det, cy = 0.5 * (sxx * syf - sxy * sxf) / det;
  let r2 = 0;
  for (const [x, y] of pts) r2 += (x - mx - cx) ** 2 + (y - my - cy) ** 2;
  return [cx + mx, cy + my, Math.sqrt(r2 / n)];
}

class CircleApp {
  // points on the edge of the imaging window -> fitted circle (Window mask tab)
  constructor(root, api) {
    this.api = api; this.pts = []; this.rev = null; this.active = null; this.circle = null;
    root.innerHTML = `
      <canvas tabindex="0"></canvas>
      <div class="status"></div>
      <div class="hint">Click the edge of the imaging window to add points (3 or more fit the circle) ·
        drag a point to move it · right-click a point to remove it · scroll to zoom, drag to pan ·
        <button data-act="undo">Undo last</button> <button data-act="clear">Clear all</button>
        <button data-act="fit">Fit view</button></div>`;
    this.status = root.querySelector('.status');
    this.view = new View(root.querySelector('canvas'), (ctx, v) => this.draw(ctx, v));
    root.querySelector('[data-act=fit]').onclick = () => this.view.fit();
    root.querySelector('[data-act=undo]').onclick = () => { this.pts.pop(); this.changed(); this.commit(); };
    root.querySelector('[data-act=clear]').onclick = () => { this.pts = []; this.changed(); this.commit(); };
    attachPointer(this.view, {
      hit: (X, Y) => {
        let best = null, bd = 10;
        this.pts.forEach((p, i) => {
          const d = Math.hypot(X - this.view.X(p[0]), Y - this.view.Y(p[1]));
          if (d < bd) { bd = d; best = i; }
        });
        return best;
      },
      drag: (i, x, y) => { this.pts[i] = [x, y]; this.changed(); },
      dragEnd: () => this.commit(),
      click: (x, y, hd) => { if (hd !== null) return; this.pts.push([x, y]); this.changed(); this.commit(); },
      remove: (i) => { this.pts.splice(i, 1); this.changed(); this.commit(); },
      hover: (i) => { if (i !== this.active) { this.active = i; this.view.redraw(); } },
    });
  }
  update(data, fresh) {
    this.windowMm = data.window_mm;
    if (fresh || data.rev !== this.rev) { this.rev = data.rev; this.pts = (data.points || []).map((p) => [p[0], p[1]]); }
    this.view.setImage(data.image, data.w, data.h);
    this.changed();
  }
  changed() {
    this.circle = circleFit(this.pts);
    const n = this.pts.length;
    if (this.circle) {
      const [xc, yc, r] = this.circle;
      const dev = Math.max(...this.pts.map(([x, y]) => Math.abs(Math.hypot(x - xc, y - yc) - r)));
      const res = fin(this.windowMm) && r > 0 ? this.windowMm / (2 * r) : NaN;
      this.status.innerHTML = `Points <b>${n}</b> · centre (${fmt(xc, 1)}, ${fmt(yc, 1)}) px · radius <b>${fmt(r, 1)} px</b>` +
        ` · resolution <b>${fmt(res, 5)} mm/px</b> (${fmt(this.windowMm, 2)} mm window) · largest point deviation ${fmt(dev, 1)} px`;
    } else {
      this.status.innerHTML = n >= 3 ? `Points <b>${n}</b> — they lie on a line; add points around the edge`
                                     : `Click at least 3 points on the window edge (${n} so far)`;
    }
    this.view.redraw();
  }
  commit() { this.api.setStateValue('points', this.pts.map((p) => [p[0], p[1]])); }
  draw(ctx, v) {
    if (this.circle) {
      const [xc, yc, r] = this.circle, X = v.X(xc), Y = v.Y(yc);
      ctx.beginPath(); ctx.arc(X, Y, r * v.s, 0, 2 * Math.PI);
      ctx.strokeStyle = '#ff3c3c'; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X - 6, Y); ctx.lineTo(X + 6, Y); ctx.moveTo(X, Y - 6); ctx.lineTo(X, Y + 6);
      ctx.lineWidth = 1.5; ctx.stroke();
    }
    v.points(ctx, this.pts, '#32ff32', this.active, false);
  }
}

function alignmentMatrix(p, fw, fh) {
  // build_alignment_transform: 2P (col, row) -> reference (col, row) as [a, b, c, d, e, f]
  const th = p.rot * Math.PI / 180, cs = Math.cos(th), sn = Math.sin(th);
  const sx = p.scale * p.ratio, sy = p.scale, cx = fw / 2, cy = fh / 2;
  const a = sx * cs, b = -sy * sn, d = sx * sn, e = sy * cs;
  return [a, b, p.ox - (a * cx + b * cy), d, e, p.oy - (d * cx + e * cy)];
}

class OverlayApp {
  // 2P image placed on the widefield reference (Imaging Reference tab)
  constructor(root, api) {
    this.api = api; this.p = null; this.rev = null; this.fit = null; this.red = null; this.fitSrc = null;
    root.innerHTML = `
      <div class="controls">
        <label><span>Origin x (px)</span><input type="number" data-k="ox" step="0.5"></label>
        <label><span>Origin y (px)</span><input type="number" data-k="oy" step="0.5"></label>
        <label><span>Rotation (°)</span><input type="range" data-k="rot" min="-180" max="180" step="0.1"><input type="number" data-k="rot" step="0.1"></label>
        <label><span>Scale (px/px)</span><input type="range" data-k="scale" min="0.01" max="1" step="0.001"><input type="number" data-k="scale" step="0.001" min="0.0001"></label>
        <label><span>X/Y ratio</span><input type="range" data-k="ratio" min="0.5" max="2" step="0.001"><input type="number" data-k="ratio" step="0.001" min="0.01"></label>
        <label><span>Transpose 2P</span><input type="checkbox" data-k="transpose"></label>
        <label><span>2P opacity</span><input type="range" data-k="alpha" min="0" max="1" step="0.05"></label>
        <label><span>Color (WF green, 2P red)</span><input type="checkbox" data-k="color"></label>
        <div class="buttons"><button data-act="fit">Fit view</button><button data-act="zoom">Zoom to 2P</button></div>
      </div>
      <canvas tabindex="0"></canvas>
      <div class="status"></div>
      <div class="hint">Click to centre the 2P image there · drag it to move it · drag the round handle to rotate
        and the square one to scale · arrow keys nudge (shift ×10) · scroll to zoom, drag outside it (or shift-drag) to pan.</div>`;
    this.inputs = [...root.querySelectorAll('input[data-k]')];
    this.status = root.querySelector('.status');
    this.view = new View(root.querySelector('canvas'), (ctx, v) => this.draw(ctx, v));
    root.querySelector('[data-act=fit]').onclick = () => this.view.fit();
    root.querySelector('[data-act=zoom]').onclick = () => this.zoomToFov();
    for (const el of this.inputs) {
      const k = el.dataset.k;
      el.addEventListener('input', () => {
        const val = el.type === 'checkbox' ? el.checked : parseFloat(el.value);
        if (el.type !== 'checkbox' && !fin(val)) return;
        if ((k === 'scale' || k === 'ratio') && !(val > 0)) return;
        this.p[k] = val; this.sync(el); this.view.redraw();
      });
      el.addEventListener('change', () => this.commit());
    }
    const v = this.view;
    attachPointer(v, {
      hit: (X, Y) => {
        if (!this.p) return null;
        const hd = this.handles();
        if (Math.hypot(X - hd.rot[0], Y - hd.rot[1]) < 10) return 'rot';
        if (Math.hypot(X - hd.scale[0], Y - hd.scale[1]) < 10) return 'scale';
        return this.inside(X, Y) ? 'move' : null;
      },
      dragStart: (hd, x, y) => { this.start = { x, y, p: { ...this.p } }; },
      drag: (hd, x, y) => {
        const s = this.start, p0 = s.p;
        if (hd === 'move') { this.p.ox = p0.ox + x - s.x; this.p.oy = p0.oy + y - s.y; }
        else if (hd === 'rot') {
          let r = p0.rot + (Math.atan2(y - p0.oy, x - p0.ox) - Math.atan2(s.y - p0.oy, s.x - p0.ox)) * 180 / Math.PI;
          r = ((r + 180) % 360 + 360) % 360 - 180;
          this.p.rot = Math.round(r * 10) / 10;
        } else if (hd === 'scale') {
          const d0 = Math.hypot(s.x - p0.ox, s.y - p0.oy), d1 = Math.hypot(x - p0.ox, y - p0.oy);
          if (d0 > 0) this.p.scale = Math.max(1e-4, Math.round(p0.scale * d1 / d0 * 1e4) / 1e4);
        }
        this.round(); this.sync(); this.view.redraw();
      },
      dragEnd: () => this.commit(),
      click: (x, y, hd) => {
        if (hd === 'rot' || hd === 'scale') return;
        this.p.ox = x; this.p.oy = y; this.round(); this.sync(); this.view.redraw(); this.commit();
      },
    });
    const c = v.c;
    c.addEventListener('keydown', (e) => {
      const d = e.shiftKey ? 10 : 1;
      const k = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, -d], ArrowDown: [0, d] }[e.key];
      if (!k || !this.p) return;
      e.preventDefault(); this.p.ox += k[0]; this.p.oy += k[1]; this.round(); this.sync(); this.view.redraw();
    });
    c.addEventListener('keyup', (e) => { if (e.key.startsWith('Arrow')) this.commit(); });
  }
  update(data, fresh) {
    this.fw0 = data.fw; this.fh0 = data.fh;
    if (data.fit_image !== this.fitSrc) {
      this.fitSrc = data.fit_image; const img = new Image();
      img.onload = () => {
        const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
        const g = c.getContext('2d'); g.drawImage(img, 0, 0);
        g.globalCompositeOperation = 'multiply'; g.fillStyle = '#f00'; g.fillRect(0, 0, c.width, c.height);
        this.fit = img; this.red = c; this.view.redraw();
      };
      img.src = data.fit_image;
    }
    if (fresh || data.rev !== this.rev) { this.p = { ...data.params }; this.rev = data.rev; this.sync(); }
    this.view.setImage(data.image, data.w, data.h);
    this.view.redraw();
  }
  dims() { return this.p.transpose ? [this.fh0, this.fw0] : [this.fw0, this.fh0]; }
  matrix() { const [fw, fh] = this.dims(); return alignmentMatrix(this.p, fw, fh); }
  corners() {        // FOV outline in reference px
    const [fw, fh] = this.dims(), M = this.matrix();
    return [[-0.5, -0.5], [fw - 0.5, -0.5], [fw - 0.5, fh - 0.5], [-0.5, fh - 0.5]].map(([x, y]) => apply(M, x, y));
  }
  handles() {        // screen positions of the rotate (top edge, outside) and scale (corner) handles
    const v = this.view, q = this.corners().map(([x, y]) => [v.X(x), v.Y(y)]);
    const C = [v.X(this.p.ox), v.Y(this.p.oy)], m = [(q[0][0] + q[1][0]) / 2, (q[0][1] + q[1][1]) / 2];
    const L = Math.hypot(m[0] - C[0], m[1] - C[1]) || 1;
    return { rot: [m[0] + (m[0] - C[0]) / L * 22, m[1] + (m[1] - C[1]) / L * 22], scale: q[2], top: m, q };
  }
  inside(X, Y) {
    const q = this.handles().q; let ins = false;
    for (let i = 0, j = 3; i < 4; j = i++) {
      if ((q[i][1] > Y) !== (q[j][1] > Y) && X < (q[j][0] - q[i][0]) * (Y - q[i][1]) / (q[j][1] - q[i][1]) + q[i][0]) ins = !ins;
    }
    return ins;
  }
  zoomToFov() {
    const c = this.corners(), xs = c.map((p) => p[0]), ys = c.map((p) => p[1]);
    this.view.fitBox(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
  }
  round() { this.p.ox = Math.round(this.p.ox * 10) / 10; this.p.oy = Math.round(this.p.oy * 10) / 10; }
  sync(except) {
    for (const el of this.inputs) {
      if (el === except) continue;
      const k = el.dataset.k, v = this.p[k];
      if (el.type === 'checkbox') el.checked = !!v;
      else if (el.type === 'range') el.value = v;
      else el.value = Number(v).toFixed(k === 'ox' || k === 'oy' || k === 'rot' ? 1 : (k === 'scale' ? 4 : 3));
    }
    const [fw, fh] = this.dims(), p = this.p;
    this.status.textContent = `origin (${fmt(p.ox, 1)}, ${fmt(p.oy, 1)}) px · rotation ${fmt(p.rot, 1)}° · ` +
      `scale ${fmt(p.scale, 4)} (1 2P px → ${fmt(p.scale, 3)} × ${fmt(p.scale * p.ratio, 3)} ref px) · ` +
      `2P image ${fw} × ${fh} px → ${fmt(fw * p.scale * p.ratio, 0)} × ${fmt(fh * p.scale, 0)} ref px${p.transpose ? ' · transposed' : ''}`;
  }
  commit() { if (this.p) this.api.setStateValue('params', { ...this.p }); }
  draw(ctx, v) {
    if (!this.p) return;
    const p = this.p, M = this.matrix(), a = p.alpha;
    if (this.fit) {
      ctx.save();
      if (p.color) {       // reference -> (1-a, 1, 1-a) * ref, then add a * 2P in red
        const k = Math.round(255 * (1 - a));
        ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle = `rgb(${k}, 255, ${k})`;
        ctx.fillRect(0, 0, v.cw, v.ch);
        ctx.globalCompositeOperation = 'lighter';
      }
      ctx.globalAlpha = a;
      ctx.transform(v.s, 0, 0, v.s, v.ox, v.oy);                  // reference px -> screen
      ctx.transform(M[0], M[3], M[1], M[4], M[2], M[5]);          // 2P px -> reference px
      if (p.transpose) ctx.transform(0, 1, 1, 0, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(p.color ? this.red : this.fit, -0.5, -0.5, this.fw0, this.fh0);
      ctx.restore();
    }
    const hd = this.handles(), q = hd.q;
    ctx.beginPath(); q.forEach(([X, Y], i) => (i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y))); ctx.closePath();
    ctx.strokeStyle = '#ff8c00'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(...hd.top); ctx.lineTo(...hd.rot); ctx.stroke();
    ctx.beginPath(); ctx.arc(hd.rot[0], hd.rot[1], 6, 0, 2 * Math.PI);
    ctx.fillStyle = '#ff8c00'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = '#ff8c00'; ctx.fillRect(hd.scale[0] - 5, hd.scale[1] - 5, 10, 10);
    ctx.strokeRect(hd.scale[0] - 5, hd.scale[1] - 5, 10, 10);
    const X = v.X(p.ox), Y = v.Y(p.oy);
    for (const [col, w] of [['#fff', 4], ['#f00', 2]]) {
      ctx.beginPath(); ctx.moveTo(X - 8, Y); ctx.lineTo(X + 8, Y); ctx.moveTo(X, Y - 8); ctx.lineTo(X, Y + 8);
      ctx.strokeStyle = col; ctx.lineWidth = w; ctx.stroke();
    }
  }
}

const APPS = { manual: ManualApp, landmarks: LandmarksApp, circle: CircleApp, overlay: OverlayApp };

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  let root = parentElement.querySelector('.wf');
  const fresh = !root || root.dataset.mode !== data.mode;
  if (fresh) {
    if (root) root.remove();
    root = document.createElement('div'); root.className = 'wf'; root.dataset.mode = data.mode;
    parentElement.appendChild(root);
    root.__api = { setStateValue };
    root.__app = new APPS[data.mode](root, root.__api);
  }
  root.__api.setStateValue = setStateValue;
  root.__app.update(data, fresh);
}
"""

_component = None
_MAX_SIDE = 1400            # longest side of the images sent to the canvas


def display_rgb(img):
    """uint8 RGB copy of an image for display (NaN-aware 2-99 % stretch; RGB uint8 kept)."""
    arr = np.squeeze(np.asarray(img))
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] != 3:
        arr = arr[0]                                  # channel-first stack: first channel
    arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    lo, hi = np.percentile(arr[finite], [2, 99]) if finite.any() else (0., 1.)
    out = np.clip((arr - lo) / (hi - lo if hi > lo else 1.) * 255, 0, 255)
    out = np.where(finite, out, 0).astype(np.uint8)
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    return np.ascontiguousarray(out)


def jpeg_url(rgb, max_side=_MAX_SIDE):
    """JPEG data URL of a uint8 RGB image, downscaled so its longest side is at most
    ``max_side`` (the canvas draws it at the full pixel size it is given)."""
    import cv2
    from .common import _to_base64
    h, w = rgb.shape[:2]
    f = max_side / max(h, w)
    if f < 1:
        rgb = cv2.resize(rgb, (int(round(w * f)), int(round(h * f))), interpolation=cv2.INTER_AREA)
    return _to_base64(rgb, fmt='JPEG', quality=90)


@st.cache_data(show_spinner=False, max_entries=32)
def image_url(image):
    """The image as sent to a canvas (cached, so reruns re-send the same URL and the
    browser does not reload it)."""
    return jpeg_url(display_rgb(image))


def available():
    """True when this Streamlit has ``st.components.v2`` (1.51+)."""
    return hasattr(getattr(st, 'components', None), 'v2')


def _get_component():
    global _component
    if _component is None:
        _component = st.components.v2.component('wfield_image_canvas', js=_JS, css=_CSS)
    return _component


def contours_payload(contours, tolerance=0.004):
    """Atlas contours (list of (N, 2) mm arrays) simplified to ``tolerance`` mm and
    packed as base64 int16 micrometres: ``{'contours_b64': str, 'lengths': [N, ...]}``."""
    import cv2
    simplified = [cv2.approxPolyDP(np.asarray(c, np.float32).reshape(-1, 1, 2), tolerance,
                                   False).reshape(-1, 2) for c in contours]
    packed = np.concatenate(simplified).ravel() if simplified else np.zeros(0)
    um = np.clip(np.round(packed * 1000), -32767, 32767).astype('<i2')
    return dict(contours_b64=base64.b64encode(um.tobytes()).decode(),
                lengths=[int(len(s)) for s in simplified])


def manual_canvas(key, image_url, img_w, img_h, contours, params, rev, circle=None):
    """Mount the manual alignment canvas.

    ``params``: dict with rx, ry (bregma px), res (mm/px), rot (deg), scale, ratio,
    mirror. The browser applies them when mounting and whenever ``rev`` changes
    (so Python can push new values); otherwise it keeps its own.

    Returns the parameters the browser last committed (dict), or None.
    """
    data = dict(mode='manual', image=image_url, w=int(img_w), h=int(img_h),
                params={k: (bool(v) if k == 'mirror' else float(v)) for k, v in params.items()},
                rev=int(rev),
                circle=None if circle is None else [float(v) for v in np.ravel(circle)[:3]],
                **contours)
    res = _get_component()(key=key, data=data, default=dict(params=None),
                           on_params_change=lambda: None)
    return res.params if res is not None else None


def landmarks_canvas(key, image_url, img_w, img_h, atlas_url, atlas_w, atlas_h,
                     atlas_ref, atlas_res, contours, pairs, rev):
    """Mount the landmark canvas (widefield and atlas side by side).

    ``pairs``: list of [image x, image y, atlas x mm, atlas y mm] (None/NaN =
    missing). ``atlas_ref``: (col, row) of bregma in the atlas image;
    ``atlas_res``: mm per atlas pixel. Returns the committed pairs or None.
    """
    def clean(v):
        return float(v) if v is not None and np.isfinite(v) else None
    data = dict(mode='landmarks', image=image_url, w=int(img_w), h=int(img_h),
                atlas_image=atlas_url, aw=int(atlas_w), ah=int(atlas_h),
                atlas_ref=[float(atlas_ref[0]), float(atlas_ref[1])], atlas_res=float(atlas_res),
                pairs=[[clean(v) for v in r] for r in pairs], rev=int(rev), **contours)
    res = _get_component()(key=key, data=data, default=dict(pairs=None),
                           on_pairs_change=lambda: None)
    return res.pairs if res is not None else None


def circle_canvas(key, image_url, img_w, img_h, points, rev, window_mm):
    """Mount the window-edge tool: click points, the circle fit follows.

    ``points``: [[x, y], ...] in image px, applied when mounting and whenever
    ``rev`` changes. ``window_mm``: window diameter, for the resolution shown.
    Returns the points the browser last committed, or None.
    """
    data = dict(mode='circle', image=image_url, w=int(img_w), h=int(img_h),
                points=[[float(x), float(y)] for x, y in points], rev=int(rev),
                window_mm=float(window_mm))
    res = _get_component()(key=key, data=data, default=dict(points=None),
                           on_points_change=lambda: None)
    return res.points if res is not None else None


def overlay_canvas(key, ref_url, ref_w, ref_h, fit_url, fit_w, fit_h, params, rev):
    """Mount the 2P-on-reference tool.

    ``fit_w``, ``fit_h``: size of the 2P image as stored (before any transpose).
    ``params``: ox, oy (2P centre in reference px), rot (deg), scale, ratio,
    transpose, alpha and color (display only), as in ``build_alignment_transform``;
    applied when mounting and whenever ``rev`` changes.
    Returns the parameters the browser last committed, or None.
    """
    data = dict(mode='overlay', image=ref_url, w=int(ref_w), h=int(ref_h),
                fit_image=fit_url, fw=int(fit_w), fh=int(fit_h),
                params={k: (bool(v) if k in ('transpose', 'color') else float(v))
                        for k, v in params.items()},
                rev=int(rev))
    res = _get_component()(key=key, data=data, default=dict(params=None),
                           on_params_change=lambda: None)
    return res.params if res is not None else None

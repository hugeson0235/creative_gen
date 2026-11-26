/** Coordinate math is independent of the DOM and uses CSS pixels. */
export function fitViewport(vw, vh, iw, ih, padding = 32) {
  if (![vw, vh, iw, ih].every(n => Number.isFinite(n) && n > 0)) return { scale: 1, x: 0, y: 0 };
  const scale = Math.max(0.001, Math.min(Math.max(1, vw - padding * 2) / iw, Math.max(1, vh - padding * 2) / ih));
  return { scale, x: (vw - iw * scale) / 2, y: (vh - ih * scale) / 2 };
}
export const imageToScreen = (point, view) => ({ x: point.x * view.scale + view.x, y: point.y * view.scale + view.y });
export const screenToImage = (point, view) => ({ x: (point.x - view.x) / view.scale, y: (point.y - view.y) / view.scale });
export function zoomViewport(view, factor, cursor, min = 0.01, max = 8) {
  const anchor = screenToImage(cursor, view), scale = Math.max(min, Math.min(max, view.scale * factor));
  return { scale, x: cursor.x - anchor.x * scale, y: cursor.y - anchor.y * scale };
}
export function constrainViewport(view, vw, vh, iw, ih) {
  const axis = (offset, viewport, image) => image <= viewport ? (viewport - image) / 2 : Math.max(96 - image, Math.min(viewport - 96, offset));
  return { scale: view.scale, x: axis(view.x, vw, iw * view.scale), y: axis(view.y, vh, ih * view.scale) };
}
export function hitTile(node, point) {
  if (!node || point.x < 0 || point.y < 0 || point.x >= node.width || point.y >= node.height || !(node.grid > 0)) return null;
  const col = Math.floor(point.x / node.width * node.grid), row = Math.floor(point.y / node.height * node.grid);
  return node.tiles?.find(tile => tile.row === row && tile.col === col) ?? null;
}
export function ancestry(nodes, id) {
  const result = [], seen = new Set();
  while (id != null && nodes[id]) {
    if (seen.has(id)) throw new Error('Navigation cycle in mosaic manifest');
    seen.add(id); result.unshift(nodes[id]); id = nodes[id].parent_id;
  }
  return result;
}
export function childNode(nodes, parent, tile) {
  const child = tile?.child_id ? nodes[tile.child_id] : null;
  return child && child.parent_id === parent.id ? child : null;
}
export function validateManifest(data, species, method) {
  if (data?.schema_version !== 1 || !data.nodes?.[data.root_id] || data.species !== species || data.method !== method) throw new Error('The artifact manifest does not match this species and method.');
  if (data.nodes[data.root_id].parent_id != null) throw new Error('The root has an invalid parent link.');
  for (const [id, node] of Object.entries(data.nodes)) {
    if (node.id !== id || ![node.width, node.height, node.grid].every(n => Number.isInteger(n) && n > 0) || typeof node.preview !== 'string') throw new Error('A mosaic node has invalid dimensions or preview metadata.');
    if (!Array.isArray(node.tiles)) throw new Error('A mosaic node has no tile metadata.');
    const cells = new Set();
    for (const tile of node.tiles) {
      const key = `${tile.row}:${tile.col}`;
      if (![tile.row, tile.col].every(n => Number.isInteger(n) && n >= 0 && n < node.grid) || cells.has(key)) throw new Error('A mosaic tile is outside its grid or duplicated.');
      cells.add(key);
      if (tile.child_id) {
        const child = childNode(data.nodes, node, tile);
        if (!child || child.parent_tile?.[0] !== tile.row || child.parent_tile?.[1] !== tile.col) throw new Error('A mosaic tile has a broken child link.');
      }
    }
    const trail = ancestry(data.nodes, id);
    if (trail[0]?.id !== data.root_id) throw new Error('A mosaic node has an invalid ancestor link.');
  }
  return data;
}
export class LatestRequest {
  constructor() { this.value = 0; }
  begin() { return ++this.value; }
  invalidate() { ++this.value; }
  isCurrent(token) { return token === this.value; }
}

const DETAIL_IMAGE_LIMIT = 64;
const DETAIL_REQUEST_LIMIT = 8;

/** Canvas renderer: previews establish the scene; native tile images supply zoom detail. */
export class MosaicViewer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas; this.context = canvas.getContext('2d'); this.callbacks = callbacks;
    this.requests = new LatestRequest(); this.pointers = new Map(); this.tileImages = new Map(); this.selected = null;
    this.detailRequests = new Map(); this.detailFailures = new Set(); this.detailQueue = []; this.detailKeys = new Set();
    this.view = { scale: 1, x: 0, y: 0 }; this.overlay = true; this.ready = false;
    this.doubleClickBlocked = false;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement);
    canvas.addEventListener('wheel', event => {
      if (!this.ready) return;
      event.preventDefault(); this.zoom(Math.exp(-event.deltaY * 0.002), this.point(event));
    }, { passive: false });
    canvas.addEventListener('pointerdown', event => {
      if (!this.ready || event.button > 0) return;
      canvas.focus({ preventScroll: true }); canvas.setPointerCapture(event.pointerId);
      this.pointers.set(event.pointerId, this.point(event));
      this.startPoint = this.point(event); this.dragged = this.gesture = this.pointers.size > 1;
      canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointermove', event => this.pointerMove(event));
    canvas.addEventListener('pointerup', event => {
      if (!this.pointers.has(event.pointerId)) return;
      if (this.dragged || this.gesture) this.doubleClickBlocked = true;
      this.pointers.delete(event.pointerId);
      if (!this.pointers.size) { canvas.classList.remove('dragging'); this.gesture = false; }
    });
    canvas.addEventListener('pointercancel', event => { this.pointers.delete(event.pointerId); if (!this.pointers.size) canvas.classList.remove('dragging'); });
    canvas.addEventListener('click', event => {
      if (!this.ready || event.button > 0 || this.pointers.size) return;
      const invalid = this.dragged || this.gesture;
      // Native click counts delimit a double-click sequence across both presses.
      if (event.detail < 2) this.doubleClickBlocked = invalid;
      else if (invalid) this.doubleClickBlocked = true;
      if (!this.doubleClickBlocked) this.selectAt(this.point(event));
    });
    canvas.addEventListener('dblclick', event => {
      if (!this.ready || event.button > 0 || this.pointers.size || this.dragged || this.gesture || this.doubleClickBlocked) return;
      event.preventDefault(); this.selectAt(this.point(event));
      if (this.selected?.child_id) this.enter();
      else if (this.selected) this.fitTile(this.selected);
      else this.fit();
    });
    canvas.addEventListener('keydown', event => {
      if (!this.ready) return;
      const pans = { ArrowLeft: [64, 0], ArrowRight: [-64, 0], ArrowUp: [0, 64], ArrowDown: [0, -64] };
      if (pans[event.key]) { event.preventDefault(); const [x, y] = pans[event.key]; this.view.x += x; this.view.y += y; this.bound(); this.draw(); }
      else if (event.key === '+' || event.key === '=') { event.preventDefault(); this.zoom(1.3); }
      else if (event.key === '-') { event.preventDefault(); this.zoom(1 / 1.3); }
      else if (event.key === 'Home' || event.key === '0') { event.preventDefault(); this.fit(); }
      else if (event.key === 'Enter') { event.preventDefault(); this.enter(); }
      else if (event.key === 'Backspace') { event.preventDefault(); this.callbacks.onBack?.(); }
      else if (event.key === 'Escape') { this.select(null); }
    });
    this.resize();
  }
  point(event) { const box = this.canvas.getBoundingClientRect(); return { x: event.clientX - box.left, y: event.clientY - box.top }; }
  measureCanvas() {
    const box = this.canvas.parentElement.getBoundingClientRect(); this.width = box.width; this.height = box.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(this.width * dpr), height = Math.round(this.height * dpr);
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    this.dpr = dpr;
  }
  resize() {
    this.measureCanvas();
    if (this.ready && this.fitted) this.fit(); else { if (this.ready) this.bound(); this.draw(); }
  }
  clear() {
    this.requests.invalidate(); this.ready = false; this.node = null; this.image = null; this.selected = null;
    for (const request of this.detailRequests.values()) request.controller.abort();
    this.detailRequests.clear(); this.detailFailures.clear(); this.detailQueue = []; this.detailKeys.clear();
    this.tileImages.clear(); this.pointers.clear(); this.draw();
  }
  async open(node, manifestURL) {
    this.clear(); const token = this.requests.begin(); this.node = node; this.manifestURL = manifestURL;
    this.callbacks.onState?.('loading');
    try {
      if (!(node.width > 0 && node.height > 0 && node.grid > 0) || !node.preview) throw new Error('This node has no valid image preview.');
      const image = await this.loadImage(new URL(node.preview, manifestURL).href);
      if (!this.requests.isCurrent(token)) return;
      this.image = image; this.ready = true; this.fit(); this.callbacks.onState?.('ready');
    } catch (error) { if (this.requests.isCurrent(token)) this.callbacks.onState?.('error', error); }
  }
  loadImage(url, { signal } = {}) {
    return new Promise((resolve, reject) => {
      const image = new Image(); image.decoding = 'async';
      const cleanup = () => { image.onload = null; image.onerror = null; signal?.removeEventListener('abort', abort); };
      const abort = () => { cleanup(); image.src = ''; reject(new Error('Image request cancelled.')); };
      image.onload = () => { cleanup(); resolve(image); };
      image.onerror = () => { cleanup(); reject(new Error('The generated image could not be loaded.')); };
      if (signal?.aborted) { abort(); return; }
      signal?.addEventListener('abort', abort, { once: true }); image.src = url;
    });
  }
  loadDetails() {
    for (const { key, tile } of this.detailQueue) {
      if (this.detailRequests.size >= DETAIL_REQUEST_LIMIT) break;
      if (this.tileImages.has(key) || this.detailFailures.has(key) || this.detailRequests.has(key)) continue;
      const request = { token: this.requests.value, controller: new AbortController() };
      this.detailRequests.set(key, request);
      const complete = image => {
        // An aborted old node must not delete a new node's request for the same cell.
        if (!this.requests.isCurrent(request.token) || this.detailRequests.get(key) !== request) return;
        this.detailRequests.delete(key);
        if (image) {
          this.tileImages.delete(key); this.tileImages.set(key, { image });
          while (this.tileImages.size > DETAIL_IMAGE_LIMIT) {
            const evicted = [...this.tileImages.keys()].find(candidate => !this.detailKeys.has(candidate)) ?? this.tileImages.keys().next().value;
            this.tileImages.delete(evicted);
          }
        } else { this.detailFailures.add(key); this.callbacks.onDetailError?.(); }
        this.draw();
      };
      this.loadImage(new URL(tile.image, this.manifestURL).href, { signal: request.controller.signal })
        .then(complete, () => complete(null));
    }
  }
  fit() { if (!this.ready) return; this.measureCanvas(); this.view = fitViewport(this.width, this.height, this.node.width, this.node.height, this.width < 600 ? 16 : 40); this.fitted = true; this.draw(); }
  fitTile(tile) {
    if (!this.ready || !this.node.tiles?.includes(tile)) return;
    // Selection copy can resize the canvas before ResizeObserver delivers it.
    this.measureCanvas();
    const tw = this.node.width / this.node.grid, th = this.node.height / this.node.grid;
    const whole = fitViewport(this.width, this.height, this.node.width, this.node.height);
    const fitted = fitViewport(this.width, this.height, tw, th, this.width < 600 ? 16 : 40);
    const scale = Math.min(fitted.scale, Math.max(8, whole.scale * 16));
    this.view = { scale, x: this.width / 2 - (tile.col + 0.5) * tw * scale, y: this.height / 2 - (tile.row + 0.5) * th * scale };
    this.fitted = false; this.bound(); this.draw();
  }
  bound() { this.view = constrainViewport(this.view, this.width, this.height, this.node.width, this.node.height); }
  zoom(factor, point = { x: this.width / 2, y: this.height / 2 }) {
    if (!this.ready) return;
    const fitted = fitViewport(this.width, this.height, this.node.width, this.node.height);
    this.view = zoomViewport(this.view, factor, point, fitted.scale * 0.5, Math.max(8, fitted.scale * 16));
    this.fitted = false; this.bound(); this.draw();
  }
  pointerMove(event) {
    if (!this.pointers.has(event.pointerId)) return;
    const previous = [...this.pointers.values()], prior = this.pointers.get(event.pointerId), current = this.point(event);
    this.pointers.set(event.pointerId, current);
    if (Math.hypot(current.x - this.startPoint.x, current.y - this.startPoint.y) > 5) this.dragged = true;
    this.fitted = false;
    if (this.pointers.size === 2) {
      this.gesture = true;
      const next = [...this.pointers.values()], center = values => ({ x: (values[0].x + values[1].x) / 2, y: (values[0].y + values[1].y) / 2 });
      const oldCenter = center(previous), newCenter = center(next);
      const distance = values => Math.hypot(values[0].x - values[1].x, values[0].y - values[1].y);
      this.zoom(distance(next) / Math.max(1, distance(previous)), oldCenter);
      this.view.x += newCenter.x - oldCenter.x; this.view.y += newCenter.y - oldCenter.y;
    } else { this.view.x += current.x - prior.x; this.view.y += current.y - prior.y; }
    this.bound(); this.draw();
  }
  selectAt(point) { this.select(hitTile(this.node, screenToImage(point, this.view))); }
  select(tile) { this.selected = tile; this.callbacks.onSelect?.(tile); this.draw(); }
  enter() { if (this.selected?.child_id) this.callbacks.onEnter?.(this.selected); }
  setOverlay(value) { this.overlay = value; this.draw(); }
  draw() {
    const ctx = this.context; if (!ctx) return;
    ctx.setTransform(this.dpr || 1, 0, 0, this.dpr || 1, 0, 0); ctx.clearRect(0, 0, this.width, this.height);
    if (!this.ready || !this.image) return;
    const { x, y, scale } = this.view, node = this.node;
    ctx.save(); ctx.translate(x, y); ctx.scale(scale, scale);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(this.image, 0, 0, node.width, node.height);
    const tw = node.width / node.grid, th = node.height / node.grid;
    const details = [];
    for (const tile of node.tiles || []) {
      const tx = tile.col * tw, ty = tile.row * th;
      const visible = x + (tx + tw) * scale >= 0 && y + (ty + th) * scale >= 0 && x + tx * scale <= this.width && y + ty * scale <= this.height;
      if (!visible) continue;
      // Native tiles are fetched only when they can add detail beyond the preview.
      if (tile.image && scale * node.width * (this.dpr || 1) > this.image.naturalWidth * 1.15) {
        const key = `${tile.row}:${tile.col}`, cached = this.tileImages.get(key);
        details.push({ key, tile, distance: (x + (tx + tw / 2) * scale - this.width / 2) ** 2 + (y + (ty + th / 2) * scale - this.height / 2) ** 2 });
        if (cached?.image) {
          ctx.drawImage(cached.image, tx, ty, tw, th);
          this.tileImages.delete(key); this.tileImages.set(key, cached);
        }
      }
      if (this.overlay && tile.child_id) {
        ctx.fillStyle = 'rgba(236, 64, 76, .055)'; ctx.fillRect(tx, ty, tw, th);
        ctx.strokeStyle = '#ff6872'; ctx.lineWidth = 1.5 / scale; ctx.setLineDash([6 / scale, 5 / scale]); ctx.strokeRect(tx + 2 / scale, ty + 2 / scale, tw - 4 / scale, th - 4 / scale); ctx.setLineDash([]);
        const size = Math.min(24 / scale, tw / 4); ctx.fillStyle = '#e53e4d'; ctx.fillRect(tx + 6 / scale, ty + 6 / scale, size, size);
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 / scale; ctx.beginPath(); ctx.moveTo(tx + 6 / scale + size * .25, ty + 6 / scale + size / 2); ctx.lineTo(tx + 6 / scale + size * .75, ty + 6 / scale + size / 2); ctx.moveTo(tx + 6 / scale + size / 2, ty + 6 / scale + size * .25); ctx.lineTo(tx + 6 / scale + size / 2, ty + 6 / scale + size * .75); ctx.stroke();
      }
      if (tile === this.selected) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 3 / scale; ctx.strokeRect(tx + 1.5 / scale, ty + 1.5 / scale, tw - 3 / scale, th - 3 / scale); }
    }
    // Rebuild the queue on each pan. A viewport larger than the cache uses its
    // nearest cells, retaining the preview outside that budget without churn.
    this.detailQueue = details.sort((a, b) => a.distance - b.distance).slice(0, DETAIL_IMAGE_LIMIT);
    this.detailKeys = new Set(this.detailQueue.map(detail => detail.key));
    ctx.restore(); this.loadDetails(); this.callbacks.onZoom?.(scale);
  }
}

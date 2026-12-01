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
export function constrainViewport(view, vw, vh, iw, ih, centerSmallImage = true) {
  const axis = (offset, viewport, image) => {
    if (centerSmallImage && image <= viewport) return (viewport - image) / 2;
    const margin = Math.min(96, viewport / 2, image);
    return Math.max(margin - image, Math.min(viewport - margin, offset));
  };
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
  if (data?.schema_version !== 1 || !data.nodes?.[data.root_id] || data.species !== species || data.method !== method) throw new Error('The mosaic manifest does not match this species.');
  if (data.nodes[data.root_id].parent_id != null) throw new Error('The root has an invalid parent link.');
  for (const [id, node] of Object.entries(data.nodes)) {
    if (node.id !== id || ![node.width, node.height, node.grid].every(n => Number.isInteger(n) && n > 0) || typeof node.preview !== 'string') throw new Error('A mosaic node has invalid dimensions or preview metadata.');
    if (node.preview_levels != null && (!Array.isArray(node.preview_levels) || node.preview_levels.some((level, index, levels) =>
      !level || !Number.isInteger(level.width) || level.width <= (levels[index - 1]?.width ?? 0)
      || typeof level.image !== 'string' || !level.image))) throw new Error('A mosaic node has invalid preview levels.');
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
const TILE_PACK_CACHE_LIMIT = 16;
// Leave a gap around fit size so a small reversal cannot bounce across levels.
const ZOOM_ENTER_FIT_RATIO = 1.04;
const ZOOM_EXIT_FIT_RATIO = 0.86;
const ZOOM_TRANSITION_MS = 180;
const AUTO_PLAY_LEVEL_MS = 4000;
const AUTO_PLAY_MAX_FRAME_MS = 100;
const AUTO_PLAY_REVEAL_MAX_FRAME_MS = 64;
// Bound recursion even if a one-cell grid links to a mosaic of the same size.
const MAX_LINKED_TILE_DEPTH = 8;

function tileCenter(node, tile) {
  return { x: (tile.col + 0.5) * node.width / node.grid, y: (tile.row + 0.5) * node.height / node.grid };
}

export function linkedZoomTile(node, selected) {
  if (selected?.child_id && node?.tiles?.includes(selected)) return selected;
  return node?.tiles?.find(tile => tile.child_id) ?? null;
}

function enterScale(node, fitScale) {
  return fitScale * (ZOOM_ENTER_FIT_RATIO * node.grid);
}

function tileToChildRatio(parent, child) {
  return Math.min(parent.width / child.width, parent.height / child.height) / parent.grid;
}

function mapTileViewport(view, parent, child, tile, entering) {
  const parentCenter = tileCenter(parent, tile);
  const childCenter = { x: child.width / 2, y: child.height / 2 };
  const ratio = tileToChildRatio(parent, child);
  const scale = view.scale * (entering ? ratio : 1 / ratio);
  const screenCenter = imageToScreen(entering ? parentCenter : childCenter, view);
  const targetCenter = entering ? childCenter : parentCenter;
  return { scale, x: screenCenter.x - targetCenter.x * scale, y: screenCenter.y - targetCenter.y * scale };
}

export function inflateResponse(response) {
  return new Response(response.body.pipeThrough(new DecompressionStream('gzip')));
}

export function tilePackImages(buffer, count) {
  const headerSize = count * 4;
  if (buffer.byteLength < headerSize) throw new Error('Incomplete tile pack header.');
  const header = new DataView(buffer, 0, headerSize);
  let offset = headerSize;
  const images = [];
  for (let index = 0; index < count; index++) {
    const size = header.getUint32(index * 4, true);
    if (offset + size > buffer.byteLength) throw new Error('Incomplete tile pack image.');
    images.push(new Uint8Array(buffer, offset, size));
    offset += size;
  }
  if (offset !== buffer.byteLength) throw new Error('Unexpected extra bytes in tile pack.');
  return images;
}

function galleryPreviews(nodes, manifestURL) {
  const linkedTiles = new Map();
  for (const node of Object.values(nodes)) {
    linkedTiles.set(node, (node.tiles ?? []).filter(tile => tile.child_id && nodes[tile.child_id]));
  }
  return { nodes, manifestURL, linkedTiles, images: new Map(), levels: new Map() };
}

/** Canvas renderer: previews establish the scene; native tile images supply zoom detail. */
export class MosaicViewer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas; this.context = canvas.getContext('2d'); this.callbacks = callbacks;
    this.requests = new LatestRequest(); this.pointers = new Map(); this.tileImages = new Map(); this.selected = null;
    this.detailRequests = new Map(); this.detailFailures = new Set(); this.detailQueue = []; this.detailKeys = new Set();
    this.tilePacks = new Map();
    this.view = { scale: 1, x: 0, y: 0 }; this.ready = false;
    this.autoPlay = false; this.autoPlaySpeed = 1;
    this.doubleClickBlocked = false;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement);
    canvas.addEventListener('wheel', event => {
      if (!this.ready) return;
      this.setAutoPlay(false);
      // Wheel events may report pixels, lines, or pages.
      const mode = event.deltaMode;
      const distance = event.deltaY * (mode === 1 ? 16 : mode === 2 ? this.height : 1);
      event.preventDefault(); this.zoom(Math.exp(-distance * 0.002), this.point(event));
    }, { passive: false });
    canvas.addEventListener('pointerdown', event => {
      if (!this.ready || event.button > 0) return;
      this.setAutoPlay(false);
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
      this.setAutoPlay(false);
      const invalid = this.dragged || this.gesture;
      // Native click counts delimit a double-click sequence across both presses.
      if (event.detail < 2) this.doubleClickBlocked = invalid;
      else if (invalid) this.doubleClickBlocked = true;
      if (!this.doubleClickBlocked) this.selectAt(this.point(event));
    });
    canvas.addEventListener('dblclick', event => {
      if (!this.ready || event.button > 0 || this.pointers.size || this.dragged || this.gesture || this.doubleClickBlocked) return;
      this.setAutoPlay(false);
      event.preventDefault(); this.selectAt(this.point(event));
      if (this.selected?.child_id) this.enter();
      else if (this.selected) this.fitTile(this.selected);
      else this.fit();
    });
    canvas.addEventListener('keydown', event => {
      if (!this.ready) return;
      this.setAutoPlay(false);
      const pans = { ArrowLeft: [64, 0], ArrowRight: [-64, 0], ArrowUp: [0, 64], ArrowDown: [0, -64] };
      if (pans[event.key]) { event.preventDefault(); this.pan(...pans[event.key]); }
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
    const box = this.canvas.getBoundingClientRect(); this.width = box.width; this.height = box.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(this.width * dpr), height = Math.round(this.height * dpr);
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    this.dpr = dpr;
  }
  resize() {
    const { width, height } = this;
    this.measureCanvas();
    if (this.ready && this.fitted) {
      this.fit();
      return;
    }
    if (this.ready) {
      this.view.x += (this.width - width) / 2;
      this.view.y += (this.height - height) / 2;
      this.bound();
    }
    this.draw();
  }
  clear() {
    this.setAutoPlay(false, { transient: true });
    this.cancelZoomNavigation(); this.finishZoomTransition(); this.resetDetails();
    if (this.gallery?.pendingLevel) {
      this.gallery.pendingLevel.abort();
      this.gallery.pendingLevel = null;
    }
    window.cancelAnimationFrame(this.imageDrawFrame);
    this.imageDrawFrame = null;
    this.ready = false; this.node = null; this.image = null; this.gallery = null; this.selected = null;
    this.pointers.clear(); this.canvas.classList.remove('dragging'); this.draw();
  }
  resetDetails() {
    this.requests.invalidate();
    for (const request of this.detailRequests.values()) request.controller.abort();
    this.packController?.abort(); this.tilePacks.clear();
    this.detailRequests.clear(); this.detailFailures.clear(); this.detailQueue = []; this.detailKeys.clear();
    this.tileImages.clear();
  }
  async open(node, manifestURL, packSize = 0, nodes = null) {
    const previous = this.gallery;
    this.clear(); const token = this.requests.begin(); this.node = node; this.manifestURL = manifestURL;
    if (nodes) {
      this.gallery = previous?.nodes === nodes && previous.manifestURL === manifestURL
        ? previous : galleryPreviews(nodes, manifestURL);
    }
    this.packSize = packSize;
    this.packController = packSize ? new AbortController() : null;
    this.callbacks.onState?.('loading');
    try {
      if (!(node.width > 0 && node.height > 0 && node.grid > 0) || !node.preview) throw new Error('This node has no valid image preview.');
      const scene = await this.loadSceneImages(node, manifestURL);
      if (!this.requests.isCurrent(token)) return;
      this.useSceneImages(scene);
      this.ready = true; this.fit(); this.callbacks.onState?.('ready');
      if (scene.missingLinkedImage) this.callbacks.onDetailError?.();
    } catch (error) {
      if (this.requests.isCurrent(token)) { this.setAutoPlay(false); this.callbacks.onState?.('error', error); }
    }
  }
  async loadSceneImages(node, manifestURL, signal) {
    const gallery = this.gallery;
    const images = new Map(gallery?.images);
    const load = async mosaic => {
      const cached = images.get(mosaic);
      if (cached) return cached;
      const image = await this.loadImage(new URL(mosaic.preview, manifestURL).href, {
        signal, decode: Boolean(mosaic.preview_levels?.length)
      });
      images.set(mosaic, image);
      return image;
    };
    const reachable = new Set([node]);
    if (gallery) {
      for (const mosaic of reachable) {
        for (const tile of gallery.linkedTiles.get(mosaic) ?? []) reachable.add(gallery.nodes[tile.child_id]);
      }
    }
    const preview = load(node);
    reachable.delete(node);
    const linkedPreviews = Array.from(reachable, mosaic => load(mosaic).catch(() => null));
    const [image, ...linked] = await Promise.all([preview, ...linkedPreviews]);
    return { image, images, missingLinkedImage: linked.includes(null) };
  }
  useSceneImages(scene) {
    this.image = scene.image;
    if (this.gallery) this.gallery.images = scene.images;
  }
  loadImage(url, { signal, decode = false, priority } = {}) {
    return new Promise((resolve, reject) => {
      const image = new Image(); image.decoding = 'async';
      if (priority) image.fetchPriority = priority;
      const cleanup = () => { image.onload = null; image.onerror = null; signal?.removeEventListener('abort', abort); };
      const abort = () => { cleanup(); image.src = ''; reject(new Error('Image request cancelled.')); };
      const loaded = () => { cleanup(); resolve(image); };
      const failed = () => { cleanup(); reject(new Error('The generated image could not be loaded.')); };
      image.onload = () => {
        if (decode && image.decode) image.decode().then(loaded, failed);
        else loaded();
      };
      image.onerror = failed;
      if (signal?.aborted) { abort(); return; }
      signal?.addEventListener('abort', abort, { once: true }); image.src = url;
    });
  }
  previewFor(node, width, fallback) {
    const cached = this.zoomTransition?.previewLevels ?? this.gallery?.levels;
    if (!cached) return fallback;
    let image = fallback, previousWidth = fallback.naturalWidth;
    for (const level of node.preview_levels ?? []) {
      if (width <= previousWidth) break;
      image = cached.get(level) || image;
      previousWidth = level.width;
    }
    return image;
  }
  loadPreviewLevel(width, detailEdge) {
    const { gallery, node } = this;
    const levels = node.preview_levels;
    if (!levels?.length || !gallery || gallery.pendingLevel || this.zoomTransition) return;
    if (!gallery.overviewPainted) {
      gallery.overviewPainted = true;
      // Let the ready callback restore the playback preference before selecting a larger preview.
      queueMicrotask(() => {
        if (this.gallery === gallery && this.node === node) this.loadPreviewLevel(width, detailEdge);
      });
      return;
    }
    // Keep playback requests at the resolution each centered scene will use.
    if (this.autoPlay) width = Math.min(width, node.width * this.wholeImageFit().scale * this.dpr, levels[0].width);
    if (width > detailEdge) return; // Native tiles cover the visible region at this zoom.
    const level = levels.findLast((level, index) => gallery.levels.get(level) !== null
      && width > (levels[index - 1]?.width ?? this.image.naturalWidth));
    if (!level || gallery.levels.has(level)) return;
    const controller = new AbortController();
    gallery.pendingLevel = controller;
    this.loadImage(new URL(level.image, this.manifestURL).href, { signal: controller.signal, decode: true, priority: 'low' })
      .then(image => {
        if (controller.signal.aborted || this.gallery !== gallery) return;
        // Only the current large preview is retained. Smaller overviews are reusable throughout the loop.
        if (levels.length > 1 && level === levels.at(-1)) {
          gallery.levels.delete(gallery.largeLevel);
          gallery.largeLevel = level;
        }
        gallery.levels.set(level, image);
      }, () => {
        if (!controller.signal.aborted) gallery.levels.set(level, null);
      }).finally(() => {
        if (gallery.pendingLevel === controller) gallery.pendingLevel = null;
        if (!controller.signal.aborted && this.gallery === gallery && this.ready) this.requestImageDraw();
      });
  }
  requestImageDraw() {
    if (!this.node?.preview_levels?.length) { this.draw(); return; }
    if (this.autoPlay || this.zoomTransition || this.imageDrawFrame != null) return;
    this.imageDrawFrame = window.requestAnimationFrame(() => {
      this.imageDrawFrame = null;
      this.draw();
    });
  }
  detailEdge(node, image) {
    return (node.preview_levels?.at(-1)?.width ?? image.naturalWidth) * 1.15;
  }
  async loadTile(tile, signal) {
    const url = new URL(tile.image, this.manifestURL);
    const size = this.packSize;
    if (!size) return this.loadImage(url.href, { signal });
    const blockRow = Math.floor(tile.row / size), blockCol = Math.floor(tile.col / size);
    const packURL = new URL(`../packs/${blockRow}_${blockCol}.bin`, url).href;
    let pending = this.tilePacks.get(packURL);
    if (!pending) {
      pending = fetch(packURL, { signal: this.packController.signal }).then(async response => {
        if (!response.ok) throw new Error(`Tile pack unavailable (HTTP ${response.status}).`);
        return tilePackImages(await inflateResponse(response).arrayBuffer(), size * size);
      });
    }
    this.tilePacks.delete(packURL); this.tilePacks.set(packURL, pending);
    if (this.tilePacks.size > TILE_PACK_CACHE_LIMIT) this.tilePacks.delete(this.tilePacks.keys().next().value);
    const images = await pending;
    const bytes = images[(tile.row % size) * size + tile.col % size];
    if (!bytes.length || signal.aborted) throw new Error('The requested tile is unavailable.');
    const objectURL = URL.createObjectURL(new Blob([bytes], { type: 'image/avif' }));
    try {
      const image = await this.loadImage(objectURL, { signal, decode: Boolean(this.node.preview_levels?.length) });
      image.dataset.mosaicSource = url.href;
      return image;
    } finally { URL.revokeObjectURL(objectURL); }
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
        this.requestImageDraw();
      };
      this.loadTile(tile, request.controller.signal)
        .then(complete, () => complete(null));
    }
  }
  wholeImageFit() { return fitViewport(this.width, this.height, this.node.width, this.node.height, this.width < 600 ? 16 : 40); }
  fit() {
    if (!this.ready) return;
    this.cancelZoomNavigation(); this.finishZoomTransition(); this.measureCanvas();
    this.view = this.wholeImageFit(); this.fitted = true; this.anchored = false; this.draw();
  }
  fitTile(tile) {
    if (!this.ready || !this.node.tiles?.includes(tile)) return;
    this.cancelZoomNavigation(); this.finishZoomTransition();
    // Selection copy can resize the canvas before ResizeObserver delivers it.
    this.measureCanvas();
    const tw = this.node.width / this.node.grid, th = this.node.height / this.node.grid;
    const whole = fitViewport(this.width, this.height, this.node.width, this.node.height);
    const fitted = fitViewport(this.width, this.height, tw, th, this.width < 600 ? 16 : 40);
    const scale = Math.min(fitted.scale, Math.max(8, whole.scale * 16));
    this.view = { scale, x: this.width / 2 - (tile.col + 0.5) * tw * scale, y: this.height / 2 - (tile.row + 0.5) * th * scale };
    this.fitted = false; this.anchored = false; this.bound(); this.draw();
  }
  bound() { this.view = constrainViewport(this.view, this.width, this.height, this.node.width, this.node.height, !this.anchored); }
  pan(dx, dy) {
    if (dx === 0 && dy === 0) return;
    this.cancelZoomNavigation();
    this.view.x += dx; this.view.y += dy;
    this.bound(); this.draw();
  }
  zoomAnchor(factor) {
    const tile = this.selected;
    if (this.callbacks.onZoomNavigate && factor > 1 && tile?.child_id) {
      const point = imageToScreen(tileCenter(this.node, tile), this.view);
      if (point.x >= 0 && point.y >= 0 && point.x < this.width && point.y < this.height) return point;
    }
    return { x: this.width / 2, y: this.height / 2 };
  }
  centeredView(scale) {
    return { scale, x: (this.width - this.node.width * scale) / 2, y: (this.height - this.node.height * scale) / 2 };
  }
  zoomTowardFit(factor, fit, minimum) {
    // Give each whole mosaic a centered frame before another outward handoff.
    const limit = this.view.scale > fit.scale ? fit.scale : minimum;
    const scale = Math.max(limit, this.view.scale * factor);
    if (scale <= fit.scale) return this.centeredView(scale);
    const progress = (this.view.scale - scale) / (this.view.scale - fit.scale);
    return {
      scale,
      x: this.view.x + (fit.x - this.view.x) * progress,
      y: this.view.y + (fit.y - this.view.y) * progress
    };
  }
  zoom(factor, point, destination) {
    if (!this.ready || !Number.isFinite(factor) || factor <= 0) return;
    const entering = factor > 1;
    const fitted = fitViewport(this.width, this.height, this.node.width, this.node.height);
    if (this.autoPlay && factor < 1) {
      this.view = this.zoomTowardFit(factor, this.wholeImageFit(), fitted.scale * 0.5);
    } else {
      point ??= this.zoomAnchor(factor);
      destination ??= point;
      const maximum = Math.max(8, fitted.scale * 16, enterScale(this.node, this.wholeImageFit().scale));
      this.view = zoomViewport(this.view, factor, point, fitted.scale * 0.5, maximum);
      this.view.x += destination.x - point.x; this.view.y += destination.y - point.y;
    }
    this.fitted = false; this.anchored = true; this.bound();
    // The reveal RAF paints this camera too; avoid composing the same scene twice.
    if (!this.autoPlay || !this.zoomTransition) this.draw();
    if (this.callbacks.onZoomNavigate && factor !== 1) this.checkZoomNavigation(entering, destination);
  }
  checkZoomNavigation(entering, point) {
    const tile = entering ? hitTile(this.node, screenToImage(point, this.view)) : null;
    const pending = this.zoomNavigation;
    if (pending) {
      if (pending.entering !== entering || (entering && pending.target.tile !== tile)) this.cancelZoomNavigation();
      else return;
    }
    const fitScale = this.wholeImageFit().scale;
    const crossed = entering
      ? tile?.child_id && this.view.scale >= enterScale(this.node, fitScale)
      : this.view.scale <= ZOOM_EXIT_FIT_RATIO * fitScale;
    if (!crossed) return;
    const target = this.callbacks.onZoomNavigate(entering ? 'in' : 'out', tile);
    if (target?.node?.preview && target.tile) this.navigateZoom(entering, target);
    else if (this.autoPlay && !entering) this.setAutoPlay(false);
  }
  cancelZoomNavigation() {
    const pending = this.zoomNavigation;
    this.zoomNavigation = null;
    pending?.controller.abort();
  }
  async navigateZoom(entering, target) {
    const controller = new AbortController();
    const pending = { entering, target, controller };
    this.zoomNavigation = pending;
    let scene;
    try {
      scene = await this.loadSceneImages(target.node, this.manifestURL, controller.signal);
    } catch (error) {
      if (this.zoomNavigation === pending) {
        this.zoomNavigation = null;
        this.setAutoPlay(false);
        this.callbacks.onZoomNavigationError?.(error);
      }
      return;
    }
    if (this.zoomNavigation !== pending) return;
    this.zoomNavigation = null;
    const previous = this.zoomTransition;
    const reversing = previous?.node === target.node && previous.tile === target.tile && previous.entering !== entering;
    const progress = reversing ? 1 - previous.progress : 0;
    this.finishZoomTransition();
    const parent = entering ? this.node : target.node;
    const child = entering ? target.node : this.node;
    const linkedImage = entering ? this.gallery?.images.get(child) : scene.images.get(child);
    const animated = Boolean(linkedImage && progress < 1 && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
    if (animated) this.startZoomTransition(entering, target.tile, progress);
    this.view = mapTileViewport(this.view, parent, child, target.tile, entering);
    this.resetDetails();
    if (reversing) this.tileImages = previous.details;
    this.packController = this.packSize ? new AbortController() : null;
    this.node = target.node; this.useSceneImages(scene); this.anchored = true;
    target.commit?.();
    this.select(entering ? null : target.tile);
    this.callbacks.onState?.('ready', undefined, animated);
    if (animated && progress > 0) this.callbacks.onZoomTransition?.(progress);
    if (scene.missingLinkedImage) this.callbacks.onDetailError?.();
  }
  startZoomTransition(entering, tile, progress) {
    const start = performance.now();
    const duration = (1 - progress) * ZOOM_TRANSITION_MS;
    const playback = this.autoPlay;
    let previousTime = start, revealTime = 0;
    const transition = { entering, node: this.node, image: this.image, tile, progress,
      selected: this.selected, details: new Map(this.tileImages),
      previewLevels: this.node.preview_levels?.length ? new Map(this.gallery?.levels) : null };
    this.zoomTransition = transition;
    const advance = time => {
      if (this.zoomTransition !== transition) return;
      if (playback) {
        revealTime += Math.min(AUTO_PLAY_REVEAL_MAX_FRAME_MS, Math.max(0, time - previousTime));
        previousTime = time;
      } else revealTime = time - start;
      const elapsed = Math.max(0, Math.min(1, revealTime / duration));
      if (elapsed === 1) this.finishZoomTransition();
      else {
        transition.progress = progress + (1 - progress) * elapsed * elapsed * (3 - 2 * elapsed);
        this.callbacks.onZoomTransition?.(transition.progress);
        transition.frame = window.requestAnimationFrame(advance);
      }
      this.draw();
    };
    transition.frame = window.requestAnimationFrame(advance);
  }
  finishZoomTransition() {
    if (!this.zoomTransition) return;
    window.cancelAnimationFrame(this.zoomTransition.frame);
    this.zoomTransition = null;
    this.callbacks.onZoomTransition?.(1);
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
      this.zoom(Math.max(1, distance(next)) / Math.max(1, distance(previous)), oldCenter, newCenter);
    } else this.pan(current.x - prior.x, current.y - prior.y);
  }
  selectAt(point) { this.select(hitTile(this.node, screenToImage(point, this.view))); }
  select(tile) { this.selected = tile; this.callbacks.onSelect?.(tile); this.draw(); }
  enter() { if (this.selected?.child_id) this.callbacks.onEnter?.(this.selected); }
  setAutoPlay(enabled, { transient = false } = {}) {
    const active = Boolean(enabled && this.ready && this.callbacks.onZoomNavigate);
    if (this.autoPlay === active) return;
    this.autoPlay = active;
    if (!active) {
      window.cancelAnimationFrame(this.autoPlayRun?.frame);
      this.autoPlayRun = null;
      this.cancelZoomNavigation();
      this.callbacks.onAutoPlayChange?.(false, transient);
      if (this.ready && this.node.preview_levels?.length) this.requestImageDraw();
      return;
    }
    const run = { time: null };
    this.autoPlayRun = run;
    const advance = time => {
      if (this.autoPlayRun !== run) return;
      if (!this.ready || this.pointers.size) { this.setAutoPlay(false); return; }
      const elapsed = Math.min(AUTO_PLAY_MAX_FRAME_MS, Math.max(0, time - (run.time ?? time)));
      run.time = time;
      // Keep the last painted camera while artwork loads. Existing handoff
      // fades reproject themselves from the moving camera after commit.
      // Updating time while waiting also prevents catch-up on its first frame.
      if (elapsed && !this.zoomNavigation) {
        try { this.zoom(16 ** (-elapsed * this.autoPlaySpeed / AUTO_PLAY_LEVEL_MS)); }
        catch (error) { this.setAutoPlay(false); this.callbacks.onZoomNavigationError?.(error); }
      }
      if (this.autoPlayRun === run) run.frame = window.requestAnimationFrame(advance);
    };
    run.frame = window.requestAnimationFrame(advance);
    this.callbacks.onAutoPlayChange?.(true, transient);
  }
  setAutoPlaySpeed(multiplier) {
    if (Number.isFinite(multiplier)) this.autoPlaySpeed = Math.max(0.5, Math.min(3, multiplier));
  }
  isVisible(view, x, y, width, height) {
    return view.x + (x + width) * view.scale >= 0 && view.y + (y + height) * view.scale >= 0
      && view.x + x * view.scale <= this.width && view.y + y * view.scale <= this.height;
  }
  drawLinkedTile(parent, tile, view = this.view, x = 0, y = 0, scale = 1, depth = 0) {
    const gallery = this.gallery;
    const child = gallery?.nodes[tile.child_id];
    const preview = gallery?.images.get(child);
    if (!preview) return false;

    const ratio = scale * tileToChildRatio(parent, child);
    const center = tileCenter(parent, tile);
    const width = child.width * ratio, height = child.height * ratio;
    const left = x + center.x * scale - width / 2, top = y + center.y * scale - height / 2;
    const projected = Math.max(width, height) * view.scale * this.dpr;
    if (depth && projected < 1) return false;
    if (!this.isVisible(view, left, top, width, height)) return false;

    const image = this.previewFor(child, Math.round(projected), preview);
    this.context.drawImage(image, left, top, width, height);
    // Include the destination's own links at the same projected size on either side of a handoff.
    if (depth < MAX_LINKED_TILE_DEPTH) {
      for (const nested of gallery.linkedTiles.get(child) ?? []) {
        this.drawLinkedTile(child, nested, view, left, top, ratio, depth + 1);
      }
    }
    return true;
  }
  drawTileSelection(tile, x, y, width, height, scale, selected) {
    if (tile !== selected || tile.child_id) return;
    const ctx = this.context;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 3 / scale;
    ctx.strokeRect(x + 1.5 / scale, y + 1.5 / scale, width - 3 / scale, height - 3 / scale);
  }
  drawOutgoingChildDetails(parent, transition) {
    const ctx = this.context;
    const { node, image, tile, selected, details, progress } = transition;
    const ratio = tileToChildRatio(parent, node);
    const center = tileCenter(parent, tile);
    const scale = ratio * this.view.scale;
    const width = node.width / node.grid, height = node.height / node.grid;
    const showDetails = scale * node.width * this.dpr > this.detailEdge(node, image);
    ctx.save();
    ctx.translate(center.x - node.width * ratio / 2, center.y - node.height * ratio / 2);
    ctx.scale(ratio, ratio);
    ctx.globalAlpha = 1 - progress;
    for (const cell of node.tiles) {
      const x = cell.col * width, y = cell.row * height;
      const detail = showDetails && !cell.child_id && details.get(`${cell.row}:${cell.col}`)?.image;
      if (detail) ctx.drawImage(detail, x, y, width, height);
      this.drawTileSelection(cell, x, y, width, height, scale, selected);
    }
    ctx.restore();
  }
  drawOutgoingParent(transition) {
    const ctx = this.context;
    const { node, image, tile, selected, details, progress } = transition;
    // Reproject the parent from the current child camera, even if the gesture is still moving it.
    const view = mapTileViewport(this.view, node, this.node, tile, false);
    const width = node.width / node.grid, height = node.height / node.grid;
    const projected = view.scale * node.width * this.dpr;
    const showDetails = projected > this.detailEdge(node, image);
    ctx.save();
    ctx.translate(view.x, view.y); ctx.scale(view.scale, view.scale);
    ctx.drawImage(this.previewFor(node, Math.round(projected), image), 0, 0, node.width, node.height);
    for (const cell of node.tiles) {
      const x = cell.col * width, y = cell.row * height;
      if (cell === tile || !this.isVisible(view, x, y, width, height)) continue;
      const linked = cell.child_id && this.drawLinkedTile(node, cell, view);
      const detail = showDetails && !linked && details.get(`${cell.row}:${cell.col}`)?.image;
      if (detail) ctx.drawImage(detail, x, y, width, height);
      this.drawTileSelection(cell, x, y, width, height, view.scale, selected);
    }
    ctx.restore();
    // Fade the composed context as a whole, including native detail from the previous scene.
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out'; ctx.globalAlpha = progress; ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, this.width, this.height);
    ctx.restore();
  }
  draw() {
    const ctx = this.context; if (!ctx) return;
    ctx.setTransform(this.dpr || 1, 0, 0, this.dpr || 1, 0, 0); ctx.clearRect(0, 0, this.width, this.height);
    if (!this.ready || !this.image) return;
    const { x, y, scale } = this.view, node = this.node;
    const transition = this.zoomTransition;
    const entering = transition?.entering;
    const progress = transition?.progress ?? 1;
    const opacity = entering ? 1 : progress;
    const projected = scale * node.width * this.dpr, detailEdge = this.detailEdge(node, this.image);
    const preview = this.previewFor(node, Math.round(projected), this.image);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = node.preview_levels?.length ? 'medium' : 'high';
    if (entering) this.drawOutgoingParent(transition);
    ctx.save(); ctx.translate(x, y); ctx.scale(scale, scale);
    ctx.globalAlpha = opacity;
    ctx.drawImage(preview, 0, 0, node.width, node.height);
    const tw = node.width / node.grid, th = node.height / node.grid;
    const details = [];
    for (const tile of node.tiles || []) {
      const tx = tile.col * tw, ty = tile.row * th;
      if (!this.isVisible(this.view, tx, ty, tw, th)) continue;
      const outgoingTile = !entering && transition?.tile === tile;
      // The focused child stays opaque in either direction.
      ctx.globalAlpha = outgoingTile ? 1 : opacity;
      const linkedPreviewDrawn = tile.child_id && this.drawLinkedTile(node, tile);
      if (outgoingTile && linkedPreviewDrawn) this.drawOutgoingChildDetails(node, transition);
      ctx.globalAlpha = progress;
      if (!linkedPreviewDrawn && tile.image && projected > detailEdge) {
        const key = `${tile.row}:${tile.col}`, cached = this.tileImages.get(key);
        details.push({ key, tile, distance: (x + (tx + tw / 2) * scale - this.width / 2) ** 2 + (y + (ty + th / 2) * scale - this.height / 2) ** 2 });
        if (cached?.image) {
          ctx.drawImage(cached.image, tx, ty, tw, th);
          this.tileImages.delete(key); this.tileImages.set(key, cached);
        }
      }
      this.drawTileSelection(tile, tx, ty, tw, th, scale, this.selected);
    }
    // Rebuild the queue on each pan. A viewport larger than the cache uses its
    // nearest cells, retaining the preview outside that budget without churn.
    this.detailQueue = details.sort((a, b) => a.distance - b.distance).slice(0, DETAIL_IMAGE_LIMIT);
    this.detailKeys = new Set(this.detailQueue.map(detail => detail.key));
    ctx.restore(); this.loadDetails(); this.callbacks.onZoom?.(scale);
    this.loadPreviewLevel(projected, detailEdge);
  }
}

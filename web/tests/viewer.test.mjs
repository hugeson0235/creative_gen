import test from 'node:test';
import assert from 'node:assert/strict';
import { fitViewport, imageToScreen, screenToImage, zoomViewport, constrainViewport, hitTile, ancestry, childNode, LatestRequest } from '../dist/viewer.js';

test('fit centers a wide image with useful inset', () => {
  assert.deepEqual(fitViewport(1000, 800, 2000, 1000, 40), { scale: 0.46, x: 40, y: 170 });
});
test('coordinate transforms round trip at arbitrary pan and zoom', () => {
  const view = { scale: 3.4, x: -300, y: 27 };
  const point = { x: 45, y: 70 };
  const result = screenToImage(imageToScreen(point, view), view);
  assert.ok(Math.abs(result.x - point.x) < 1e-10);
  assert.ok(Math.abs(result.y - point.y) < 1e-10);
});
test('zoom keeps the image coordinate beneath the cursor fixed', () => {
  const view = { scale: 1, x: 20, y: 50 }, cursor = { x: 333, y: 231 };
  const result = zoomViewport(view, 2, cursor, 0.1, 8);
  assert.deepEqual(screenToImage(cursor, result), screenToImage(cursor, view));
  assert.equal(zoomViewport(result, 100, cursor, 0.1, 8).scale, 8);
});
test('panning bounds retain some image and center undersized images', () => {
  assert.deepEqual(constrainViewport({ scale: 1, x: -9999, y: 99 }, 1000, 800, 2000, 200), { scale: 1, x: -1904, y: 300 });
});
const root = { id: 'root', parent_id: null, width: 800, height: 400, grid: 2, tiles: [
  { row: 0, col: 0, child_id: 'child' }, { row: 0, col: 1, child_id: null },
  { row: 1, col: 0 }, { row: 1, col: 1 }
] };
const child = { id: 'child', parent_id: 'root', parent_tile: [0, 0] };
test('tile hit test respects rectangular dimensions, edges and missing cells', () => {
  assert.equal(hitTile(root, { x: 799, y: 399 }), root.tiles[3]);
  assert.equal(hitTile(root, { x: 400, y: 0 }), root.tiles[1]);
  for (const point of [{ x: -1, y: 0 }, { x: 800, y: 0 }, { x: 0, y: 400 }]) assert.equal(hitTile(root, point), null);
  assert.equal(hitTile({ ...root, tiles: [] }, { x: 1, y: 1 }), null);
});
test('only actual linked children can be entered; parent trail is stable', () => {
  const nodes = { root, child };
  assert.equal(childNode(nodes, root, root.tiles[0]), child);
  assert.equal(childNode(nodes, root, root.tiles[1]), null);
  assert.deepEqual(ancestry(nodes, 'child').map(node => node.id), ['root', 'child']);
  assert.deepEqual(ancestry({ child }, 'child').map(node => node.id), ['child']);
});
test('ancestry rejects cycles rather than locking the browser', () => {
  assert.throws(() => ancestry({ a: { id: 'a', parent_id: 'b' }, b: { id: 'b', parent_id: 'a' } }, 'a'), /cycle/i);
});
test('stale async image results cannot commit after selection changes', async () => {
  const requests = new LatestRequest();
  const first = requests.begin();
  let release;
  const oldImage = new Promise(resolve => { release = resolve; });
  const committed = [];
  const pending = oldImage.then(value => { if (requests.isCurrent(first)) committed.push(value); });
  const second = requests.begin();
  if (requests.isCurrent(second)) committed.push('new species');
  release('old species');
  await pending;
  assert.deepEqual(committed, ['new species']);
  requests.invalidate();
  assert.equal(requests.isCurrent(second), false);
});

test('manifest validation rejects invalid dimensions and out-of-bounds tiles', async () => {
  const { validateManifest } = await import('../dist/viewer.js');
  const valid = { schema_version: 1, root_id: 'root', species: 'charizard', method: 'bootstrap', nodes: { root: { ...root, species: 'charizard', preview: 'preview.jpg', tiles: [{ row: 0, col: 0 }] } } };
  assert.equal(validateManifest(valid, 'charizard', 'bootstrap'), valid);
  assert.throws(() => validateManifest({ ...valid, nodes: { root: { ...valid.nodes.root, width: 0 } } }, 'charizard', 'bootstrap'), /dimensions/i);
  assert.throws(() => validateManifest({ ...valid, nodes: { root: { ...valid.nodes.root, tiles: [{ row: 2, col: 0 }] } } }, 'charizard', 'bootstrap'), /tile/i);
});
test('manifest validation rejects mismatched labels and broken recursive links', async () => {
  const { validateManifest } = await import('../dist/viewer.js');
  const data = { schema_version: 1, root_id: 'root', species: 'charizard', method: 'bootstrap', nodes: { root: { ...root, species: 'charizard', preview: 'preview.jpg' } } };
  assert.throws(() => validateManifest(data, 'blastoise', 'bootstrap'), /match/i);
  assert.throws(() => validateManifest(data, 'charizard', 'bootstrap'), /child/i);
});

// A controlled image loader exercises the real renderer's asynchronous state,
// without a browser, network request, or fabricated gallery asset.
async function rendererHarness({ width = 1000, height = 800, dpr = 1, callbacks = {} } = {}) {
  const { MosaicViewer } = await import('../dist/viewer.js');
  const originals = { window: globalThis.window, Image: globalThis.Image, ResizeObserver: globalThis.ResizeObserver };
  const loads = [], painted = [], states = [], detailErrors = [], handlers = new Map(), size = { width, height };
  globalThis.window = { devicePixelRatio: dpr };
  globalThis.ResizeObserver = class { observe() {} };
  globalThis.Image = class { constructor() { this.naturalWidth = 2000; loads.push(this); } };
  const context = new Proxy({}, { get: (_target, name) => name === 'drawImage' ? image => painted.push(image.src) : () => {} });
  const canvas = { getContext: () => context, addEventListener: (name, handler) => handlers.set(name, handler),
    getBoundingClientRect: () => ({ left: 17, top: 23, ...size }), focus() {}, setPointerCapture() {},
    classList: { add() {}, remove() {} }, parentElement: { getBoundingClientRect: () => ({ ...size }) } };
  const viewer = new MosaicViewer(canvas, { onState: state => states.push(state), onDetailError: () => detailErrors.push('error'), ...callbacks });
  return { viewer, loads, painted, states, detailErrors, dispatch(name, values = {}) {
    const event = { button: 0, clientX: 17, clientY: 23, preventDefault() { this.defaultPrevented = true; }, ...values };
    handlers.get(name)?.(event); return event;
  }, setSize(width, height) { Object.assign(size, { width, height }); },
  restore() { viewer.clear(); for (const [name, value] of Object.entries(originals)) { if (value === undefined) delete globalThis[name]; else globalThis[name] = value; } } };
}

async function openInteractionNode(h, node = root) {
  const pending = h.viewer.open({ ...node, preview: 'preview.webp' }, 'https://example.test/manifest.json');
  h.loads.at(-1).onload(); await pending;
}
const canvasPoint = point => ({ clientX: point.x + 17, clientY: point.y + 23 });

test('double-click enters the clicked expandable tile through current pan and zoom', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    await openInteractionNode(h); h.viewer.select(root.tiles[1]);
    h.viewer.view = { scale: 1.4, x: -100, y: 50 };
    const event = h.dispatch('dblclick', canvasPoint({ x: 180, y: 190 }));
    assert.deepEqual(entered, [root.tiles[0]]);
    assert.equal(h.viewer.selected, root.tiles[0]);
    assert.equal(event.defaultPrevented, true);
  } finally { h.restore(); }
});

test('double-clicking a leaf fits that tile in the viewport instead of entering a stale selection', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    const node = largeNode('leaf-fit'); node.tiles[0].child_id = 'child';
    await openInteractionNode(h, node); h.viewer.select(node.tiles[0]);
    const tile = node.tiles.find(value => value.row === 5 && value.col === 8);
    h.viewer.view = { scale: 0.5, x: -1676, y: -1008 };
    h.dispatch('dblclick', canvasPoint({ x: 500, y: 400 }));
    assert.equal(h.viewer.selected, tile); assert.deepEqual(entered, []);
    const center = imageToScreen({ x: (tile.col + 0.5) * 512, y: (tile.row + 0.5) * 512 }, h.viewer.view);
    assert.deepEqual(center, { x: 500, y: 400 });
    assert.equal(h.viewer.view.scale * 512, 720, 'the 512-pixel leaf fills the available inset height');
    assert.equal(h.viewer.fitted, false, 'a tile fit must not be mistaken for a whole-mosaic fit');
    h.viewer.fit(); assert.equal(h.viewer.fitted, true); assert.ok(h.viewer.view.scale < 0.1);
  } finally { h.restore(); }
});

test('double-clicking background fits the whole mosaic and clears a stale expandable selection', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    await openInteractionNode(h); h.viewer.select(root.tiles[0]);
    h.viewer.view = { scale: 2, x: 100, y: 100 };
    h.dispatch('dblclick', canvasPoint({ x: 5, y: 5 }));
    assert.equal(h.viewer.selected, null); assert.deepEqual(entered, []);
    assert.equal(h.viewer.view.scale, 1.15);
    assert.ok(Math.abs(h.viewer.view.x - 40) < 1e-10);
    assert.ok(Math.abs(h.viewer.view.y - 170) < 1e-10);
    assert.equal(h.viewer.fitted, true);
  } finally { h.restore(); }
});

test('double-click cannot navigate or refit while loading, dragging or pinching', async () => {
  for (const state of ['loading', 'dragged', 'gesture', 'pointer']) {
    const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
    try {
      await openInteractionNode(h); h.viewer.select(root.tiles[1]);
      h.viewer.view = { scale: 2, x: 100, y: 100 }; const before = { ...h.viewer.view };
      if (state === 'loading') h.viewer.ready = false;
      else if (state === 'pointer') h.viewer.pointers.set(1, { x: 500, y: 300 });
      else h.viewer[state] = true;
      h.dispatch('dblclick', canvasPoint({ x: 500, y: 300 }));
      assert.deepEqual(entered, [], state); assert.deepEqual(h.viewer.view, before, state);
      assert.equal(h.viewer.selected, root.tiles[1], state);
    } finally { h.restore(); }
  }
});

test('nonprimary double-clicks do not change the image or selected tile', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    await openInteractionNode(h); h.viewer.select(root.tiles[1]);
    const before = { ...h.viewer.view };
    h.dispatch('dblclick', { ...canvasPoint(imageToScreen({ x: 200, y: 100 }, before)), button: 2 });
    assert.deepEqual(entered, []); assert.deepEqual(h.viewer.view, before);
    assert.equal(h.viewer.selected, root.tiles[1]);
  } finally { h.restore(); }
});

test('a completed multi-pointer tap cannot become a double-click navigation', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    await openInteractionNode(h); h.viewer.select(root.tiles[1]);
    h.viewer.view = { scale: 2, x: 100, y: 100 }; const before = { ...h.viewer.view };
    h.dispatch('pointerdown', { ...canvasPoint({ x: 500, y: 300 }), pointerId: 1 });
    h.dispatch('pointerdown', { ...canvasPoint({ x: 510, y: 300 }), pointerId: 2 });
    h.dispatch('pointerup', { ...canvasPoint({ x: 500, y: 300 }), pointerId: 1 });
    h.dispatch('pointerup', { ...canvasPoint({ x: 510, y: 300 }), pointerId: 2 });
    h.dispatch('dblclick', canvasPoint({ x: 500, y: 300 }));
    assert.deepEqual(entered, []); assert.deepEqual(h.viewer.view, before);
    assert.equal(h.viewer.selected, root.tiles[1]);
  } finally { h.restore(); }
});

test('a first-press drag invalidates both presses of double-click but a later clean sequence works', async () => {
  const entered = [], h = await rendererHarness({ callbacks: { onEnter: tile => entered.push(tile) } });
  try {
    await openInteractionNode(h); h.viewer.select(root.tiles[1]);
    h.viewer.view = { scale: 2, x: 100, y: 0 }; const before = { ...h.viewer.view };
    const point = canvasPoint({ x: 500, y: 300 });
    h.dispatch('pointerdown', { ...point, pointerId: 1 });
    h.dispatch('pointermove', { ...canvasPoint({ x: 530, y: 300 }), pointerId: 1 });
    h.dispatch('pointermove', { ...point, pointerId: 1 });
    h.dispatch('pointerup', { ...point, pointerId: 1 });
    h.dispatch('click', { ...point, detail: 1 });
    h.dispatch('pointerdown', { ...point, pointerId: 1 });
    h.dispatch('pointerup', { ...point, pointerId: 1 });
    h.dispatch('click', { ...point, detail: 2 });
    h.dispatch('dblclick', { ...point, detail: 2 });
    assert.deepEqual(entered, []); assert.deepEqual(h.viewer.view, before);
    assert.equal(h.viewer.selected, root.tiles[1], 'the rejected sequence must not change selection');
    for (const detail of [1, 2]) {
      h.dispatch('pointerdown', { ...point, pointerId: 1 });
      h.dispatch('pointerup', { ...point, pointerId: 1 });
      h.dispatch('click', { ...point, detail });
    }
    h.dispatch('dblclick', { ...point, detail: 2 });
    assert.deepEqual(entered, [root.tiles[0]], 'a fresh native click-count sequence restores normal entry');
  } finally { h.restore(); }
});

test('leaf fitting uses a changed DOM size before ResizeObserver has delivered it', async () => {
  const h = await rendererHarness();
  try {
    await openInteractionNode(h, largeNode('pending-resize'));
    h.viewer.view = { scale: 0.5, x: -1676, y: -1008 };
    h.setSize(1000, 807);
    h.dispatch('dblclick', canvasPoint({ x: 500, y: 400 }));
    assert.equal(h.viewer.height, 807);
    assert.deepEqual(imageToScreen({ x: 4352, y: 2816 }, h.viewer.view), { x: 500, y: 403.5 });
    assert.equal(h.viewer.view.scale * 512, 727);
  } finally { h.restore(); }
});

test('whole-image fitting uses a changed DOM size before ResizeObserver has delivered it', async () => {
  const h = await rendererHarness();
  try {
    await openInteractionNode(h); h.viewer.view = { scale: 2, x: 100, y: 100 };
    h.setSize(1000, 813);
    h.dispatch('dblclick', canvasPoint({ x: 5, y: 5 }));
    assert.equal(h.viewer.height, 813);
    const center = imageToScreen({ x: 400, y: 200 }, h.viewer.view);
    assert.ok(Math.abs(center.x - 500) < 1e-10); assert.equal(center.y, 406.5);
  } finally { h.restore(); }
});

test('leaf fitting respects the viewer maximum zoom on unusually dense grids', async () => {
  const h = await rendererHarness();
  try {
    const node = { id: 'dense', width: 512, height: 512, grid: 64, preview: 'dense.webp', tiles: [{ row: 31, col: 31 }] };
    await openInteractionNode(h, node);
    h.dispatch('dblclick', canvasPoint(imageToScreen({ x: 252, y: 252 }, h.viewer.view)));
    assert.equal(h.viewer.view.scale, 23, 'tile fitting uses the existing whole-image-relative zoom limit');
    assert.deepEqual(imageToScreen({ x: 252, y: 252 }, h.viewer.view), { x: 500, y: 400 });
  } finally { h.restore(); }
});
test('renderer does not paint an old species whose preview loads last', async () => {
  const h = await rendererHarness();
  try {
    const first = h.viewer.open({ ...root, preview: 'old.jpg' }, 'https://example.test/manifest.json');
    const second = h.viewer.open({ ...root, preview: 'new.jpg' }, 'https://example.test/manifest.json');
    h.loads[1].onload(); await second;
    h.loads[0].onload(); await first;
    assert.equal(h.viewer.image.src, 'https://example.test/new.jpg');
    assert.ok(h.painted.length > 0);
    assert.ok(h.painted.every(url => url.endsWith('/new.jpg')));
    assert.equal(h.states.filter(state => state === 'ready').length, 1);
  } finally { h.restore(); }
});
test('renderer suppresses stale errors but reports a missing current image', async () => {
  const h = await rendererHarness();
  try {
    const first = h.viewer.open({ ...root, preview: 'old.jpg' }, 'https://example.test/manifest.json');
    const second = h.viewer.open({ ...root, preview: 'new.jpg' }, 'https://example.test/manifest.json');
    h.loads[0].onerror(); await first;
    assert.equal(h.states.includes('error'), false);
    h.loads[1].onerror(); await second;
    assert.equal(h.states.at(-1), 'error');
    assert.equal(h.viewer.ready, false);
    assert.deepEqual(h.painted, []);
  } finally { h.restore(); }
});

function largeNode(label) {
  return { id: label, parent_id: null, width: 8192, height: 8192, grid: 16, preview: `${label}/preview.webp`,
    tiles: Array.from({ length: 256 }, (_, index) => ({ row: Math.floor(index / 16), col: index % 16,
      image: `${label}/tiles/${Math.floor(index / 16)}_${index % 16}.webp` })) };
}
async function openLarge(h, label) {
  const pending = h.viewer.open(largeNode(label), 'https://example.test/manifest.json');
  h.loads.at(-1).naturalWidth = 2048; h.loads.at(-1).onload(); await pending;
}
const flushImages = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); };
function showCell(viewer, index) {
  viewer.view = { scale: 1, x: -(index % 16) * 512 - 0.5, y: -Math.floor(index / 16) * 512 - 0.5 };
  viewer.draw();
}

test('intermediate zoom loads native detail when its physical canvas pixels exceed the preview', async () => {
  for (const dpr of [1, 2]) {
    const h = await rendererHarness({ dpr });
    try {
      await openLarge(h, 'root');
      h.viewer.view = { scale: 0.2, x: 0, y: 0 }; h.viewer.draw();
      assert.equal(h.loads.length - 1, dpr === 2 ? 8 : 0,
        'the same CSS zoom needs native detail on DPR2 but fits within the preview on DPR1');
      if (dpr === 2) {
        const image = h.loads.at(-1), url = image.src;
        image.naturalWidth = 512; image.onload(); await flushImages();
        assert.ok(h.painted.includes(url), 'decoded native pixels must actually paint at the intermediate zoom');
      }
    } finally { h.restore(); }
  }
});

test('detail resolution uses the capped canvas DPR rather than the uncapped device ratio', async () => {
  const h = await rendererHarness({ dpr: 3 });
  try {
    await openLarge(h, 'root');
    assert.equal(h.viewer.canvas.width, 2000);
    assert.equal(h.viewer.canvas.height, 1600);
    h.viewer.view = { scale: 0.11, x: 0, y: 0 }; h.viewer.draw();
    assert.equal(h.loads.length - 1, 0, '1802 backing pixels fit the preview even on a DPR3 device');
    h.viewer.view = { scale: 0.2, x: 0, y: 0 }; h.viewer.draw();
    assert.equal(h.loads.length - 1, 8, '3277 backing pixels require native detail under the same cap');
  } finally { h.restore(); }
});

test('large-grid detail loads are bounded and newly visible cells precede old queued cells', async () => {
  const h = await rendererHarness();
  try {
    await openLarge(h, 'root');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    assert.equal(h.loads.length - 1, 8, 'a visible area larger than eight cells must queue the rest');
    const firstRequests = h.loads.slice(1);
    h.viewer.view = { scale: 0.5, x: -3000.5, y: -3000.5 }; h.viewer.draw();
    assert.equal(h.loads.length - 1, 8, 'panning cannot exceed the active request limit');
    firstRequests[0].onload(); await flushImages();
    assert.equal(h.loads.length - 1, 9, 'one completed request makes one slot available');
    assert.match(h.loads.at(-1).src, /\/tiles\/1[1-5]_1[1-5]\.webp$/, 'the next request belongs to the newly visible corner');
    for (const image of firstRequests.slice(1)) image.onload();
    await flushImages();
    assert.equal(h.loads.length - 1, 16, 'each completion replaces only its own request slot');
  } finally { h.restore(); }
});

test('panning beyond detail capacity evicts images and returning refetches their native pixels', async () => {
  const h = await rendererHarness({ width: 500, height: 500 });
  try {
    await openLarge(h, 'root');
    for (let index = 0; index < 70; index++) {
      const before = h.loads.length;
      showCell(h.viewer, index);
      assert.equal(h.loads.length, before + 1);
      h.loads.at(-1).naturalWidth = 512; h.loads.at(-1).onload(); await flushImages();
      assert.ok([...h.viewer.tileImages.values()].filter(entry => entry.image).length <= 64);
    }
    const before = h.loads.length;
    showCell(h.viewer, 0);
    assert.equal(h.loads.length, before + 1, 'evicted cells must load again when revisited');
    assert.match(h.loads.at(-1).src, /\/tiles\/0_0\.webp$/);
    const revisitedURL = h.loads.at(-1).src;
    h.loads.at(-1).naturalWidth = 512; h.loads.at(-1).onload(); await flushImages();
    assert.equal(h.painted.at(-1), revisitedURL, 'the native image replaces its preview after refetch');
  } finally { h.restore(); }
});

test('stale detail completions cannot paint, report errors or release slots in the new node', async () => {
  const h = await rendererHarness();
  try {
    await openLarge(h, 'old');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    const staleHandlers = h.loads.slice(1).map(image => ({ resolve: image.onload, reject: image.onerror }));
    await openLarge(h, 'new');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    const before = h.loads.length;
    const currentFirst = h.loads.at(-1);
    h.painted.length = 0;
    staleHandlers[0].resolve(); staleHandlers[1].reject(); await flushImages();
    assert.equal(h.loads.length, before, 'old completions must not make space in the new queue');
    assert.deepEqual(h.detailErrors, []);
    assert.ok(h.painted.every(url => !url.includes('/old/')));
    currentFirst.onload(); await flushImages();
    assert.equal(h.loads.length, before + 1, 'a current completion still makes exactly one slot available');
    assert.ok(h.painted.every(url => !url.includes('/old/')));
  } finally { h.restore(); }
});

test('detail results settled just before navigation cannot commit in its next microtask', async () => {
  const h = await rendererHarness();
  try {
    await openLarge(h, 'old');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    const oldRequests = h.loads.slice(1);
    h.painted.length = 0;
    oldRequests[0].onload(); oldRequests[1].onerror();
    await openLarge(h, 'new');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    await flushImages();
    assert.equal(h.viewer.detailRequests.size, 8);
    assert.equal(h.viewer.tileImages.size, 0);
    assert.deepEqual(h.detailErrors, []);
    assert.ok(h.painted.every(url => !url.includes('/old/')));
  } finally { h.restore(); }
});

test('a current failed detail falls back to the preview and frees its request slot once', async () => {
  const h = await rendererHarness();
  try {
    await openLarge(h, 'root');
    h.viewer.view = { scale: 0.5, x: -0.5, y: -0.5 }; h.viewer.draw();
    const failed = h.loads[1], failedURL = failed.src, before = h.loads.length;
    failed.onerror(); await flushImages();
    assert.deepEqual(h.detailErrors, ['error']);
    assert.equal(h.loads.length, before + 1);
    assert.equal(h.viewer.detailRequests.size, 8);
    assert.equal(h.viewer.ready, true);
    h.viewer.draw(); await flushImages();
    assert.equal(h.loads.filter(image => image.src === failedURL).length, 1, 'draws must not retry a failed tile in a loop');
    assert.ok(h.painted.every(url => url !== failedURL));
  } finally { h.restore(); }
});

test('a viewport showing more cells than cache capacity settles without repeatedly fetching evicted visible cells', async () => {
  const h = await rendererHarness({ width: 4096, height: 4096 });
  try {
    await openLarge(h, 'root');
    const completed = new Set();
    for (let round = 0; round < 20; round++) {
      for (const image of h.loads.slice(1)) {
        if (!completed.has(image)) { completed.add(image); image.onload(); }
      }
      await flushImages();
    }
    assert.equal(h.loads.length - 1, 64, 'the nearest visible detail region must fit the decoded image budget');
    assert.equal([...h.viewer.tileImages.values()].filter(entry => entry.image).length, 64);
    const before = h.loads.length;
    h.viewer.draw(); await flushImages();
    assert.equal(h.loads.length, before, 'a stationary large viewport must not churn the cache');
  } finally { h.restore(); }
});

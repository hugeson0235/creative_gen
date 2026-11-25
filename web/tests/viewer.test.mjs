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
async function rendererHarness() {
  const { MosaicViewer } = await import('../dist/viewer.js');
  const originals = { window: globalThis.window, Image: globalThis.Image, ResizeObserver: globalThis.ResizeObserver };
  const loads = [], painted = [], states = [];
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.ResizeObserver = class { observe() {} };
  globalThis.Image = class { constructor() { this.naturalWidth = 2000; loads.push(this); } };
  const context = new Proxy({}, { get: (_target, name) => name === 'drawImage' ? image => painted.push(image.src) : () => {} });
  const canvas = { getContext: () => context, addEventListener() {}, parentElement: { getBoundingClientRect: () => ({ width: 1000, height: 800 }) } };
  const viewer = new MosaicViewer(canvas, { onState: state => states.push(state) });
  return { viewer, loads, painted, states, restore() { for (const [name, value] of Object.entries(originals)) { if (value === undefined) delete globalThis[name]; else globalThis[name] = value; } } };
}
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

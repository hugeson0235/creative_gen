import { MosaicViewer, LatestRequest, ancestry, childNode, validateManifest } from './viewer.js';

const $ = id => document.getElementById(id);
const ui = Object.fromEntries(['species-search', 'species-list', 'available-only', 'catalog-count', 'gallery-count', 'species-title', 'species-number', 'evolution-path', 'breadcrumbs', 'depth-label', 'node-summary', 'image-dimensions', 'viewer-state', 'state-kicker', 'state-title', 'state-description', 'retry-load', 'zoom-in', 'zoom-out', 'fit-view', 'zoom-level', 'parent-node', 'tile-select', 'enter-tile', 'tile-heading', 'tile-description', 'detail-status', 'artifact-status'].map(id => [id, $(id)]));
const catalogURL = new URL('data/catalog.json', document.baseURI);
const selection = new LatestRequest();
let catalog = null, species = null, method = 'guided', manifest = null, manifestURL = null, node = null, selectedTile = null, activeController = null, retryAction = null;
const titleCase = name => String(name || '').replace(/(^|[-\s])\w/g, c => c.toUpperCase()).replaceAll('-', ' ');
const displayName = name => catalog?.species.find(entry => entry.name === name)?.display_name || titleCase(name);
const galleries = name => catalog?.gallery?.filter(entry => entry.species === name) || [];
const galleryFor = (name, selectedMethod) => galleries(name).find(entry => entry.method === selectedMethod);

function showState(state, title, description, retry = null) {
  ui['viewer-state'].hidden = state === 'ready'; ui['viewer-state'].dataset.state = state;
  ui['state-kicker'].textContent = state === 'error' ? 'ASSET UNAVAILABLE' : state === 'loading' ? 'OPENING THE COLLECTION' : 'MORE TO DISCOVER';
  ui['state-title'].textContent = title; ui['state-description'].textContent = description;
  ui['retry-load'].hidden = !retry; retryAction = retry;
}
function setControls(ready) {
  for (const id of ['zoom-in', 'zoom-out', 'fit-view', 'tile-select']) ui[id].disabled = !ready;
  ui['parent-node'].disabled = !node?.parent_id;
}
const viewer = new MosaicViewer($('artwork'), {
  onState(state, error) {
    setControls(state === 'ready');
    if (state === 'ready') {
      showState('ready', '', '');
      ui['artifact-status'].textContent = 'Generated gallery artifact · no live generation';
    } else if (state === 'loading') showState('loading', 'Opening the mosaic', 'Loading the generated image. Native tiles appear as you zoom in.');
    else {
      showState('error', 'This image could not be opened', error?.message || 'The generated preview is missing.', () => node && openNode(node.id));
      ui['artifact-status'].textContent = 'Image loading failed';
    }
  },
  onSelect: selectTile,
  onEnter: enterTile,
  onBack: goParent,
  onZoom: scale => { ui['zoom-level'].textContent = `${Math.round(scale * 100)}%`; },
  onDetailError: () => { ui['detail-status'].textContent = 'Some native tiles are unavailable; showing the preview.'; }
});

function resetScene() {
  viewer.clear(); manifest = null; manifestURL = null; node = null; selectedTile = null; setControls(false);
  ui['breadcrumbs'].replaceChildren(document.createTextNode('Collection')); ui['depth-label'].textContent = 'ROOT VIEW';
  ui['node-summary'].textContent = ''; ui['image-dimensions'].textContent = ''; ui['detail-status'].textContent = '';
  ui['zoom-level'].textContent = '—'; ui['tile-select'].replaceChildren(new Option('Select a tile', '')); selectTile(null);
}
function renderCatalog() {
  const query = ui['species-search'].value.trim().toLowerCase().replace(/^#/, '');
  const availableOnly = ui['available-only'].checked;
  const entries = catalog.species.filter(entry => (!availableOnly || galleries(entry.name).length) && (!query || entry.name.toLowerCase().includes(query) || entry.display_name?.toLowerCase().includes(query) || String(entry.id).padStart(3, '0').includes(query)));
  // Available entries first makes the generated collection easy to find while keeping all metadata searchable.
  entries.sort((a, b) => Number(!!galleries(b.name).length) - Number(!!galleries(a.name).length) || a.id - b.id);
  const fragment = document.createDocumentFragment();
  for (const entry of entries) {
    const available = galleries(entry.name).length > 0;
    const button = document.createElement('button'); button.type = 'button'; button.className = 'species-button'; button.dataset.species = entry.name;
    button.setAttribute('aria-current', String(entry.name === species?.name));
    button.setAttribute('aria-label', `${entry.display_name || titleCase(entry.name)}, number ${entry.id}, ${available ? 'generated mosaics available' : 'not generated yet'}`);
    const id = document.createElement('span'); id.className = 'species-id'; id.textContent = `#${String(entry.id).padStart(3, '0')}`;
    const name = document.createElement('span'); name.className = 'species-name'; name.textContent = entry.display_name || titleCase(entry.name);
    button.append(id, name);
    if (available) { const marker = document.createElement('span'); marker.className = 'availability'; marker.setAttribute('aria-hidden', 'true'); button.append(marker); }
    button.addEventListener('click', () => chooseSpecies(entry)); fragment.append(button);
  }
  if (!entries.length) { const message = document.createElement('p'); message.className = 'list-message'; message.textContent = 'No Pokémon match this search. Try a name or Pokédex number.'; fragment.append(message); }
  ui['species-list'].replaceChildren(fragment); ui['catalog-count'].textContent = `${entries.length} species`;
}
function renderContext() {
  ui['species-title'].textContent = species.display_name || titleCase(species.name);
  ui['species-number'].textContent = `#${String(species.id).padStart(3, '0')}`;
  document.title = `${species.display_name || titleCase(species.name)} · Pokédex mosaics`;
  const path = species.evolution_chain?.length ? species.evolution_chain : [species.name];
  const fragment = document.createDocumentFragment();
  for (const [index, name] of path.entries()) {
    if (index) { const separator = document.createElement('span'); separator.className = 'evolution-separator'; separator.setAttribute('aria-hidden', 'true'); fragment.append(separator); }
    const button = document.createElement('button'); button.type = 'button'; button.textContent = displayName(name);
    button.classList.toggle('active-evolution', name === species.name);
    if (name === species.name) button.setAttribute('aria-current', 'true');
    button.title = galleries(name).length ? 'Open generated mosaics' : 'View catalog entry';
    button.addEventListener('click', () => { const entry = catalog.species.find(item => item.name === name); if (entry) chooseSpecies(entry); });
    fragment.append(button);
  }
  ui['evolution-path'].replaceChildren(fragment);
  for (const button of document.querySelectorAll('[data-method]')) button.setAttribute('aria-pressed', String(button.dataset.method === method));
}
function chooseSpecies(entry) {
  species = entry;
  if (!galleryFor(entry.name, method) && galleries(entry.name).length) method = galleries(entry.name)[0].method;
  renderContext(); renderCatalog(); toggleCatalog(false); loadGallery();
  if (window.matchMedia('(max-width: 760px)').matches) $('artwork').focus({ preventScroll: true });
}
async function fetchJSON(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`File unavailable (HTTP ${response.status}).`);
  return response.json();
}
async function loadGallery() {
  activeController?.abort(); activeController = new AbortController(); const token = selection.begin(); resetScene();
  const gallery = galleryFor(species.name, method);
  if (!gallery) {
    const other = galleries(species.name).length > 0;
    showState('empty', other ? 'This method is not in the collection yet' : 'A new perspective, still to come', other ? `There is no ${method === 'guided' ? 'gradient-guided' : 'bootstrapped'} mosaic for ${displayName(species.name)}. Choose the other method to explore its generated artifact.` : `${displayName(species.name)} is in the Pokédex, but has no generated mosaic yet. Choose a species with a green marker to explore the collection.`);
    ui['artifact-status'].textContent = 'No generated artifact for this entry'; return;
  }
  showState('loading', 'Opening the mosaic', 'Reading its generation manifest and recursive tile links.');
  try {
    const url = new URL(gallery.manifest, catalogURL);
    const data = await fetchJSON(url, activeController.signal);
    if (!selection.isCurrent(token)) return;
    validateManifest(data, species.name, method);
    manifest = data; manifestURL = url; openNode(data.root_id);
  } catch (error) {
    if (!selection.isCurrent(token) || error.name === 'AbortError') return;
    showState('error', 'The mosaic could not be opened', error.message, loadGallery); ui['artifact-status'].textContent = 'Manifest loading failed';
  }
}
function openNode(id) {
  const next = manifest?.nodes[id]; if (!next) return;
  let trail;
  try { trail = ancestry(manifest.nodes, id); } catch (error) { viewer.clear(); setControls(false); showState('error', 'This mosaic has an invalid navigation link', error.message, loadGallery); return; }
  node = next; selectedTile = null; ui['detail-status'].textContent = ''; selectTile(null);
  const fragment = document.createDocumentFragment();
  for (const [index, ancestor] of trail.entries()) {
    if (index) { const divider = document.createElement('span'); divider.className = 'crumb-divider'; divider.textContent = '/'; divider.setAttribute('aria-hidden', 'true'); fragment.append(divider); }
    const button = document.createElement('button'); button.textContent = displayName(ancestor.species); button.type = 'button';
    if (ancestor.id === id) button.setAttribute('aria-current', 'location');
    button.addEventListener('click', () => openNode(ancestor.id)); fragment.append(button);
  }
  ui['breadcrumbs'].replaceChildren(fragment); ui['depth-label'].textContent = trail.length === 1 ? 'ROOT VIEW' : `DEPTH ${trail.length - 1}`;
  const count = next.tiles?.length || 0;
  const children = next.tiles?.filter(tile => childNode(manifest.nodes, next, tile)).length || 0;
  ui['node-summary'].textContent = next.tile_species ? `${count} ${displayName(next.tile_species)} tiles · ${children} expandable` : 'Generated image · base evolution';
  ui['image-dimensions'].textContent = `${next.width.toLocaleString()} × ${next.height.toLocaleString()} px`;
  $('artwork').setAttribute('aria-label', next.tile_species ? `${displayName(next.species)} mosaic composed of ${displayName(next.tile_species)} tiles, depth ${trail.length - 1}` : `${displayName(next.species)} generated image, base evolution`);
  ui['tile-select'].replaceChildren(new Option('Select a tile', ''));
  for (const tile of next.tiles || []) ui['tile-select'].add(new Option(`Row ${tile.row + 1}, column ${tile.col + 1}${childNode(manifest.nodes, next, tile) ? ' · expandable' : ''}`, `${tile.row}:${tile.col}`));
  viewer.open(next, manifestURL);
}
function selectTile(tile) {
  selectedTile = tile; const child = node && manifest ? childNode(manifest.nodes, node, tile) : null;
  ui['enter-tile'].disabled = !child; ui['tile-select'].value = tile ? `${tile.row}:${tile.col}` : '';
  ui['tile-heading'].textContent = tile ? `${displayName(node.tile_species)} · tile ${tile.row + 1}, ${tile.col + 1}` : 'A mosaic at every scale';
  ui['tile-description'].textContent = child ? `This tile contains a ${displayName(child.species)} mosaic made of ${displayName(child.tile_species)}. Enter to explore, or double-click the highlighted tile.` : tile ? 'This is a generated tile at the end of this path. Double-click to fit this tile and inspect its details.' : node && !node.tile_species ? 'This Pokémon is at the base of its evolution path. There are no earlier-evolution tiles to explore.' : 'Double-click a tile to enter its mosaic or fit its picture. Double-click the background to fit the whole mosaic.';
}
function enterTile(tile = selectedTile) { const child = manifest && node ? childNode(manifest.nodes, node, tile) : null; if (child) openNode(child.id); }
function goParent() { if (node?.parent_id) openNode(node.parent_id); }
function toggleCatalog(open) { $('catalog-panel').classList.toggle('is-open', open); $('open-catalog').setAttribute('aria-expanded', String(open)); if (open) ui['species-search'].focus(); }

ui['species-search'].addEventListener('input', () => catalog && renderCatalog());
ui['available-only'].addEventListener('change', () => catalog && renderCatalog());
for (const button of document.querySelectorAll('[data-method]')) button.addEventListener('click', () => { if (!species || method === button.dataset.method) return; method = button.dataset.method; renderContext(); loadGallery(); });
ui['zoom-in'].addEventListener('click', () => viewer.zoom(1.5)); ui['zoom-out'].addEventListener('click', () => viewer.zoom(1 / 1.5)); ui['fit-view'].addEventListener('click', () => viewer.fit());
ui['parent-node'].addEventListener('click', goParent); ui['enter-tile'].addEventListener('click', () => enterTile());
ui['tile-select'].addEventListener('change', event => viewer.select(node?.tiles?.find(tile => `${tile.row}:${tile.col}` === event.target.value) || null));
$('show-overlay').addEventListener('change', event => viewer.setOverlay(event.target.checked));
ui['retry-load'].addEventListener('click', () => retryAction?.());
$('open-catalog').addEventListener('click', () => toggleCatalog(!$('catalog-panel').classList.contains('is-open'))); $('close-catalog').addEventListener('click', () => { toggleCatalog(false); $('open-catalog').focus(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape' && $('catalog-panel').classList.contains('is-open')) { toggleCatalog(false); $('open-catalog').focus(); } });
for (const [buttonId, panelId] of [['about-toggle', 'about-methods'], ['keyboard-toggle', 'keyboard-help']]) $(buttonId).addEventListener('click', () => { const open = $(panelId).hidden; $(panelId).hidden = !open; $(buttonId).setAttribute('aria-expanded', String(open)); });
async function loadCatalog() {
  showState('loading', 'Loading the collection', 'Reading the local Pokédex and its generated gallery.');
  try {
    const data = await fetchJSON(catalogURL);
    if (data.schema_version !== 1 || !Array.isArray(data.species)) throw new Error('This catalog uses an unsupported format.');
    catalog = data; catalog.gallery ||= [];
    ui['gallery-count'].textContent = `${catalog.species.length} species · ${catalog.gallery.length} generated mosaics`;
    const initial = catalog.species.find(entry => entry.name === 'charizard' && galleries(entry.name).length) || catalog.species.find(entry => galleries(entry.name).length) || catalog.species[0];
    if (initial) chooseSpecies(initial);
    else { renderCatalog(); showState('empty', 'The collection is empty', 'No species metadata has been exported yet.'); }
  } catch (error) {
    showState('error', 'The collection could not be loaded', `${error.message} Serve this site over HTTP with its exported data directory.`, loadCatalog);
    ui['species-list'].replaceChildren(); ui['catalog-count'].textContent = 'Catalog unavailable';
  }
}
loadCatalog();

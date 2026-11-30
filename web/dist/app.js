import { MosaicViewer, LatestRequest, ancestry, childNode, inflateResponse, linkedZoomTile, validateManifest } from './viewer.js?v=9';

const $ = id => document.getElementById(id);
const catalogURL = new URL('data/catalog.json', document.baseURI);
const profilesURL = new URL('dex/profiles.json', catalogURL);
const catalogDialog = $('catalog-panel');
const dockedIndex = window.matchMedia('(min-width: 1180px) and (min-height: 570px)');
const stage = $('artwork-stage');
const ambientStyle = $('atlas-ambient').style;
const autoZoom = $('auto-zoom');
const showOverlay = $('show-overlay');
const selection = new LatestRequest();
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const mosaicMethod = 'photoquilt';
const kantoSpeciesCount = 151;

let catalog, species, activeGallery, manifest, manifestURL, node, activeController, retryAction;
let repeatLink, turn = 0;
let catalogReturnFocus;
let profiles = {}, speciesByName = new Map(), generatedNames = new Set(), evolutionLines = new Map();

const titleCase = name => String(name || '').replace(/(^|[-\s])\w/g, c => c.toUpperCase()).replaceAll('-', ' ');
const displayName = name => speciesByName.get(name)?.display_name || titleCase(name);
const dexNumber = entry => String(entry.id).padStart(3, '0');

function galleryFor(name) {
  return catalog?.gallery.find(entry => entry.species === name);
}

function recordView(name) {
  const direct = galleryFor(name);
  if (direct) return { gallery: direct };
  const binding = catalog?.generated_views?.[name]?.[mosaicMethod];
  const gallery = binding && galleryFor(binding.root_species);
  return gallery ? { gallery, binding } : null;
}

function showState(state, title, description, retry = null) {
  $('viewer-state').hidden = state === 'ready';
  $('viewer-state').dataset.state = state;
  $('state-title').textContent = title;
  $('state-description').textContent = description;
  $('retry-load').hidden = !retry;
  retryAction = retry;
}

function setControls(ready) {
  for (const id of ['zoom-in', 'zoom-out', 'fit-view']) $(id).disabled = !ready;
  $('parent-node').disabled = !ready || !parentLink();
  $('child-node').disabled = !ready || !childLink(linkedZoomTile(node, viewer.selected));
}

function resetAmbientReveal() {
  ambientStyle.removeProperty('--next-scene-image');
  ambientStyle.removeProperty('--scene-reveal');
}

function updateAmbient(preview, revealing = false) {
  resetAmbientReveal();
  if (!preview) {
    ambientStyle.removeProperty('--scene-image');
    return;
  }
  const url = new URL(preview, manifestURL).href;
  ambientStyle.setProperty(revealing ? '--next-scene-image' : '--scene-image', `url(${JSON.stringify(url)})`);
}

const viewer = new MosaicViewer($('artwork'), {
  onState(state, error, revealing) {
    setControls(state === 'ready');
    updateAmbient(state === 'ready' ? node?.preview : undefined, revealing);
    if (state === 'ready') showState('ready', '', '');
    else if (state === 'loading') showState('loading', 'Opening image', 'Loading the generated specimen.');
    else showState('error', 'Image unavailable', error?.message || 'The image could not be loaded.', () => node && openNode(node.id, turn));
  },
  onEnter: enterTile,
  onBack: goParent,
  onZoomNavigate: zoomNavigation,
  onZoomTransition(progress) {
    const image = ambientStyle.getPropertyValue('--next-scene-image');
    if (!image) return;
    if (progress < 1) {
      ambientStyle.setProperty('--scene-reveal', String(progress));
      return;
    }
    ambientStyle.setProperty('--scene-image', image);
    resetAmbientReveal();
  },
  onZoomNavigationError: () => { $('detail-status').textContent = 'The linked image could not be loaded.'; },
  onZoom(scale) {
    $('zoom-level').textContent = `${Math.round(scale * 100)}%`;
    const fitted = String(viewer.fitted);
    if (stage.dataset.fitted !== fitted) stage.dataset.fitted = fitted;
  },
  onDetailError: () => { $('detail-status').textContent = 'Some tiles could not be loaded. The preview is still available.'; }
});

function resetScene() {
  viewer.clear();
  updateAmbient();
  delete stage.dataset.fitted;
  activeGallery = manifest = manifestURL = node = null;
  repeatLink = null;
  turn = 0;
  setControls(false);
  $('breadcrumbs').replaceChildren(document.createTextNode('Pokédex'));
  $('depth-label').textContent = 'ROOT VIEW';
  for (const id of ['node-summary', 'image-dimensions', 'detail-status']) $(id).textContent = '';
  $('zoom-level').textContent = '—';
}

function portraitURL(entry) {
  const art = profiles[entry.id]?.art;
  return art ? new URL(art, profilesURL).href : null;
}

function portrait(entry) {
  const url = portraitURL(entry);
  if (!url) return null;
  const image = document.createElement('img');
  image.src = url;
  image.alt = '';
  image.loading = 'lazy';
  image.decoding = 'async';
  return image;
}

function catalogButton(entry) {
  const name = displayName(entry.name);
  const available = generatedNames.has(entry.name);
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'species-button';
  button.dataset.species = entry.name;
  button.disabled = !available;
  button.setAttribute('aria-current', String(entry.name === species?.name));
  button.setAttribute('aria-label', `${name}, number ${entry.id}, ${available ? 'generated images available' : 'not generated'}`);

  const thumbnail = document.createElement('span');
  thumbnail.className = 'species-thumb';
  thumbnail.dataset.type = entry.types?.[0] ?? '';
  const image = portrait(entry);
  if (image) thumbnail.append(image);
  else {
    const symbol = document.createElement('span');
    symbol.className = 'dex-mark species-thumb-fallback';
    symbol.setAttribute('aria-hidden', 'true');
    thumbnail.append(symbol);
  }

  const label = document.createElement('span');
  label.className = 'species-body';
  const number = document.createElement('span');
  number.className = 'species-id';
  number.textContent = `No. ${dexNumber(entry)}`;
  const title = document.createElement('span');
  title.className = 'species-name';
  title.textContent = name;
  label.append(number, title);
  const status = document.createElement('span');
  status.className = 'species-availability';
  status.textContent = available ? 'Generated' : 'Not generated';
  button.append(thumbnail, label, status);
  button.addEventListener('click', () => chooseSpecies(entry));
  return button;
}

function renderCatalog() {
  const query = $('species-search').value.trim().toLowerCase().replace(/^(?:#|no\.?\s*)/, '');
  const entries = catalog.species.filter(entry =>
    (!$('available-only').checked || generatedNames.has(entry.name))
    && (!query || entry.name.toLowerCase().includes(query) || displayName(entry.name).toLowerCase().includes(query) || dexNumber(entry).includes(query))
  );
  entries.sort((a, b) => Number(generatedNames.has(b.name)) - Number(generatedNames.has(a.name)) || a.id - b.id);
  const list = $('species-list');
  const focused = document.activeElement?.dataset.species;
  const scroll = list.scrollTop;
  const fragment = document.createDocumentFragment();
  for (const entry of entries) fragment.append(catalogButton(entry));
  if (!entries.length) {
    const message = document.createElement('p');
    message.className = 'list-message';
    message.textContent = 'No entries match. Try a name or Pokédex number.';
    fragment.append(message);
  }
  list.replaceChildren(fragment);
  list.scrollTop = scroll;
  if (focused) Array.from(list.children).find(button => button.dataset.species === focused)?.focus({ preventScroll: true });
  $('catalog-count').textContent = `${entries.length} ${entries.length === 1 ? 'entry' : 'entries'}`;
}

function indexEvolutionLines(entries) {
  const children = new Map();
  for (const entry of entries) {
    if (!speciesByName.has(entry.predecessor)) continue;
    if (!children.has(entry.predecessor)) children.set(entry.predecessor, []);
    children.get(entry.predecessor).push(entry);
  }

  const lines = new Map();
  function visit(entry, earlier, family) {
    const path = [...earlier, entry];
    lines.set(entry.name, family);
    const next = children.get(entry.name);
    if (next) for (const child of next) visit(child, path, family);
    else family.push(path);
  }
  for (const entry of entries) {
    if (!speciesByName.has(entry.predecessor)) visit(entry, [], []);
  }
  return lines;
}

function renderEvolution() {
  const paths = evolutionLines.get(species.name) ?? [[species]];
  $('evolution-path').replaceChildren(...paths.map(path => {
    const row = document.createElement('div');
    row.className = 'evolution-branch';
    if (paths.length > 1) {
      row.setAttribute('role', 'group');
      row.setAttribute('aria-label', `${displayName(path.at(-1).name)} branch`);
    }
    for (const [index, entry] of path.entries()) {
      const { name } = entry;
      if (index) {
        const divider = document.createElement('span');
        divider.className = 'evolution-separator';
        divider.setAttribute('aria-hidden', 'true');
        row.append(divider);
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.evolutionSpecies = name;
      button.disabled = !generatedNames.has(name);
      if (button.disabled) button.setAttribute('aria-label', `${displayName(name)}, not generated`);
      const image = portrait(entry);
      if (image) button.append(image);
      button.append(document.createTextNode(displayName(name)));
      if (name === species.name) {
        button.classList.add('active-evolution');
        button.setAttribute('aria-current', 'true');
      }
      button.addEventListener('click', () => chooseSpecies(entry));
      row.append(button);
    }
    return row;
  }));
}

function renderContext() {
  const name = displayName(species.name);
  const profile = profiles[species.id];
  $('species-title').textContent = name;
  $('species-number').textContent = `No. ${dexNumber(species)}`;
  $('species-genus').textContent = profile?.genus ?? '';
  document.title = `${name} · Pokédex Evolution Atlas`;
  document.body.dataset.sceneType = species.types?.[0] ?? '';
  const image = $('specimen-portrait');
  const art = portraitURL(species);
  image.hidden = !art;
  if (art) image.src = art;
  else image.removeAttribute('src');

  $('species-types').replaceChildren(...(species.types ?? []).map(type => {
    const pill = document.createElement('span');
    pill.className = 'type-badge';
    pill.dataset.type = type;
    pill.textContent = type;
    return pill;
  }));

  const height = profile?.height_dm, weight = profile?.weight_hg;
  $('species-stats').hidden = !Number.isFinite(height) && !Number.isFinite(weight);
  $('height-stat').hidden = !Number.isFinite(height);
  $('weight-stat').hidden = !Number.isFinite(weight);
  $('species-height').textContent = Number.isFinite(height) ? `${numberFormat.format(height / 10)} m` : '';
  $('species-weight').textContent = Number.isFinite(weight) ? `${numberFormat.format(weight / 10)} kg` : '';

  renderEvolution();
}

function chooseSpecies(entry) {
  if (!generatedNames.has(entry.name)) return;
  species = entry;
  renderContext();
  renderCatalog();
  if (catalogDialog.matches(':modal')) {
    catalogReturnFocus = $('artwork');
    catalogDialog.close();
  } else if (catalogDialog.contains(document.activeElement)) {
    $('artwork').focus({ preventScroll: true });
  }
  loadGallery();
}

async function fetchJSON(url, signal, encoding) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`File unavailable (HTTP ${response.status}).`);
  return (encoding === 'gzip' ? inflateResponse(response) : response).json();
}

function bindSpecimenSample(data, name, binding) {
  const parent = data.nodes[binding.node_id];
  const tile = parent?.tiles.find(cell => cell.row === binding.tile[0] && cell.col === binding.tile[1]);
  if (!tile?.image || tile.child_id || parent.tile_species !== name) {
    throw new Error('This generated image has an invalid parent tile.');
  }
  const id = `sample-${name}`;
  const width = parent.width / parent.grid, height = parent.height / parent.grid;
  data.nodes[id] = {
    id, species: name, parent_id: parent.id, parent_tile: binding.tile,
    width, height, grid: 1, preview: new URL(binding.sample, catalogURL).href, tiles: []
  };
  tile.child_id = id;
}

function bindRepeat(data) {
  const link = data.repeat;
  if (!link) return null;
  const origin = data.nodes[link.from_node];
  const target = data.nodes[data.root_id];
  const cell = origin?.tiles.find(tile => tile.row === link.tile?.[0] && tile.col === link.tile?.[1]);
  const path = origin && ancestry(data.nodes, origin.id);
  if (link.to_node !== target.id || !path || path.length < 2
      || origin.tile_species !== target.species || !cell?.image || cell.child_id) {
    throw new Error('This mosaic has an invalid repeat link.');
  }
  // The packed manifest remains a tree. A visit to this edge advances the turn.
  cell.child_id = target.id;
  return { origin, target, cell, depth: path.length };
}

async function loadGallery() {
  activeController?.abort();
  activeController = new AbortController();
  const token = selection.begin();
  resetScene();
  const view = recordView(species.name);
  if (!view) {
    showState('empty', 'Species record', `A generated image is unavailable for ${displayName(species.name)}. Its type and evolution details are still available.`);
    return;
  }
  const { gallery, binding } = view;
  showState('loading', 'Opening image', 'Loading the generated specimen.');
  try {
    const url = new URL(gallery.manifest, catalogURL);
    const data = await fetchJSON(url, activeController.signal, gallery.manifest_encoding);
    if (!selection.isCurrent(token)) return;
    validateManifest(data, gallery.species, mosaicMethod);
    if (Object.values(data.nodes).some(item => !speciesByName.has(item.species)
      || (item.tile_species && !speciesByName.has(item.tile_species)))) {
      throw new Error('This mosaic contains a Pokémon outside the Kanto index.');
    }
    for (const [name, views] of Object.entries(catalog.generated_views ?? {})) {
      const sample = views[mosaicMethod];
      if (speciesByName.has(name) && sample?.sample && sample.root_species === gallery.species) {
        bindSpecimenSample(data, name, sample);
      }
    }
    const id = binding?.sample ? `sample-${species.name}` : binding?.node_id ?? data.root_id;
    if (data.nodes[id]?.species !== species.name) throw new Error('The image record does not match this species.');
    repeatLink = bindRepeat(data);
    activeGallery = gallery;
    manifest = data;
    manifestURL = url;
    openNode(id);
  } catch (error) {
    if (!selection.isCurrent(token) || error.name === 'AbortError') return;
    showState('error', 'Image unavailable', error.message, loadGallery);
  }
}

function renderNode(id, nextTurn = 0) {
  const next = manifest?.nodes[id];
  if (!next) return;
  let trail;
  try { trail = ancestry(manifest.nodes, id); }
  catch (error) {
    viewer.clear();
    setControls(false);
    showState('error', 'The evolution path could not be opened', error.message);
    return;
  }
  const record = speciesByName.get(next.species);
  if (record && record !== species) {
    species = record;
    renderContext();
    renderCatalog();
  }
  node = next;
  turn = nextTurn;
  $('detail-status').textContent = '';
  const fragment = document.createDocumentFragment();
  const depth = trail.length - 1 + turn * (repeatLink?.depth ?? 0);
  const visibleTrail = trail.map(ancestor => ({ ancestor, step: turn }));
  if (repeatLink && turn !== 0) visibleTrail.unshift({ ancestor: repeatLink.origin, step: turn - 1 });
  for (const [index, { ancestor, step }] of visibleTrail.entries()) {
    if (index) {
      const divider = document.createElement('span');
      divider.className = 'crumb-divider';
      divider.setAttribute('aria-hidden', 'true');
      divider.textContent = '/';
      fragment.append(divider);
    }
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = displayName(ancestor.species);
    if (ancestor.id === id && step === turn) button.setAttribute('aria-current', 'location');
    button.addEventListener('click', () => openNode(ancestor.id, step));
    fragment.append(button);
  }
  const breadcrumbs = $('breadcrumbs');
  breadcrumbs.replaceChildren(fragment);
  breadcrumbs.scrollLeft = breadcrumbs.scrollWidth;
  $('depth-label').textContent = depth === 0 ? 'ROOT VIEW' : `DEPTH ${depth}`;
  const children = next.tiles.filter(tile => childLink(tile)).length;
  $('node-summary').textContent = next.tile_species
    ? `${next.tiles.length} ${displayName(next.tile_species)} tiles · ${children} expandable`
    : 'Generated tile image';
  $('image-dimensions').textContent = `${next.width.toLocaleString()} × ${next.height.toLocaleString()} px`;
  $('artwork').setAttribute('aria-label', next.tile_species
    ? `${displayName(next.species)} mosaic composed of ${displayName(next.tile_species)} tiles, depth ${depth}`
    : `Generated ${displayName(next.species)} tile image`);
  return next;
}

function openNode(id, nextTurn = 0) {
  const next = renderNode(id, nextTurn);
  if (next) viewer.open(next, manifestURL, activeGallery.tile_pack_size, manifest.nodes);
}

function childLink(tile) {
  if (!node || !tile) return null;
  if (repeatLink?.origin === node && repeatLink.cell === tile) {
    return { node: repeatLink.target, tile, turn: turn + 1 };
  }
  const child = childNode(manifest.nodes, node, tile);
  return child ? { node: child, tile, turn } : null;
}

function parentLink(allowRootRepeat = false) {
  if (!node) return null;
  if (repeatLink && node === repeatLink.target && (allowRootRepeat || turn !== 0)) {
    return { node: repeatLink.origin, tile: repeatLink.cell, turn: turn - 1 };
  }
  const parent = manifest.nodes[node.parent_id];
  const cell = parent?.tiles.find(tile => tile.child_id === node.id);
  return cell ? { node: parent, tile: cell, turn } : null;
}

function zoomNavigation(direction, tile) {
  const destination = direction === 'out' ? parentLink(true) : childLink(tile);
  return destination ? { ...destination, commit: () => renderNode(destination.node.id, destination.turn) } : null;
}

function enterTile(tile) {
  const child = childLink(tile);
  if (child) openNode(child.node.id, child.turn);
}

function goParent() {
  const parent = parentLink();
  if (parent) openNode(parent.node.id, parent.turn);
}

function syncIndexDock() {
  const trigger = $('open-catalog');
  const modal = catalogDialog.matches(':modal');
  if (dockedIndex.matches) {
    const focused = document.activeElement;
    if (modal) catalogDialog.close();
    if (!catalogDialog.open) {
      catalogDialog.show();
      if (focused === document.body) document.activeElement.blur();
      else focused?.focus({ preventScroll: true });
    }
    catalogReturnFocus = null;
  } else if (catalogDialog.open && !modal) {
    catalogReturnFocus = catalogDialog.contains(document.activeElement) ? trigger : null;
    catalogDialog.close();
  }
  trigger.setAttribute('aria-expanded', String(catalogDialog.open));
  trigger.setAttribute('aria-label', dockedIndex.matches ? 'Search Kanto index' : 'Open Kanto index');
}

function openCatalog(returnFocus = document.activeElement) {
  if (dockedIndex.matches) syncIndexDock();
  else if (!catalogDialog.open) {
    catalogReturnFocus = returnFocus === document.body ? $('open-catalog') : returnFocus;
    catalogDialog.showModal();
    $('open-catalog').setAttribute('aria-expanded', 'true');
  }
  $('species-search').focus();
}

function syncFullscreenControl() {
  const active = document.fullscreenElement === document.documentElement;
  $('focus-view').hidden = !document.fullscreenEnabled;
  $('focus-view').setAttribute('aria-pressed', String(active));
  $('focus-view-label').textContent = active ? 'Exit full screen' : 'Full screen';
}

function syncAutoZoom() {
  viewer.setAutoZoom(autoZoom.checked);
  $('canvas-help').textContent = autoZoom.checked
    ? 'Zoom in anywhere to enter the next mosaic · Zoom out to go back'
    : 'Zoom into a nested tile to enter · Zoom out to return';
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    $('detail-status').textContent = 'Full screen is unavailable in this browser.';
  }
}

$('species-search').addEventListener('input', () => {
  $('species-list').scrollTop = 0;
  if (catalog) renderCatalog();
});
$('available-only').addEventListener('change', () => {
  $('species-list').scrollTop = 0;
  if (catalog) renderCatalog();
});

$('zoom-in').addEventListener('click', () => viewer.zoom(1.5));
$('zoom-out').addEventListener('click', () => viewer.zoom(1 / 1.5));
$('fit-view').addEventListener('click', () => viewer.fit());
$('parent-node').addEventListener('click', goParent);
$('child-node').addEventListener('click', () => enterTile(linkedZoomTile(node, viewer.selected)));
showOverlay.addEventListener('change', () => viewer.setOverlay(showOverlay.checked));
autoZoom.addEventListener('change', syncAutoZoom);
$('retry-load').addEventListener('click', () => retryAction?.());
$('open-catalog').addEventListener('click', event => openCatalog(event.currentTarget));
$('close-catalog').addEventListener('click', () => catalogDialog.close());
dockedIndex.addEventListener('change', syncIndexDock);
catalogDialog.addEventListener('click', event => {
  if (event.target === catalogDialog && catalogDialog.matches(':modal')) catalogDialog.close();
});
catalogDialog.addEventListener('close', () => {
  if (catalogDialog.open) return;
  $('open-catalog').setAttribute('aria-expanded', 'false');
  const previous = catalogReturnFocus;
  catalogReturnFocus = null;
  if (!previous) return;
  const target = previous.isConnected && previous.getClientRects().length ? previous : $('open-catalog');
  target.focus({ preventScroll: true });
});
$('focus-view').addEventListener('click', toggleFullscreen);
document.addEventListener('fullscreenchange', syncFullscreenControl);
document.addEventListener('keydown', event => {
  if (event.defaultPrevented || catalogDialog.matches(':modal')) return;
  if (event.key !== '/' || event.altKey || event.ctrlKey || event.metaKey
    || event.target?.closest?.('input, textarea, select, [contenteditable], [role="textbox"]')) return;
  event.preventDefault();
  openCatalog();
});

async function loadCatalog() {
  showState('loading', 'Opening Pokédex', 'Loading species and mosaics.');
  try {
    const [data, extra] = await Promise.all([fetchJSON(catalogURL), fetchJSON(profilesURL).catch(() => ({}))]);
    if (data.schema_version !== 1 || !Array.isArray(data.species)) throw new Error('This catalog uses an unsupported format.');
    const kanto = data.species.filter(entry => Number.isInteger(entry.id) && entry.id >= 1 && entry.id <= kantoSpeciesCount);
    profiles = extra;
    speciesByName = new Map(kanto.map(entry => [entry.name, entry]));
    evolutionLines = indexEvolutionLines(kanto);
    const gallery = (data.gallery ?? []).filter(entry => entry.method === mosaicMethod && speciesByName.has(entry.species));
    catalog = { ...data, species: kanto, gallery };
    generatedNames = new Set(kanto
      .filter(entry => recordView(entry.name))
      .map(entry => entry.name));
    $('gallery-count').textContent = `${generatedNames.size} generated · ${catalog.species.length} indexed`;
    const charizard = speciesByName.get('charizard');
    const initial = charizard && generatedNames.has(charizard.name) ? charizard
      : kanto.find(entry => generatedNames.has(entry.name));
    if (initial) chooseSpecies(initial);
    else {
      renderCatalog();
      showState('empty', 'No generated images', 'The Kanto index lists species and their generation status.');
    }
  } catch (error) {
    showState('error', 'Pokédex unavailable', error.message, loadCatalog);
    $('species-list').replaceChildren();
    $('catalog-count').textContent = 'Index unavailable';
  }
}

syncIndexDock();
syncFullscreenControl();
viewer.setOverlay(showOverlay.checked);
syncAutoZoom();
loadCatalog();

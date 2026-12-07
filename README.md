<p align="center">
  <a href="https://pokemon-evolution-atlas.hugeson0235.chatgpt.site/?dex=pokemon"><img src="docs/demo/pokedex-logo.png" width="46%" alt="Open Pokédex"></a>
  &nbsp;
  <a href="https://pokemon-evolution-atlas.hugeson0235.chatgpt.site/?dex=marvel"><img src="docs/demo/marvedex-logo.png" width="46%" alt="Open Marvédex"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/demo/pokedex.webp">
    <img src="docs/demo/pokedex.gif" width="46%" alt="Pokédex zooms out through Bulbasaur, Ivysaur, and Venusaur">
  </picture>
  &nbsp;
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/demo/marvedex.webp">
    <img src="docs/demo/marvedex.gif" width="46%" alt="Marvédex zooms out through all five hero mosaics">
  </picture>
</p>

Zoom into a linked tile to discover another full mosaic inside it.

**Pokédex** covers 126 Generation I Pokémon through recursive 16×16 PhotoQuilt mosaics, with a bonus MissingNo. entry. Explore Charizard from afar, then zoom into a linked Charmeleon tile to see the Charmander images that make it up.

**Marvédex** links five hero mosaics in a loop through Spider-Man, Iron Man, Captain America, Hulk, and Thor.

<p align="center">
  <a href="#controls">Controls</a> ·
  <a href="#run-locally">Run locally</a> ·
  <a href="#project-notes">Project notes</a>
</p>

## Controls

- Scroll or pinch to zoom, drag to pan, and use **Fit** to see the whole mosaic.
- Open a linked tile or use **Parent** and **Child** to move between levels.
- Use **Auto play** to zoom out continuously. Adjust **Speed** to set the pace.

## Run locally

The viewer is static. Place an exported gallery at `web/dist/data`, then serve `web/dist` over HTTP.

```sh
python3 -m http.server 3000 --directory web/dist
```

Open `http://localhost:3000`. The source checkout includes the viewer, tests, and generation code. Gallery packs and model checkpoints are separate artifacts.

Run the viewer tests with `node --test web/tests/*.test.mjs`.

## Project notes

- [Presentation video and narration](https://github.com/hugeson0235/creative_gen/tree/presentation-2026)
- [Training, generation, and reproduction](docs/REPRODUCTION.md)
- [Nested mosaic experiments and evaluation](docs/RESULTS-v4.md)
- [Papers, datasets, and artwork sources](CITATIONS.md)

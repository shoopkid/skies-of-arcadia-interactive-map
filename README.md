# Skies of Arcadia Interactive Map

An interactive 3D overworld atlas for *Skies of Arcadia* & *Skies of Arcadia Legends*, built with Three.js.

## Features

- **Full 3D Overworld**: Explore all 42 world map tiles, the 6 Moons, Sky Rifts, Dark Rift, and drifting cloud layers in a North-Up 3D camera.
- **Interactive Categories & Filters**: Browse and search Locations & Ports, Discoveries (static & wandering, numbered by Journal order), Giant Monsters, Boss & Bounty Battles, Enemy Fleets, Merchant & NPC Ships, and Sky Fish Locations.
- **Sky Altitude & Game Version Filters**: Filter by Upper / Mid / Lower Sky and between Dreamcast/GameCube and *Skies of Arcadia Legends* exclusives.
- **Exact Patrol Routes**: Click any wandering discovery, enemy fleet, boss, or NPC ship to preview its exact 3D waypoint patrol loop.
- **Dynamic Story World Changes**: Toggle per-landmark story states (Pirate Isle, The Vortex / Dangral Island / Soltis Risen, Grand Fortress, Nasrad, Valua, Maw of Tartas, Crescent Isle) or use the one-click **Endgame** preset to raise Soltis, clear the Sky Rifts (leaving the Dark Rift intact), and spawn the 7 allied ships circling Soltis.
- **Shareable Deep Links**: Copy a direct `?pin=...` link for any marker on the map.

## How It Was Built

This map is built directly from the original overworld data inside the *Skies of Arcadia Legends* (GameCube) ISO using the Python extraction and conversion pipeline in `tools/`:

1. **ISO Extraction**: The overworld is divided into a 6×7 grid of `.mld` map tiles (`fiel00a`–`fiel56a`), plus story-state variant tiles (such as bombarded Pirate Isle, ruined Valua, and risen Soltis), shared entity files (`a099aa.mld` and `a099a.mld`), and the 3D region lookup table (`field/wmaparea.BIN`).
2. **Ninja Chunk (`NJCM`) & Texture (`GVRT`) Conversion**: Each `.mld` file stores Big-Endian Sega Ninja Chunk 3D meshes (`NJCM`), texture lists (`NJTL`), and GameCube `GVRT` textures (including `CMPR` / DXT1 and paletted formats). Custom Python converters decode the geometry and textures into glTF Binary (`.glb`) files and re-encode textures as WebP (`EXT_texture_webp`) to keep the full 3D world fast and lightweight for the browser (~26 MB total).
3. **Reading Object Tables & Patrol Waypoints**: Rather than placing pins by hand, every marker position, altitude, and movement route is parsed directly from each `.mld` file's object table and embedded script/parameter blocks:
   - **Ship & Wandering Discovery Routes**: Patrol paths and travel directions for enemy fleets, giant monsters, merchant/NPC ships (`fldManshipF` / `fldManshipE`), and wandering discoveries (`fldManshipD` in `a099aa.mld`) are extracted straight from their in-game 3D waypoint tables and rendered as directional loops.
   - **Hidden Discoveries**: Static discoveries (`fldHakken`) that are normally invisible until discovered in-game are flagged with `NJD_EVAL_HIDE` in their model hierarchy; ignoring that flag during export reveals their true 3D models on the map.
   - **Dynamic World Layers**: Regular Sky Rift clouds (`fldStorm1`), Sky Fish schools (`fldFish1` / `fldFish2`), and the 7 allied ships circling Soltis (`fldGeneral`) are split into dedicated `.glb` layers so they can toggle cleanly with story states (e.g., clearing Sky Rifts and spawning the Soltis fleet when Soltis rises while keeping the Dark Rift intact).
   - **Moons & Region Territories**: The 6 Moons are placed at their exact `fldMoon2` coordinates from `a099a.mld`, and the region territory overlay is generated from the 3-altitude grid in `field/wmaparea.BIN`.

## Running Locally

```bash
python server.py
```

Then open **http://localhost:8770** in your browser.

## Deployment (GitHub Pages)

The static site lives in `web/` and includes a GitHub Actions workflow (`.github/workflows/pages.yml`) to deploy automatically to GitHub Pages on push to `main`.

# Skies of Arcadia Interactive Map

An interactive 3D overworld atlas for *Skies of Arcadia* & *Skies of Arcadia Legends*, built with Three.js.

## Features

- **Full 3D Overworld**: Explore all 42 world map tiles, the 6 Moons, Sky Rifts, Dark Rift, and drifting cloud layers in a North-Up 3D camera.
- **Interactive Categories & Filters**: Browse and search Locations & Ports, Discoveries (static & wandering, numbered by Journal order), Giant Monsters, Boss & Bounty Battles, Enemy Fleets, Merchant & NPC Ships, and Sky Fish Locations.
- **Sky Altitude & Game Version Filters**: Filter by Upper / Mid / Lower Sky and between Dreamcast/GameCube and *Skies of Arcadia Legends* exclusives.
- **Exact Patrol Routes**: Click any wandering discovery, enemy fleet, boss, or NPC ship to preview its exact 3D waypoint patrol loop.
- **Dynamic Story World Changes**: Toggle per-landmark story states (Pirate Isle, The Vortex / Dangral Island / Soltis Risen, Grand Fortress, Nasrad, Valua, Maw of Tartas, Crescent Isle) or use the one-click **Endgame** preset to raise Soltis, clear the Sky Rifts (leaving the Dark Rift intact), and spawn the 7 allied ships circling Soltis.
- **Shareable Deep Links**: Copy a direct `?pin=...` link for any marker on the map.

## Running Locally

```bash
python server.py
```

Then open **http://localhost:8770** in your browser.

## Deployment (GitHub Pages)

The static site lives in `web/` and includes a GitHub Actions workflow (`.github/workflows/pages.yml`) to deploy automatically to GitHub Pages on push to `main`.

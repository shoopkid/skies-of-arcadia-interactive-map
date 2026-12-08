import json
import os
import struct
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from batch_convert import RAW_MLD_DIR, GLB_DIR, DATA_DIR, export_glb
from export_hidden_discoveries import extract_discovery_meshes_from_mld

t0 = time.time()
with open(os.path.join(PROJECT_DIR, "tile_manifest.json"), encoding="utf-8") as f:
    base_tiles = json.load(f)["base_tiles"]

# 1. Export separate GLB layers for Enemy Ships/Monsters, NPC Ships, and Sky Fish
enemy_b, enemy_t = {}, {}
npc_b, npc_t = {}, {}
fish_b, fish_t = {}, {}
enemy_cnt = npc_cnt = fish_cnt = 0

for stem in base_tiles:
    p = os.path.join(RAW_MLD_DIR, stem + ".mld")
    enemy_cnt += extract_discovery_meshes_from_mld(p, {"fldManshipE"}, enemy_b, enemy_t)
    npc_cnt += extract_discovery_meshes_from_mld(p, {"fldManshipF"}, npc_b, npc_t)
    fish_cnt += extract_discovery_meshes_from_mld(p, {"fldFish1", "fldFish2"}, fish_b, fish_t)

# Also add the 2 fldManshipA NPC ships from a099aa.mld into ships_npc.glb
a099aa_p = os.path.join(RAW_MLD_DIR, "a099aa.mld")
npc_cnt += extract_discovery_meshes_from_mld(a099aa_p, {"fldManshipA"}, npc_b, npc_t)

etris, etex, esz, _ = export_glb(enemy_b, enemy_t, os.path.join(GLB_DIR, "ships_enemy.glb"))
print(f"ships_enemy.glb: {enemy_cnt} models, {etris:,} tris, {etex} tex, {esz/1024:.1f} KB")

ntris, ntex, nsz, _ = export_glb(npc_b, npc_t, os.path.join(GLB_DIR, "ships_npc.glb"))
print(f"ships_npc.glb:   {npc_cnt} models, {ntris:,} tris, {ntex} tex, {nsz/1024:.1f} KB")

ftris, ftex, fsz, _ = export_glb(fish_b, fish_t, os.path.join(GLB_DIR, "sky_fish.glb"))
print(f"sky_fish.glb:    {fish_cnt} models, {ftris:,} tris, {ftex} tex, {fsz/1024:.1f} KB")

# 2. Re-export a099aa.glb with ONLY wandering discoveries (fldManshipD + fldHakken2)
wand_b, wand_t = {}, {}
wcnt = extract_discovery_meshes_from_mld(a099aa_p, {"fldManshipD", "fldHakken2"}, wand_b, wand_t)
wtris, wtex, wsz, _ = export_glb(wand_b, wand_t, os.path.join(GLB_DIR, "a099aa.glb"))
print(f"a099aa.glb:      {wcnt} wandering models, {wtris:,} tris, {wtex} tex, {wsz/1024:.1f} KB")

# 3. Extract ship markers + patrol paths and merge into markers.json & wandering_paths.json
ship_markers = []
ship_paths = {}

for stem in base_tiles + ["a099aa"]:
    p = os.path.join(RAW_MLD_DIR, stem + ".mld")
    with open(p, "rb") as f:
        data = f.read()
    if len(data) < 24 or data[20:24] != b"NMLD":
        continue
    obj_total, obj_tbl_ptr, obj_tbl_eof, _, _ = struct.unpack(">5I", data[:20])
    if not obj_total:
        continue
    obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total
    for i in range(obj_total):
        off = obj_tbl_ptr + i * obj_size
        ints = struct.unpack(">9I", data[off : off + 36])
        obj_id = ints[1]
        nm = data[off + 36 : off + 68].split(b"\x00")[0].decode("ascii", errors="ignore")
        if nm not in ("fldManshipE", "fldManshipF", "fldManshipA"):
            continue
        px, py, pz = struct.unpack(">3f", data[off + 68 : off + 80])
        mtype = "enemy_ship" if nm == "fldManshipE" else "npc_ship"
        key = f"{mtype}_{obj_id}_{stem}"

        p_start, p_end = ints[4], ints[5]
        waypoints = []
        if 0 < p_start < p_end <= len(data):
            n_ints = (p_end - p_start) // 4
            vals = struct.unpack(f">{n_ints}i", data[p_start:p_end])
            ipx, ipy, ipz = round(px), round(py), round(pz)
            for idx in range(len(vals) - 4):
                if abs(vals[idx + 1] - ipx) <= 2 and abs(vals[idx + 2] - ipy) <= 2 and abs(vals[idx + 3] - ipz) <= 2:
                    wcnt_wp = vals[idx]
                    if 1 <= wcnt_wp <= 16 and idx + 1 + wcnt_wp * 3 <= len(vals):
                        for w in range(wcnt_wp):
                            wx, wy, wz = vals[idx + 1 + w * 3 : idx + 1 + (w + 1) * 3]
                            waypoints.append([wx, wy, wz])
                        break

        ship_markers.append({
            "type": mtype,
            "obj_id": obj_id,
            "tile": stem,
            "x": round(px, 1),
            "y": round(py, 1),
            "z": round(pz, 1),
        })
        if len(waypoints) >= 2:
            ship_paths[key] = {"obj_id": obj_id, "type": mtype, "waypoints": waypoints}

# Merge markers (idempotent — keep existing locations/discoveries/wandering intact!)
markers_path = os.path.join(DATA_DIR, "markers.json")
with open(markers_path, encoding="utf-8") as f:
    markers = json.load(f)
markers = [m for m in markers if m["type"] not in ("enemy_ship", "npc_ship")] + ship_markers
with open(markers_path, "w", encoding="utf-8") as f:
    json.dump(markers, f, indent=2, ensure_ascii=False)

# Merge patrol paths into wandering_paths.json
paths_path = os.path.join(DATA_DIR, "wandering_paths.json")
with open(paths_path, encoding="utf-8") as f:
    all_paths = json.load(f)
for k, v in ship_paths.items():
    all_paths[k] = v
with open(paths_path, "w", encoding="utf-8") as f:
    json.dump(all_paths, f, indent=2, ensure_ascii=False)

print(f"\nMerged {len(ship_markers)} ships into markers.json (total={len(markers)})")
print(f"Merged {len(ship_paths)} ship patrol routes into wandering_paths.json (total={len(all_paths)} routes)")
print(f"Done in {time.time() - t0:.1f}s!")

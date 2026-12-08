import os
import json, math, os, struct

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_dir = os.path.join(base, "raw_mld")
data_dir = os.path.join(base, "web", "data")

with open(os.path.join(base, "tile_manifest.json")) as f:
    tiles = json.load(f)["base_tiles"]

fish_all = []
for stem in tiles:
    p = os.path.join(raw_dir, stem + ".mld")
    with open(p, "rb") as f:
        data = f.read()
    obj_total, obj_tbl_ptr, obj_tbl_eof, _, _ = struct.unpack(">5I", data[:20])
    obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total
    for i in range(obj_total):
        off = obj_tbl_ptr + i * obj_size
        ints = struct.unpack(">9I", data[off:off+36])
        nm = data[off+36:off+68].split(b"\x00")[0].decode("ascii", errors="ignore")
        if nm in ("fldFish1", "fldFish2"):
            px, py, pz = struct.unpack(">3f", data[off+68:off+80])
            fish_all.append({
                "tile": stem, "obj_id": ints[1], "cls": nm,
                "x": round(px, 1), "y": round(py, 1), "z": round(pz, 1)
            })

# Cluster fish within 250 units in the same tile into schools
schools = []
for f_obj in fish_all:
    matched = False
    for sc in schools:
        if sc["tile"] == f_obj["tile"]:
            d = math.dist((sc["x"], sc["y"], sc["z"]), (f_obj["x"], f_obj["y"], f_obj["z"]))
            if d < 250:
                sc["count"] += 1
                matched = True
                break
    if not matched:
        schools.append({**f_obj, "count": 1})

print(f"97 individual fish -> {len(schools)} distinct Sky Fish Schools!")

with open(os.path.join(data_dir, "markers.json"), encoding="utf-8") as f:
    markers = json.load(f)
with open(os.path.join(data_dir, "location_tags.json"), encoding="utf-8") as f:
    tags = json.load(f)

# Remove any prior sky_fish entries for idempotency
markers = [m for m in markers if m["type"] != "sky_fish"]
for k in [k for k in tags if k.startswith("sky_fish_")]:
    del tags[k]

for idx, sc in enumerate(schools, start=1):
    m = {
        "type": "sky_fish",
        "obj_id": sc["obj_id"],
        "tile": sc["tile"],
        "x": sc["x"],
        "y": sc["y"],
        "z": sc["z"],
    }
    markers.append(m)
    k = f"sky_fish_{sc['obj_id']}_{sc['tile']}"
    sky_txt = "Upper Sky" if sc["y"] > 90 else ("Lower Sky" if sc["y"] < -90 else "Mid Sky")
    tags[k] = {
        "name": f"Sky Fish #{idx}",
        "category": "sky_fish",
        "notes": f"{sky_txt}. School of {sc['count']} fish ({sc['tile']}).",
        "type": "sky_fish",
        "obj_id": sc["obj_id"],
        "tile": sc["tile"],
        "x": sc["x"],
        "y": sc["y"],
        "z": sc["z"],
    }

with open(os.path.join(data_dir, "markers.json"), "w", encoding="utf-8") as f:
    json.dump(markers, f, indent=2, ensure_ascii=False)
with open(os.path.join(data_dir, "location_tags.json"), "w", encoding="utf-8") as f:
    json.dump(tags, f, indent=2, ensure_ascii=False)

print(f"Added {len(schools)} Sky Fish Schools to markers.json & location_tags.json (total={len(markers)} pins)!")

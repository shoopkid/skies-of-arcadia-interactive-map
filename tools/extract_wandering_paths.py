import os
import json, os, struct

A099AA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw_mld", "a099aa.mld")
TAGS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "data", "location_tags.json")

with open(A099AA, "rb") as f:
    data = f.read()
with open(TAGS_PATH, encoding="utf-8") as f:
    tags = json.load(f)

obj_total, obj_tbl_ptr, obj_tbl_eof, grnd_ptr, tex_arr_ptr = struct.unpack(">5I", data[:20])
obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total

paths_out = {}

for i in range(obj_total):
    off = obj_tbl_ptr + i * obj_size
    ints = struct.unpack(">9I", data[off:off+36])
    obj_id = ints[1]
    name = data[off+36:off+68].split(b"\x00")[0].decode("ascii", errors="ignore")
    px, py, pz = struct.unpack(">3f", data[off+68:off+80])
    if name not in ("fldManshipD", "fldHakken2"):
        continue

    # ints[4] is the start of the script/param block (e.g. 0x914), ints[5] is master_ptr (0x98C)
    p_start = ints[4]
    p_end = ints[5]
    n_ints = (p_end - p_start) // 4
    vals = struct.unpack(f">{n_ints}i", data[p_start:p_end])

    # In vals: vals[0] = 0x1D (param count = 29!), vals[14] = waypoint count (e.g. 4), followed by (x, y, z) * count!
    wp_count = vals[14] if len(vals) > 14 else 0
    waypoints = []
    if 1 <= wp_count <= 10 and 15 + wp_count * 3 <= len(vals):
        for w in range(wp_count):
            wx, wy, wz = vals[15 + w*3 : 15 + (w+1)*3]
            waypoints.append([wx, wy, wz])

    key = f"wandering_{obj_id}_a099aa"
    tag_name = tags.get(key, {}).get("name", f"#{obj_id}")
    print(f"Obj[{i:2d}] {key:22s} ({tag_name:24s}) | wp_count={wp_count} | wps={waypoints}")
    if waypoints:
        paths_out[key] = {
            "obj_id": obj_id,
            "name": tag_name,
            "waypoints": waypoints,
        }

out_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "data", "wandering_paths.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(paths_out, f, indent=2)
print(f"\nSaved {len(paths_out)} wandering discovery flight paths to wandering_paths.json!")

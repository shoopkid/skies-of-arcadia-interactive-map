import json
import os
import struct
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from batch_convert import parse_mld, export_glb, RAW_MLD_DIR, GLB_DIR, DATA_DIR
from inspect_a099 import decompress_aklz, ISO_PATH

# 1. Extract & decompress field/a099aa.mld
with open(ISO_PATH, "rb") as f:
    header = f.read(0x440)
    fst_offset, fst_size = struct.unpack(">II", header[0x424:0x42C])
    f.seek(fst_offset); fst = f.read(fst_size)
    num_entries = struct.unpack(">I", fst[8:12])[0]
    str_table_off = num_entries * 12
    path_stack = [(0, num_entries, "")]
    target_off = target_len = 0
    for i in range(1, num_entries):
        while path_stack and i >= path_stack[-1][1]: path_stack.pop()
        off = i * 12
        flags_name, file_offset, file_len = struct.unpack(">III", fst[off:off+12])
        is_dir = (flags_name >> 24) & 1
        name_off = flags_name & 0x00FFFFFF
        end_str = fst.find(b"\x00", str_table_off + name_off)
        name = fst[str_table_off + name_off:end_str].decode("ascii", errors="ignore")
        parent_path = path_stack[-1][2] if path_stack else ""
        full_path = f"{parent_path}/{name}" if parent_path else name
        if is_dir: path_stack.append((i, file_len, full_path))
        elif full_path.lower() == "field/a099aa.mld":
            target_off, target_len = file_offset, file_len
            break

    f.seek(target_off)
    raw = f.read(target_len)
    data = decompress_aklz(raw)

out_mld = os.path.join(RAW_MLD_DIR, "a099aa.mld")
with open(out_mld, "wb") as f:
    f.write(data)
print(f"Decompressed a099aa.mld ({len(data):,} bytes)")

# 2. Convert a099aa.mld to GLB
buckets, texs, _ = parse_mld(out_mld, "a099aa")
out_glb = os.path.join(GLB_DIR, "a099aa.glb")
tris, n_img, sz, bbox = export_glb(buckets, texs, out_glb)
print(f"Converted a099aa.glb: {tris:,} tris, {n_img} textures, {sz/1024:.1f} KB")

# 3. Extract wandering discovery markers from a099aa.mld
obj_total, obj_tbl_ptr, obj_tbl_eof, grnd_ptr, tex_arr_ptr = struct.unpack(">5I", data[:20])
obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total
wandering = []
for oi in range(obj_total):
    off = obj_tbl_ptr + oi * obj_size
    ints = struct.unpack(">9I", data[off:off+36])
    obj_id = ints[1]
    obj_name = data[off+36:off+68].split(b"\x00")[0].decode("ascii", errors="ignore")
    px, py, pz, rx, ry, rz, sx, sy, sz_s = struct.unpack(">9f", data[off+68:off+104])
    if obj_name in ("fldManshipD", "fldHakken2"):
        wandering.append({
            "type": "wandering",
            "obj_id": obj_id,
            "tile": "a099aa",
            "x": round(px, 1),
            "y": round(py, 1),
            "z": round(pz, 1),
        })

# 4. Merge into markers.json (replace any old wandering entries so idempotent)
markers_path = os.path.join(DATA_DIR, "markers.json")
with open(markers_path, "r", encoding="utf-8") as f:
    markers = json.load(f)
markers = [m for m in markers if m["type"] != "wandering"] + wandering
with open(markers_path, "w", encoding="utf-8") as f:
    json.dump(markers, f, indent=2)

print(f"Updated markers.json: total={len(markers)} (added {len(wandering)} wandering discoveries)")

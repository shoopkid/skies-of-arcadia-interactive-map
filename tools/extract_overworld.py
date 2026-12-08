import json
import os
import struct

ISO_PATH = os.environ.get("ARCADIA_ISO", "Skies of Arcadia Legends (PAL).iso")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_MLD_DIR = os.path.join(PROJECT_DIR, "raw_mld")
os.makedirs(RAW_MLD_DIR, exist_ok=True)

with open(ISO_PATH, "rb") as f:
    header = f.read(0x440)
    fst_offset, fst_size = struct.unpack(">II", header[0x424:0x42C])
    f.seek(fst_offset)
    fst = f.read(fst_size)

    num_entries = struct.unpack(">I", fst[8:12])[0]
    str_table_off = num_entries * 12
    entries = []
    path_stack = [(0, num_entries, "")]

    for i in range(1, num_entries):
        while path_stack and i >= path_stack[-1][1]:
            path_stack.pop()
        off = i * 12
        flags_name, file_offset, file_len = struct.unpack(">III", fst[off:off+12])
        is_dir = (flags_name >> 24) & 1
        name_off = flags_name & 0x00FFFFFF
        end_str = fst.find(b"\x00", str_table_off + name_off)
        name = fst[str_table_off + name_off:end_str].decode("ascii", errors="ignore")
        parent_path = path_stack[-1][2] if path_stack else ""
        full_path = f"{parent_path}/{name}" if parent_path else name
        if is_dir:
            path_stack.append((i, file_len, full_path))
        else:
            entries.append((full_path, file_offset, file_len))

    fiel_entries = sorted(
        [(p, o, l) for p, o, l in entries if os.path.basename(p).lower().startswith("fiel") and p.lower().endswith(".mld")],
        key=lambda x: x[0].lower()
    )

    manifest = {"base_tiles": [], "variants": {}}
    for p, o, l in fiel_entries:
        bn = os.path.basename(p).lower()
        out_p = os.path.join(RAW_MLD_DIR, bn)
        f.seek(o)
        data = f.read(l)
        with open(out_p, "wb") as out_f:
            out_f.write(data)
        stem = os.path.splitext(bn)[0]  # e.g. fiel22a
        grid_key = stem[:6]  # e.g. fiel22
        suffix = stem[6:]    # e.g. a, b, c
        if suffix == "a":
            manifest["base_tiles"].append(stem)
        manifest["variants"].setdefault(grid_key, []).append(stem)

    with open(os.path.join(PROJECT_DIR, "tile_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(f"Extracted {len(fiel_entries)} fiel*.mld files to {RAW_MLD_DIR}")
    print(f"Base tiles ('a'): {len(manifest['base_tiles'])}")
    multi = {k: v for k, v in manifest["variants"].items() if len(v) > 1}
    print(f"Grid cells with multiple story variants ({len(multi)}):")
    for k, v in sorted(multi.items()):
        print(f"  {k}: {v}")

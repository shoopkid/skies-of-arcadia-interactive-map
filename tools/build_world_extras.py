import os
import json, os, sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from batch_convert import parse_mld, export_glb, RAW_MLD_DIR, GLB_DIR, DATA_DIR

# 1. Inspect wmaparea.bin dimensions (2016 = 56*36 or 48*42)
with open(os.path.join(RAW_MLD_DIR, "wmaparea.bin"), "rb") as f:
    wdata = f.read()

chars = "0123456789ABCDEF"
print("=== wmaparea.bin as 56 cols x 36 rows (stride=56) ===")
for r in range(0, 36, 2):
    print("".join(chars[b] for b in wdata[r*56:(r+1)*56]))

print("\n=== wmaparea.bin as 48 cols x 42 rows (stride=48) ===")
for r in range(0, 42, 2):
    print("".join(chars[b] for b in wdata[r*48:(r+1)*48]))

# 2. Convert all key landmark story-state variants as pure-terrain GLBs!
story_variants = [
    "fiel22b",
    "fiel32d", "fiel32f",
    "fiel43b", "fiel43e",
    "fiel44b",
    "fiel53b",
    "fiel54b",
    "fiel55b", "fiel55c", "fiel55d", "fiel55e",
]
print("\nConverting story-state variant GLBs:")
for stem in story_variants:
    in_p = os.path.join(RAW_MLD_DIR, stem + ".mld")
    out_p = os.path.join(GLB_DIR, stem + ".glb")
    if os.path.exists(in_p):
        buckets, texs, _ = parse_mld(in_p, stem)
        tris, ntex, sz, _ = export_glb(buckets, texs, out_p)
        print(f"  {stem:10s}: {tris:6,d} tris | {ntex:2d} tex | {sz/1024:6.1f} KB")

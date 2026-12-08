import io
import json
import os
import struct
import time
from PIL import Image

GLB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "models")


def convert_glb_to_webp(path, quality=88):
    with open(path, "rb") as f:
        raw = f.read()
    magic, version, total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF":
        return len(raw), len(raw)

    json_len, json_type = struct.unpack("<I4s", raw[12:20])
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack("<I4s", raw[bin_off : bin_off + 8])
    old_bin = raw[bin_off + 8 : bin_off + 8 + bin_len]

    images = gltf.get("images", [])
    if not images or all(img.get("mimeType") == "image/webp" for img in images):
        return len(raw), len(raw)

    # Identify image bufferViews
    img_bv_set = {img["bufferView"] for img in images if "bufferView" in img}

    new_bin = bytearray()
    new_bvs = []
    old_bvs = gltf["bufferViews"]

    for idx, bv in enumerate(old_bvs):
        start = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        chunk = old_bin[start : start + length]

        if idx in img_bv_set:
            try:
                im = Image.open(io.BytesIO(chunk))
                bio = io.BytesIO()
                im.save(bio, format="WEBP", quality=quality, method=5)
                webp_bytes = bio.getvalue()
                # Only use WebP if actually smaller than PNG
                if len(webp_bytes) < len(chunk):
                    chunk = webp_bytes
                    for img in images:
                        if img.get("bufferView") == idx:
                            img["mimeType"] = "image/webp"
            except Exception:
                pass

        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        off = len(new_bin)
        new_bin.extend(chunk)
        nbv = dict(bv)
        nbv["byteOffset"] = off
        nbv["byteLength"] = len(chunk)
        new_bvs.append(nbv)

    while len(new_bin) % 4 != 0:
        new_bin.append(0)

    gltf["bufferViews"] = new_bvs
    gltf["buffers"][0]["byteLength"] = len(new_bin)

    # Update textures to use EXT_texture_webp wherever an image is WebP
    any_webp = any(img.get("mimeType") == "image/webp" for img in images)
    if any_webp:
        ext_used = set(gltf.get("extensionsUsed", []))
        ext_used.add("EXT_texture_webp")
        gltf["extensionsUsed"] = sorted(ext_used)
        for tex in gltf.get("textures", []):
            src_idx = tex.get("source")
            if src_idx is not None and images[src_idx].get("mimeType") == "image/webp":
                tex.setdefault("extensions", {})["EXT_texture_webp"] = {"source": src_idx}

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    new_total = 12 + 8 + len(json_bytes) + 8 + len(new_bin)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, new_total))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(new_bin), b"BIN\x00"))
        f.write(new_bin)

    return len(raw), new_total


if __name__ == "__main__":
    t0 = time.time()
    before_tot = after_tot = count = 0
    for fn in sorted(os.listdir(GLB_DIR)):
        if not fn.endswith(".glb"):
            continue
        p = os.path.join(GLB_DIR, fn)
        b, a = convert_glb_to_webp(p)
        before_tot += b
        after_tot += a
        count += 1
    pct = (1.0 - after_tot / before_tot) * 100 if before_tot else 0
    print(f"Optimized {count} GLBs in {time.time() - t0:.1f}s!")
    print(f"Total size: {before_tot/1024/1024:.2f} MB -> {after_tot/1024/1024:.2f} MB (-{pct:.1f}% smaller!)")

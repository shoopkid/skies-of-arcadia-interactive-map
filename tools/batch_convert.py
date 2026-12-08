import io
import json
import math
import os
import struct
import time
import numpy as np
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_MLD_DIR = os.path.join(PROJECT_DIR, "raw_mld")
GLB_DIR = os.path.join(PROJECT_DIR, "web", "models")
DATA_DIR = os.path.join(PROJECT_DIR, "web", "data")
os.makedirs(GLB_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ---------------- GVR Texture Decoder ----------------

def decode_rgb565(val):
    r = ((val >> 11) & 0x1F) * 255 // 31
    g = ((val >> 5) & 0x3F) * 255 // 63
    b = (val & 0x1F) * 255 // 31
    return (r, g, b, 255)


def decode_rgb5a3(val):
    if val & 0x8000:
        r = ((val >> 10) & 0x1F) * 255 // 31
        g = ((val >> 5) & 0x1F) * 255 // 31
        b = (val & 0x1F) * 255 // 31
        return (r, g, b, 255)
    else:
        a = ((val >> 12) & 0x07) * 255 // 7
        r = ((val >> 8) & 0x0F) * 255 // 15
        g = ((val >> 4) & 0x0F) * 255 // 15
        b = (val & 0x0F) * 255 // 15
        return (r, g, b, a)


def decode_ia8_entry(val):
    return (val & 0xFF, val & 0xFF, val & 0xFF, (val >> 8) & 0xFF)


def decode_gvr_bytes(gvr_chunk):
    pos = 0
    if gvr_chunk[pos:pos + 4] == b"GBIX":
        gbix_sz = struct.unpack("<I", gvr_chunk[pos + 4 : pos + 8])[0]
        pos += 8 + gbix_sz
    if gvr_chunk[pos:pos + 4] != b"GVRT":
        return None
    pfmt_flags = gvr_chunk[pos + 10]
    dfmt = gvr_chunk[pos + 11]
    w, h = struct.unpack(">HH", gvr_chunk[pos + 12 : pos + 16])
    if w == 0 or h == 0 or w > 2048 or h > 2048:
        return None
    data_pos = pos + 16

    pal = None
    if dfmt in (8, 9):
        pal_fmt = (pfmt_flags >> 4) & 0x0F
        pal_cnt = 16 if dfmt == 8 else 256
        pal = []
        for i in range(pal_cnt):
            if data_pos + i * 2 + 2 > len(gvr_chunk):
                pal.append((255, 255, 255, 255))
                continue
            val = struct.unpack_from(">H", gvr_chunk, data_pos + i * 2)[0]
            if pal_fmt == 0:
                pal.append(decode_ia8_entry(val))
            elif pal_fmt == 1:
                pal.append(decode_rgb565(val))
            else:
                pal.append(decode_rgb5a3(val))
        data_pos += pal_cnt * 2

    raw = gvr_chunk[data_pos:]
    img = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    px = img.load()
    n = len(raw)
    p = 0

    if dfmt == 14:  # CMPR
        for by in range(0, h, 8):
            for bx in range(0, w, 8):
                for sby in range(0, 8, 4):
                    for sbx in range(0, 8, 4):
                        if p + 8 > n:
                            break
                        c0, c1, bits = struct.unpack_from(">HHI", raw, p)
                        p += 8
                        r0, g0, b0, _ = decode_rgb565(c0)
                        r1, g1, b1, _ = decode_rgb565(c1)
                        if c0 > c1:
                            cp = [
                                (r0, g0, b0, 255),
                                (r1, g1, b1, 255),
                                ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255),
                                ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255),
                            ]
                        else:
                            cp = [
                                (r0, g0, b0, 255),
                                (r1, g1, b1, 255),
                                ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
                                (0, 0, 0, 0),
                            ]
                        for py in range(4):
                            for px_i in range(4):
                                shift = 30 - 2 * (py * 4 + px_i)
                                idx = (bits >> shift) & 3
                                x, y = bx + sbx + px_i, by + sby + py
                                if x < w and y < h:
                                    px[x, y] = cp[idx]
    elif dfmt in (4, 5):  # RGB565 / RGB5A3
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                for py in range(4):
                    for px_i in range(4):
                        if p + 2 > n:
                            break
                        val = struct.unpack_from(">H", raw, p)[0]
                        p += 2
                        x, y = bx + px_i, by + py
                        if x < w and y < h:
                            px[x, y] = decode_rgb565(val) if dfmt == 4 else decode_rgb5a3(val)
    elif dfmt == 6:  # RGBA8
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                if p + 64 > n:
                    break
                for i in range(16):
                    a = raw[p + i * 2]
                    r = raw[p + i * 2 + 1]
                    g = raw[p + 32 + i * 2]
                    b = raw[p + 32 + i * 2 + 1]
                    x, y = bx + (i % 4), by + (i // 4)
                    if x < w and y < h:
                        px[x, y] = (r, g, b, a)
                p += 64
    elif dfmt in (0, 8):  # I4 / CI4
        for by in range(0, h, 8):
            for bx in range(0, w, 8):
                for py in range(8):
                    for px_i in range(0, 8, 2):
                        if p >= n:
                            break
                        bv = raw[p]
                        p += 1
                        i1, i2 = (bv >> 4) & 0x0F, bv & 0x0F
                        c1 = pal[i1] if pal else (i1 * 17, i1 * 17, i1 * 17, 255)
                        c2 = pal[i2] if pal else (i2 * 17, i2 * 17, i2 * 17, 255)
                        if bx + px_i < w and by + py < h:
                            px[bx + px_i, by + py] = c1
                        if bx + px_i + 1 < w and by + py < h:
                            px[bx + px_i + 1, by + py] = c2
    elif dfmt in (1, 9):  # I8 / CI8
        for by in range(0, h, 4):
            for bx in range(0, w, 8):
                for py in range(4):
                    for px_i in range(8):
                        if p >= n:
                            break
                        iv = raw[p]
                        p += 1
                        c = pal[iv] if pal else (iv, iv, iv, 255)
                        if bx + px_i < w and by + py < h:
                            px[bx + px_i, by + py] = c
    elif dfmt == 2:  # IA4
        for by in range(0, h, 4):
            for bx in range(0, w, 8):
                for py in range(4):
                    for px_i in range(8):
                        if p >= n:
                            break
                        bv = raw[p]
                        p += 1
                        a = ((bv >> 4) & 0x0F) * 17
                        i = (bv & 0x0F) * 17
                        if bx + px_i < w and by + py < h:
                            px[bx + px_i, by + py] = (i, i, i, a)
    elif dfmt == 3:  # IA8
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                for py in range(4):
                    for px_i in range(4):
                        if p + 2 > n:
                            break
                        a, i = raw[p], raw[p + 1]
                        p += 2
                        if bx + px_i < w and by + py < h:
                            px[bx + px_i, by + py] = (i, i, i, a)
    return img


# ---------------- Math Helpers ----------------

def mat4_translate(x, y, z):
    m = np.eye(4, dtype=np.float64)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def mat4_scale(x, y, z):
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[1, 1], m[2, 2] = x, y, z
    return m


def mat4_rot_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float64)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def mat4_rot_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def mat4_rot_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def nj_local_matrix(evalf, px, py, pz, ax, ay, az, sx, sy, sz):
    m = np.eye(4, dtype=np.float64)
    if not (evalf & 0x01):
        m = m @ mat4_translate(px, py, pz)
    if not (evalf & 0x02):
        rx = ax * (2.0 * math.pi / 65536.0)
        ry = ay * (2.0 * math.pi / 65536.0)
        rz = az * (2.0 * math.pi / 65536.0)
        if evalf & 0x20:
            m = m @ mat4_rot_y(ry) @ mat4_rot_x(rx) @ mat4_rot_z(rz)
        else:
            m = m @ mat4_rot_z(rz) @ mat4_rot_y(ry) @ mat4_rot_x(rx)
    if not (evalf & 0x04):
        m = m @ mat4_scale(sx, sy, sz)
    return m


# ---------------- MLD Parser ----------------

def parse_mld(path, tile_name):
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 24 or data[20:24] != b"NMLD":
        return {}, {}, []

    obj_total, obj_tbl_ptr, obj_tbl_eof, grnd_ptr, tex_arr_ptr = struct.unpack(">5I", data[:20])
    if obj_total == 0:
        return {}, {}, []
    obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total

    # 1. Decode GVRs
    textures_by_name = {}
    if tex_arr_ptr and tex_arr_ptr + 4 <= len(data):
        tex_count = struct.unpack(">I", data[tex_arr_ptr : tex_arr_ptr + 4])[0]
        gvr_cursor = data.find(b"GVRT", tex_arr_ptr)
        if gvr_cursor >= 16 and data[gvr_cursor - 16 : gvr_cursor - 12] == b"GBIX":
            gvr_cursor -= 16
        if gvr_cursor != -1:
            for i in range(tex_count):
                off = tex_arr_ptr + 4 + i * 44
                if off + 44 > len(data):
                    break
                tname = data[off : off + 36].split(b"\x00")[0].decode("ascii", errors="ignore").lower()
                flags, sz = struct.unpack(">II", data[off + 36 : off + 44])
                if gvr_cursor + sz <= len(data):
                    img = decode_gvr_bytes(data[gvr_cursor : gvr_cursor + sz])
                    if img is not None:
                        textures_by_name[tname] = img
                gvr_cursor += sz

    prim_buckets = {}
    markers = []

    def get_bucket(tex_name, alpha_mode, double_sided):
        key = (tex_name, alpha_mode, double_sided)
        if key not in prim_buckets:
            prim_buckets[key] = {"pos": [], "norm": [], "uv": [], "idx": []}
        return prim_buckets[key]

    # 2. Walk Objects
    for oi in range(obj_total):
        off = obj_tbl_ptr + oi * obj_size
        if off + 104 > len(data):
            break
        ints = struct.unpack(">9I", data[off : off + 36])
        obj_id = ints[1]
        obj_name = data[off + 36 : off + 68].split(b"\x00")[0].decode("ascii", errors="ignore")
        px, py, pz, rx_deg, ry_deg, rz_deg, sx, sy, sz = struct.unpack(">9f", data[off + 68 : off + 104])

        # Skip dynamic ships/monsters/wildlife, sky rifts (id<900), Soltis circling fleet (3026..3032), and off-screen parked objects
        if obj_name in ("fldManshipE", "fldManshipF", "fldManshipA", "fldFish1", "fldFish2") or py < -500:
            continue
        if obj_name == "fldStorm1" and obj_id < 900:
            continue
        if obj_name == "fldGeneral" and 3026 <= obj_id <= 3032:
            continue

        # Record Discovery / Location markers!
        if obj_name in ("fldHakken", "fldName"):
            markers.append({
                "type": "discovery" if obj_name == "fldHakken" else "location",
                "obj_id": obj_id,
                "tile": tile_name,
                "x": round(px, 1),
                "y": round(py, 1),
                "z": round(pz, 1),
            })

        master_ptr = ints[5]
        if not master_ptr or master_ptr + 8 > len(data):
            continue
        entry_cnt, entry_ptr = struct.unpack(">II", data[master_ptr : master_ptr + 8])
        if not entry_ptr or entry_ptr + 12 > len(data):
            continue

        obj_rel, mot_rel, tl_rel = struct.unpack(">III", data[entry_ptr : entry_ptr + 12])
        njcm_off = entry_ptr + obj_rel if obj_rel else 0
        njtl_off = entry_ptr + tl_rel if tl_rel else 0

        if not njcm_off or njcm_off + 8 > len(data) or data[njcm_off : njcm_off + 4] != b"NJCM":
            continue

        local_tex_names = []
        if njtl_off and njtl_off + 8 <= len(data) and data[njtl_off : njtl_off + 4] == b"NJTL":
            sz_tl = struct.unpack(">I", data[njtl_off + 4 : njtl_off + 8])[0]
            body_tl = data[njtl_off + 8 : njtl_off + 8 + sz_tl]
            if len(body_tl) >= 8:
                arr_ptr, cnt = struct.unpack(">II", body_tl[:8])
                for ti in range(cnt):
                    if arr_ptr + ti * 12 + 4 > len(body_tl):
                        break
                    nptr = struct.unpack(">I", body_tl[arr_ptr + ti * 12 : arr_ptr + ti * 12 + 4])[0]
                    if nptr < len(body_tl):
                        tname = body_tl[nptr:].split(b"\x00")[0].decode("ascii", errors="ignore").lower()
                        local_tex_names.append(tname)

        world_mat = (
            mat4_translate(px, py, pz)
            @ mat4_rot_y(math.radians(ry_deg))
            @ mat4_rot_x(math.radians(rx_deg))
            @ mat4_rot_z(math.radians(rz_deg))
            @ mat4_scale(sx, sy, sz)
        )

        sz_cm = struct.unpack(">I", data[njcm_off + 4 : njcm_off + 8])[0]
        body = data[njcm_off + 8 : njcm_off + 8 + sz_cm]

        vcache_pos = {}
        vcache_norm = {}
        plist_cache = {}

        def parse_vlist(vlist_off, mat):
            rot_mat = mat[:3, :3]
            vp = vlist_off
            while vp + 4 <= len(body):
                vsz, vhead = struct.unpack(">HH", body[vp : vp + 4])
                vtype = vhead & 0xFF
                if vtype == 0xFF:
                    break
                if vp + 8 > len(body):
                    break
                nb_vert, idx_off = struct.unpack(">HH", body[vp + 4 : vp + 8])
                stride = (vsz - 1) * 4 // nb_vert if nb_vert else 0
                cur = vp + 8
                for vi in range(nb_vert):
                    if cur + 12 > len(body):
                        break
                    vx, vy, vz = struct.unpack_from(">3f", body, cur)
                    p_w = mat @ np.array([vx, vy, vz, 1.0])
                    vcache_pos[idx_off + vi] = (float(p_w[0]), float(p_w[1]), float(p_w[2]))
                    if vtype in (0x29, 0x2A, 0x2B, 0x2C) and stride >= 24 and cur + 24 <= len(body):
                        nx, ny, nz = struct.unpack_from(">3f", body, cur + 12)
                        n_w = rot_mat @ np.array([nx, ny, nz])
                        nl = float(np.linalg.norm(n_w))
                        if nl > 1e-6:
                            n_w /= nl
                        vcache_norm[idx_off + vi] = (float(n_w[0]), float(n_w[1]), float(n_w[2]))
                    else:
                        vcache_norm[idx_off + vi] = (0.0, 1.0, 0.0)
                    cur += stride
                vp += 4 + vsz * 4

        def parse_plist(plist_off):
            pp = plist_off
            cur_tex = None
            cur_alpha = "OPAQUE"
            while pp + 2 <= len(body):
                phead = struct.unpack(">H", body[pp : pp + 2])[0]
                ptype = phead & 0xFF
                pflags = (phead >> 8) & 0xFF
                if ptype == 0xFF:
                    break
                elif ptype == 0x00:
                    pp += 2
                elif ptype == 0x04:
                    plist_cache[pflags] = pp + 2
                    break
                elif ptype == 0x05:
                    if pflags in plist_cache:
                        parse_plist(plist_cache[pflags])
                    pp += 2
                elif 1 <= ptype <= 3:
                    pp += 2
                elif ptype in (8, 9):
                    if pp + 4 > len(body):
                        break
                    tid_word = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    tid = tid_word & 0x1FFF
                    cur_tex = local_tex_names[tid] if tid < len(local_tex_names) else None
                    pp += 4
                elif 16 <= ptype <= 31:
                    if pp + 4 > len(body):
                        break
                    psz = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    if (ptype & 0x01) and pp + 8 <= len(body):
                        bg, ra = struct.unpack(">HH", body[pp + 4 : pp + 8])
                        alpha_val = (ra >> 8) & 0xFF
                        cur_alpha = "BLEND" if alpha_val < 250 else "OPAQUE"
                    pp += 4 + psz * 2
                elif 64 <= ptype <= 76:
                    if pp + 6 > len(body):
                        break
                    psz = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    end_pp = pp + 4 + psz * 2
                    # Skip untextured collision/trigger boxes (ptype 0x40 has no UVs!)
                    has_uv = ptype in (0x41, 0x42, 0x44, 0x45, 0x47, 0x48, 0x4A, 0x4B)
                    if not has_uv or not cur_tex or cur_tex not in textures_by_name:
                        pp = end_pp
                        continue

                    sh = struct.unpack(">H", body[pp + 4 : pp + 6])[0]
                    user_off = (sh >> 14) & 0x03
                    nb_strip = sh & 0x3FFF
                    uv_div = 1023.0 if ptype in (0x42, 0x45, 0x48, 0x4B) else 255.0
                    has_vn = ptype in (0x43, 0x44, 0x45)
                    has_d8 = ptype in (0x46, 0x47, 0x48)
                    double_sided = bool(pflags & 0x10)
                    use_alpha = bool(pflags & 0x08)

                    eff_alpha = cur_alpha
                    extrema = textures_by_name[cur_tex].getextrema()
                    if extrema[3][0] < 255:
                        eff_alpha = "BLEND" if (use_alpha or extrema[3][0] > 0) else "MASK"
                    elif use_alpha:
                        eff_alpha = "BLEND"

                    bucket = get_bucket(cur_tex, eff_alpha, double_sided)
                    sp = pp + 6
                    for _ in range(nb_strip):
                        if sp + 2 > end_pp:
                            break
                        slen = struct.unpack(">h", body[sp : sp + 2])[0]
                        sp += 2
                        rev = slen < 0
                        cnt = abs(slen)
                        strip_verts = []
                        for vi in range(cnt):
                            if sp + 2 > end_pp:
                                break
                            vidx = struct.unpack(">H", body[sp : sp + 2])[0]
                            sp += 2
                            u, v = 0.0, 0.0
                            if has_uv and sp + 4 <= end_pp:
                                u_raw, v_raw = struct.unpack(">hh", body[sp : sp + 4])
                                sp += 4
                                u, v = u_raw / uv_div, v_raw / uv_div
                            if has_vn:
                                sp += 6
                            if has_d8:
                                sp += 4
                            if vi >= 2 and user_off:
                                sp += user_off * 2
                            strip_verts.append((vidx, u, v))

                        base_i = len(bucket["pos"])
                        if any(vidx not in vcache_pos for vidx, _, _ in strip_verts):
                            continue
                        for vidx, u, v in strip_verts:
                            bucket["pos"].append(vcache_pos[vidx])
                            bucket["norm"].append(vcache_norm.get(vidx, (0.0, 1.0, 0.0)))
                            bucket["uv"].append((u, v))
                        for k in range(len(strip_verts) - 2):
                            i0, i1, i2 = base_i + k, base_i + k + 1, base_i + k + 2
                            if (k % 2 == 1) ^ rev:
                                bucket["idx"].extend([i0, i2, i1])
                            else:
                                bucket["idx"].extend([i0, i1, i2])
                    pp = end_pp
                elif 32 <= ptype <= 35:
                    if pp + 4 > len(body):
                        break
                    psz = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    pp += 4 + psz * 2
                else:
                    break

        def walk_njcm(rel, parent_mat):
            if rel + 52 > len(body):
                return
            evalf, mptr, lpx, lpy, lpz, ax, ay, az, lsx, lsy, lsz, child, sib = struct.unpack(
                ">II3f3i3fII", body[rel : rel + 52]
            )
            cur_mat = parent_mat @ nj_local_matrix(evalf, lpx, lpy, lpz, ax, ay, az, lsx, lsy, lsz)
            if mptr and not (evalf & 0x08) and mptr + 24 <= len(body):
                vlist, plist = struct.unpack(">II", body[mptr : mptr + 8])
                if vlist:
                    parse_vlist(vlist, cur_mat)
                if plist:
                    parse_plist(plist)
            if child and not (evalf & 0x10):
                walk_njcm(child, cur_mat)
            if sib:
                walk_njcm(sib, parent_mat)

        walk_njcm(0, world_mat)

    return prim_buckets, textures_by_name, markers


def export_glb(prim_buckets, textures_by_name, out_path):
    bin_buf = bytearray()
    buffer_views = []
    accessors = []
    images = []
    textures = []
    materials = []
    primitives = []

    def add_view(raw_bytes, target=None):
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    tex_name_to_gltf_idx = {}
    bbox_min = [1e9, 1e9, 1e9]
    bbox_max = [-1e9, -1e9, -1e9]

    for (tex_name, alpha_mode, double_sided), b in prim_buckets.items():
        if not b["idx"]:
            continue
        pos_arr = np.array(b["pos"], dtype=np.float32)
        norm_arr = np.array(b["norm"], dtype=np.float32)
        uv_arr = np.array(b["uv"], dtype=np.float32)
        idx_arr = np.array(b["idx"], dtype=np.uint32)

        pmin = pos_arr.min(axis=0).tolist()
        pmax = pos_arr.max(axis=0).tolist()
        for k in range(3):
            bbox_min[k] = min(bbox_min[k], pmin[k])
            bbox_max[k] = max(bbox_max[k], pmax[k])

        bv_pos = add_view(pos_arr.tobytes(), 34962)
        bv_norm = add_view(norm_arr.tobytes(), 34962)
        bv_uv = add_view(uv_arr.tobytes(), 34962)
        bv_idx = add_view(idx_arr.tobytes(), 34963)

        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos, "componentType": 5126, "count": len(pos_arr),
            "type": "VEC3", "min": pmin, "max": pmax,
        })
        acc_norm = len(accessors)
        accessors.append({"bufferView": bv_norm, "componentType": 5126, "count": len(norm_arr), "type": "VEC3"})
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"})
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx_arr), "type": "SCALAR"})

        mat = {
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9},
            "doubleSided": True,
            "alphaMode": alpha_mode,
        }
        if alpha_mode == "MASK":
            mat["alphaCutoff"] = 0.5

        if tex_name and tex_name in textures_by_name:
            if tex_name not in tex_name_to_gltf_idx:
                bio = io.BytesIO()
                textures_by_name[tex_name].save(bio, format="PNG", optimize=True)
                bv_img = add_view(bio.getvalue())
                img_idx = len(images)
                images.append({"bufferView": bv_img, "mimeType": "image/png", "name": tex_name})
                tex_idx = len(textures)
                textures.append({"source": img_idx, "sampler": 0})
                tex_name_to_gltf_idx[tex_name] = tex_idx
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_name_to_gltf_idx[tex_name]}

        mat_idx = len(materials)
        materials.append(mat)
        primitives.append({
            "attributes": {"POSITION": acc_pos, "NORMAL": acc_norm, "TEXCOORD_0": acc_uv},
            "indices": acc_idx,
            "material": mat_idx,
        })

    if not primitives:
        return 0, 0, 0, None

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "Arcadia MLD-to-GLB"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": os.path.splitext(os.path.basename(out_path))[0]}],
        "meshes": [{"primitives": primitives}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": images,
        "textures": textures,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_buf), b"BIN\x00"))
        f.write(bin_buf)

    total_tris = sum(len(b["idx"]) // 3 for b in prim_buckets.values())
    return total_tris, len(images), os.path.getsize(out_path), {"min": bbox_min, "max": bbox_max}


if __name__ == "__main__":
    t0 = time.time()
    with open(os.path.join(PROJECT_DIR, "tile_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Convert all 42 base tiles + notable story variants (Soltis, Pirate Isle Blasted, Dangral)
    base_tiles = manifest["base_tiles"]
    extra_variants = ["fiel22b", "fiel32d", "fiel32f", "fiel32g"]
    to_convert = list(base_tiles) + [v for v in extra_variants if os.path.exists(os.path.join(RAW_MLD_DIR, v + ".mld"))]

    tiles_meta = []
    all_markers = []
    total_tris = 0
    total_bytes = 0

    for stem in to_convert:
        in_p = os.path.join(RAW_MLD_DIR, stem + ".mld")
        out_p = os.path.join(GLB_DIR, stem + ".glb")
        buckets, texs, markers = parse_mld(in_p, stem)
        tris, n_img, sz, bbox = export_glb(buckets, texs, out_p)
        if stem in base_tiles:
            all_markers.extend(markers)
            total_tris += tris
            total_bytes += sz
        tiles_meta.append({
            "id": stem,
            "grid": stem[:6],
            "is_base": stem in base_tiles,
            "tris": tris,
            "textures": n_img,
            "size_kb": round(sz / 1024, 1),
            "bbox": bbox,
        })
        print(f"  {stem:10s}: {tris:6,d} tris | {n_img:2d} tex | {sz/1024:6.1f} KB | markers={len(markers)}")

    # Deduplicate markers by (type, obj_id, x, z)
    seen_m = set()
    uniq_markers = []
    for m in all_markers:
        key = (m["type"], m["obj_id"], round(m["x"]), round(m["z"]))
        if key not in seen_m:
            seen_m.add(key)
            uniq_markers.append(m)

    with open(os.path.join(DATA_DIR, "tiles.json"), "w", encoding="utf-8") as f:
        json.dump(tiles_meta, f, indent=2)
    with open(os.path.join(DATA_DIR, "markers.json"), "w", encoding="utf-8") as f:
        json.dump(uniq_markers, f, indent=2)

    dt = time.time() - t0
    disc_cnt = sum(1 for m in uniq_markers if m["type"] == "discovery")
    loc_cnt = sum(1 for m in uniq_markers if m["type"] == "location")
    print(f"\nDONE in {dt:.1f}s!")
    print(f"Base 42 tiles: {total_tris:,} total tris, {total_bytes/1024/1024:.2f} MB total GLB size")
    print(f"Extracted markers: {disc_cnt} Discoveries (fldHakken), {loc_cnt} Locations (fldName)")

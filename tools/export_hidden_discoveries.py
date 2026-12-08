import json
import math
import os
import struct
import sys
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from batch_convert import (
    RAW_MLD_DIR, GLB_DIR, decode_gvr_bytes, export_glb,
    mat4_translate, mat4_scale, mat4_rot_x, mat4_rot_y, mat4_rot_z, nj_local_matrix
)


def extract_discovery_meshes_from_mld(path, target_names, global_buckets, global_textures):
    """Extract ALL NJCM meshes for objects in target_names, IGNORING NJD_EVAL_HIDE (0x08)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 24 or data[20:24] != b"NMLD":
        return 0
    obj_total, obj_tbl_ptr, obj_tbl_eof, _, tex_arr_ptr = struct.unpack(">5I", data[:20])
    if not obj_total:
        return 0
    obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total
    stem = os.path.splitext(os.path.basename(path))[0]

    # Decode local GVRs
    local_gvr_by_name = {}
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
                _, sz = struct.unpack(">II", data[off + 36 : off + 44])
                if gvr_cursor + sz <= len(data):
                    img = decode_gvr_bytes(data[gvr_cursor : gvr_cursor + sz])
                    if img is not None:
                        local_gvr_by_name[tname] = img
                gvr_cursor += sz

    def get_bucket(tex_key, alpha_mode, double_sided):
        key = (tex_key, alpha_mode, double_sided)
        if key not in global_buckets:
            global_buckets[key] = {"pos": [], "norm": [], "uv": [], "idx": []}
        return global_buckets[key]

    extracted_objs = 0
    for oi in range(obj_total):
        off = obj_tbl_ptr + oi * obj_size
        if off + 104 > len(data):
            break
        ints = struct.unpack(">9I", data[off : off + 36])
        obj_name = data[off + 36 : off + 68].split(b"\x00")[0].decode("ascii", errors="ignore")
        if obj_name not in target_names:
            continue
        px, py, pz, rx_deg, ry_deg, rz_deg, sx, sy, sz = struct.unpack(">9f", data[off + 68 : off + 104])

        master_ptr = ints[5]
        if not master_ptr or master_ptr + 8 > len(data):
            continue
        _, entry_ptr = struct.unpack(">II", data[master_ptr : master_ptr + 8])
        if not entry_ptr or entry_ptr + 12 > len(data):
            continue
        obj_rel, _, tl_rel = struct.unpack(">III", data[entry_ptr : entry_ptr + 12])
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

        if not local_tex_names:
            continue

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
        obj_had_tris = False

        def parse_vlist(vlist_off, mat):
            rot_mat = mat[:3, :3]
            vp = vlist_off
            while vp + 4 <= len(body):
                vsz, vhead = struct.unpack(">HH", body[vp : vp + 4])
                vtype = vhead & 0xFF
                if vtype == 0xFF or vp + 8 > len(body):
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
            nonlocal obj_had_tris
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
                    tid = struct.unpack(">H", body[pp + 2 : pp + 4])[0] & 0x1FFF
                    cur_tex = local_tex_names[tid] if tid < len(local_tex_names) else None
                    pp += 4
                elif 16 <= ptype <= 31:
                    if pp + 4 > len(body):
                        break
                    psz = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    if (ptype & 0x01) and pp + 8 <= len(body):
                        bg, ra = struct.unpack(">HH", body[pp + 4 : pp + 8])
                        cur_alpha = "BLEND" if ((ra >> 8) & 0xFF) < 250 else "OPAQUE"
                    pp += 4 + psz * 2
                elif 64 <= ptype <= 76:
                    if pp + 6 > len(body):
                        break
                    psz = struct.unpack(">H", body[pp + 2 : pp + 4])[0]
                    end_pp = pp + 4 + psz * 2
                    has_uv = ptype in (0x41, 0x42, 0x44, 0x45, 0x47, 0x48, 0x4A, 0x4B)
                    if not has_uv or not cur_tex or cur_tex not in local_gvr_by_name:
                        pp = end_pp
                        continue
                    tex_key = f"{stem}_{cur_tex}"
                    if tex_key not in global_textures:
                        global_textures[tex_key] = local_gvr_by_name[cur_tex]

                    sh = struct.unpack(">H", body[pp + 4 : pp + 6])[0]
                    user_off = (sh >> 14) & 0x03
                    nb_strip = sh & 0x3FFF
                    uv_div = 1023.0 if ptype in (0x42, 0x45, 0x48, 0x4B) else 255.0
                    has_vn = ptype in (0x43, 0x44, 0x45)
                    has_d8 = ptype in (0x46, 0x47, 0x48)
                    use_alpha = bool(pflags & 0x08)

                    eff_alpha = cur_alpha
                    extrema = local_gvr_by_name[cur_tex].getextrema()
                    if extrema[3][0] < 255:
                        eff_alpha = "BLEND" if (use_alpha or extrema[3][0] > 0) else "MASK"
                    elif use_alpha:
                        eff_alpha = "BLEND"

                    bucket = get_bucket(tex_key, eff_alpha, True)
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
                            obj_had_tris = True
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
            # IGNORE NJD_EVAL_HIDE (0x08) and NJD_EVAL_BREAK (0x10) so hidden discoveries appear!
            if mptr and mptr + 24 <= len(body):
                vlist, plist = struct.unpack(">II", body[mptr : mptr + 8])
                if vlist:
                    parse_vlist(vlist, cur_mat)
                if plist:
                    parse_plist(plist)
            if child:
                walk_njcm(child, cur_mat)
            if sib:
                walk_njcm(sib, parent_mat)

        walk_njcm(0, world_mat)
        if obj_had_tris:
            extracted_objs += 1

    return extracted_objs


if __name__ == "__main__":
    with open(os.path.join(PROJECT_DIR, "tile_manifest.json"), encoding="utf-8") as f:
        base_tiles = json.load(f)["base_tiles"]

    # 1. Static hidden discoveries across all 42 base tiles
    stat_buckets, stat_texs = {}, {}
    stat_cnt = 0
    for stem in base_tiles:
        p = os.path.join(RAW_MLD_DIR, stem + ".mld")
        stat_cnt += extract_discovery_meshes_from_mld(p, {"fldHakken"}, stat_buckets, stat_texs)
    out_stat = os.path.join(GLB_DIR, "discoveries_static.glb")
    tris, n_img, sz, _ = export_glb(stat_buckets, stat_texs, out_stat)
    print(f"Exported discoveries_static.glb: {stat_cnt} discovery models, {tris:,} tris, {n_img} textures, {sz/1024:.1f} KB")

    # 2. Re-export a099aa.glb with NJD_EVAL_HIDE ignored so ALL 17 wandering discoveries are visible!
    wand_buckets, wand_texs = {}, {}
    wand_cnt = extract_discovery_meshes_from_mld(
        os.path.join(RAW_MLD_DIR, "a099aa.mld"),
        {"fldManshipD", "fldHakken2", "fldManshipA"},
        wand_buckets, wand_texs
    )
    out_wand = os.path.join(GLB_DIR, "a099aa.glb")
    wtris, wn_img, wsz, _ = export_glb(wand_buckets, wand_texs, out_wand)
    print(f"Re-exported a099aa.glb (unhidden): {wand_cnt} models, {wtris:,} tris, {wn_img} textures, {wsz/1024:.1f} KB")

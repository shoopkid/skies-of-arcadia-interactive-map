import json
import math
import os
import struct
import time
import numpy as np
import batch_convert as bc
import optimize_glbs_webp as opt

PROJECT_DIR = bc.PROJECT_DIR
RAW_MLD_DIR = bc.RAW_MLD_DIR
GLB_DIR = bc.GLB_DIR


def extract_filtered_objects(mld_paths, predicate):
    """Extract only objects matching predicate(obj_name, obj_id, px, py, pz) into one combined GLB bucket set."""
    prim_buckets = {}
    textures_by_name = {}
    extracted = []

    def get_bucket(tex_name, alpha_mode, double_sided):
        key = (tex_name, alpha_mode, double_sided)
        if key not in prim_buckets:
            prim_buckets[key] = {"pos": [], "norm": [], "uv": [], "idx": []}
        return prim_buckets[key]

    for stem, path in mld_paths:
        with open(path, "rb") as f:
            data = f.read()
        if len(data) < 24 or data[20:24] != b"NMLD":
            continue
        obj_total, obj_tbl_ptr, obj_tbl_eof, grnd_ptr, tex_arr_ptr = struct.unpack(">5I", data[:20])
        if obj_total == 0:
            continue
        obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total

        # Quick check if any object in this tile matches predicate
        matched_indices = []
        for oi in range(obj_total):
            off = obj_tbl_ptr + oi * obj_size
            if off + 104 > len(data):
                break
            ints = struct.unpack(">9I", data[off : off + 36])
            obj_id = ints[1]
            obj_name = data[off + 36 : off + 68].split(b"\x00")[0].decode("ascii", errors="ignore")
            px, py, pz = struct.unpack(">3f", data[off + 68 : off + 80])
            if predicate(obj_name, obj_id, px, py, pz):
                matched_indices.append((oi, ints, obj_name, obj_id))
        if not matched_indices:
            continue

        # Decode GVRs for this tile
        tile_texs = {}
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
                        img = bc.decode_gvr_bytes(data[gvr_cursor : gvr_cursor + sz])
                        if img is not None:
                            tile_texs[tname] = img
                            if tname not in textures_by_name:
                                textures_by_name[tname] = img
                    gvr_cursor += sz

        for oi, ints, obj_name, obj_id in matched_indices:
            off = obj_tbl_ptr + oi * obj_size
            px, py, pz, rx_deg, ry_deg, rz_deg, sx, sy, sz = struct.unpack(">9f", data[off + 68 : off + 104])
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
                bc.mat4_translate(px, py, pz)
                @ bc.mat4_rot_y(math.radians(ry_deg))
                @ bc.mat4_rot_x(math.radians(rx_deg))
                @ bc.mat4_rot_z(math.radians(rz_deg))
                @ bc.mat4_scale(sx, sy, sz)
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
                pp = plist_off
                cur_tex = None
                cur_alpha = "OPAQUE"
                while pp + 2 <= len(body):
                    phead = struct.unpack(">H", body[pp : pp + 2])[0]
                    ptype = phead & 0xFF
                    pflags = (phead >> 8) & 0xFF
                    if ptype == 0xFF:
                        break
                    elif ptype == 0x00 or (1 <= ptype <= 3):
                        pp += 2
                    elif ptype == 0x04:
                        plist_cache[pflags] = pp + 2
                        break
                    elif ptype == 0x05:
                        if pflags in plist_cache:
                            parse_plist(plist_cache[pflags])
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
                        if not has_uv or not cur_tex or cur_tex not in tile_texs:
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
                        extrema = tile_texs[cur_tex].getextrema()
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
                                    ui, vi_uv = struct.unpack(">hh", body[sp : sp + 4])
                                    u = ui / uv_div
                                    v = vi_uv / uv_div
                                    sp += 4
                                if has_vn and sp + 6 <= end_pp:
                                    sp += 6
                                if has_d8 and sp + 4 <= end_pp:
                                    sp += 4
                                if vi >= 2 and user_off:
                                    sp += user_off * 2
                                pos = vcache_pos.get(vidx)
                                norm = vcache_norm.get(vidx, (0.0, 1.0, 0.0))
                                if pos is not None:
                                    strip_verts.append((pos, norm, (u, v)))
                            for k in range(len(strip_verts) - 2):
                                v0, v1, v2 = strip_verts[k], strip_verts[k + 1], strip_verts[k + 2]
                                flip = (k % 2 == 1) ^ rev
                                tri = (v0, v2, v1) if flip else (v0, v1, v2)
                                base_idx = len(bucket["pos"])
                                for p_t, n_t, uv_t in tri:
                                    bucket["pos"].append(p_t)
                                    bucket["norm"].append(n_t)
                                    bucket["uv"].append(uv_t)
                                bucket["idx"].extend([base_idx, base_idx + 1, base_idx + 2])
                        pp = end_pp
                    else:
                        break

            def walk_node(node_off, parent_mat, depth=0):
                if depth > 64 or node_off + 52 > len(body):
                    return
                eflags, model_ptr = struct.unpack(">II", body[node_off : node_off + 8])
                tx, ty, tz = struct.unpack(">3f", body[node_off + 8 : node_off + 20])
                angx, angy, angz = struct.unpack(">3i", body[node_off + 20 : node_off + 32])
                nsx, nsy, nsz = struct.unpack(">3f", body[node_off + 32 : node_off + 44])
                child_ptr, sib_ptr = struct.unpack(">II", body[node_off + 44 : node_off + 52])

                mat = parent_mat.copy()
                if not (eflags & 0x01):
                    mat = mat @ bc.mat4_translate(tx, ty, tz)
                if not (eflags & 0x02):
                    mat = mat @ bc.mat4_rot_z(angz * (2.0 * math.pi / 65536.0))
                    mat = mat @ bc.mat4_rot_y(angy * (2.0 * math.pi / 65536.0))
                    mat = mat @ bc.mat4_rot_x(angx * (2.0 * math.pi / 65536.0))
                if not (eflags & 0x04):
                    mat = mat @ bc.mat4_scale(nsx, nsy, nsz)

                if model_ptr and not (eflags & 0x08) and model_ptr + 8 <= len(body):
                    vlist_ptr, plist_ptr = struct.unpack(">II", body[model_ptr : model_ptr + 8])
                    if vlist_ptr and vlist_ptr < len(body):
                        parse_vlist(vlist_ptr, mat)
                    if plist_ptr and plist_ptr < len(body):
                        parse_plist(plist_ptr)

                if child_ptr and not (eflags & 0x10) and child_ptr < len(body):
                    walk_node(child_ptr, mat, depth + 1)
                if sib_ptr and sib_ptr < len(body):
                    walk_node(sib_ptr, parent_mat, depth + 1)

            walk_node(0, world_mat)
            extracted.append((stem, obj_name, obj_id, round(px, 1), round(py, 1), round(pz, 1)))

    return prim_buckets, textures_by_name, extracted


def main():
    t0 = time.time()
    manifest = json.load(open(os.path.join(PROJECT_DIR, "tile_manifest.json"), encoding="utf-8"))
    base_tiles = manifest["base_tiles"]
    base_paths = [(s, os.path.join(RAW_MLD_DIR, s + ".mld")) for s in base_tiles if os.path.exists(os.path.join(RAW_MLD_DIR, s + ".mld"))]

    # 1. Export sky_rifts.glb (fldStorm1 with id < 900)
    print("1. Extracting sky_rifts.glb...")
    b_rifts, t_rifts, ex_rifts = extract_filtered_objects(
        base_paths, lambda nm, oid, x, y, z: nm == "fldStorm1" and oid < 900
    )
    out_rifts = os.path.join(GLB_DIR, "sky_rifts.glb")
    tris, n_img, sz, _ = bc.export_glb(b_rifts, t_rifts, out_rifts)
    old_sz, new_sz = opt.convert_glb_to_webp(out_rifts)
    print(f"   sky_rifts.glb: {len(ex_rifts)} clouds | {tris:,} tris | {n_img} tex | {old_sz/1024:.1f}KB -> {new_sz/1024:.1f}KB WebP")

    # 2. Export soltis_fleet.glb (fldGeneral with 3026 <= id <= 3032)
    print("2. Extracting soltis_fleet.glb...")
    b_fleet, t_fleet, ex_fleet = extract_filtered_objects(
        base_paths, lambda nm, oid, x, y, z: nm == "fldGeneral" and 3026 <= oid <= 3032
    )
    out_fleet = os.path.join(GLB_DIR, "soltis_fleet.glb")
    tris, n_img, sz, _ = bc.export_glb(b_fleet, t_fleet, out_fleet)
    old_sz, new_sz = opt.convert_glb_to_webp(out_fleet)
    print(f"   soltis_fleet.glb: {len(ex_fleet)} ships | {tris:,} tris | {n_img} tex | {old_sz/1024:.1f}KB -> {new_sz/1024:.1f}KB WebP")
    for row in ex_fleet:
        print("     ", row)

    # 3. Re-export affected terrain tiles (base + story variants currently in web/models)
    affected_stems = sorted(set(r[0] for r in ex_rifts) | set(r[0] for r in ex_fleet))
    # Also check story variants of affected grids!
    affected_grids = {s[:6] for s in affected_stems}
    existing_glbs = {os.path.splitext(fn)[0] for fn in os.listdir(GLB_DIR) if fn.startswith("fiel") and fn.endswith(".glb")}
    to_rebuild = sorted(s for s in existing_glbs if s[:6] in affected_grids)

    print(f"3. Re-exporting {len(to_rebuild)} affected terrain tiles (excluding sky rifts & Soltis fleet)...")
    for stem in to_rebuild:
        in_p = os.path.join(RAW_MLD_DIR, stem + ".mld")
        out_p = os.path.join(GLB_DIR, stem + ".glb")
        if not os.path.exists(in_p):
            continue
        buckets, texs, _ = bc.parse_mld(in_p, stem)
        tris, n_img, sz, _ = bc.export_glb(buckets, texs, out_p)
        old_sz, new_sz = opt.convert_glb_to_webp(out_p)
        print(f"   {stem:10s}: {tris:6,d} tris | {old_sz/1024:6.1f}KB -> {new_sz/1024:6.1f}KB WebP")

    print(f"ALL DONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

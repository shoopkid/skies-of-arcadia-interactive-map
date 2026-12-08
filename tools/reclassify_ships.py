import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from batch_convert import RAW_MLD_DIR, GLB_DIR, DATA_DIR, export_glb
from export_hidden_discoveries import extract_discovery_meshes_from_mld

with open(os.path.join(DATA_DIR, "location_tags.json"), encoding="utf-8") as f:
    tags = json.load(f)
with open(os.path.join(DATA_DIR, "markers.json"), encoding="utf-8") as f:
    markers = json.load(f)
with open(os.path.join(DATA_DIR, "wandering_paths.json"), encoding="utf-8") as f:
    paths = json.load(f)

ENEMY_NAMES = {
    "giant looper", "roc", "obispo", "alania", "piastol's ship", "ancient fish",
    "ixa'ness demons' ship", "daikokuya's ship", "black pirates", "valuan cruiser"
}

new_markers = []
new_tags = {}
new_paths = {}

# Keep non-ship entries untouched
for k, v in tags.items():
    if not (k.startswith("enemy_ship_") or k.startswith("npc_ship_")):
        new_tags[k] = v
for k, v in paths.items():
    if not (k.startswith("enemy_ship_") or k.startswith("npc_ship_")):
        new_paths[k] = v

enemy_obj_keys = set()  # (tile, obj_id)
npc_obj_keys = set()

for m in markers:
    if m["type"] not in ("enemy_ship", "npc_ship"):
        new_markers.append(m)
        continue
    old_key = f"{m['type']}_{m['obj_id']}_{m['tile']}"
    tag = dict(tags.get(old_key, {}))
    name_l = tag.get("name", "").strip().lower()

    is_enemy = name_l in ENEMY_NAMES
    new_type = "enemy_ship" if is_enemy else "npc_ship"
    new_key = f"{new_type}_{m['obj_id']}_{m['tile']}"

    # Clean up NPC ships that accidentally kept default 'boss_monster' category
    if not is_enemy and tag.get("category") == "boss_monster":
        tag["category"] = "merchant_npc"

    m_copy = dict(m)
    m_copy["type"] = new_type
    new_markers.append(m_copy)

    tag["type"] = new_type
    new_tags[new_key] = tag

    if old_key in paths:
        p_copy = dict(paths[old_key])
        p_copy["type"] = new_type
        p_copy["name"] = tag.get("name", p_copy.get("name", ""))
        new_paths[new_key] = p_copy

    if is_enemy:
        enemy_obj_keys.add((m["tile"], m["obj_id"]))
    else:
        npc_obj_keys.add((m["tile"], m["obj_id"]))

with open(os.path.join(DATA_DIR, "markers.json"), "w", encoding="utf-8") as f:
    json.dump(new_markers, f, indent=2, ensure_ascii=False)
with open(os.path.join(DATA_DIR, "location_tags.json"), "w", encoding="utf-8") as f:
    json.dump(new_tags, f, indent=2, ensure_ascii=False)
with open(os.path.join(DATA_DIR, "wandering_paths.json"), "w", encoding="utf-8") as f:
    json.dump(new_paths, f, indent=2, ensure_ascii=False)

print(f"Reclassified ships: {len(enemy_obj_keys)} Enemy/Boss/Bounty, {len(npc_obj_keys)} NPC/Merchant")

# Now re-export ships_enemy.glb and ships_npc.glb using exact (tile, obj_id) filtering!
import struct, math, numpy as np
from batch_convert import (
    decode_gvr_bytes, mat4_translate, mat4_scale, mat4_rot_x, mat4_rot_y, mat4_rot_z, nj_local_matrix
)

def export_filtered_ships(target_tile_ids, out_glb_name):
    global_buckets, global_textures = {}, {}
    tiles_needed = sorted({t for t, _ in target_tile_ids})
    count = 0
    for stem in tiles_needed:
        want_ids = {oid for t, oid in target_tile_ids if t == stem}
        p = os.path.join(RAW_MLD_DIR, stem + ".mld")
        with open(p, "rb") as f:
            data = f.read()
        obj_total, obj_tbl_ptr, obj_tbl_eof, _, tex_arr_ptr = struct.unpack(">5I", data[:20])
        obj_size = (obj_tbl_eof - obj_tbl_ptr) // obj_total

        # Decode GVRs for this tile
        local_gvr = {}
        if tex_arr_ptr and tex_arr_ptr + 4 <= len(data):
            tex_count = struct.unpack(">I", data[tex_arr_ptr:tex_arr_ptr+4])[0]
            gvr_c = data.find(b"GVRT", tex_arr_ptr)
            if gvr_c >= 16 and data[gvr_c-16:gvr_c-12] == b"GBIX": gvr_c -= 16
            if gvr_c != -1:
                for i in range(tex_count):
                    off = tex_arr_ptr + 4 + i * 44
                    if off + 44 > len(data): break
                    tn = data[off:off+36].split(b"\x00")[0].decode("ascii", errors="ignore").lower()
                    _, sz = struct.unpack(">II", data[off+36:off+44])
                    if gvr_c + sz <= len(data):
                        img = decode_gvr_bytes(data[gvr_c:gvr_c+sz])
                        if img is not None: local_gvr[tn] = img
                    gvr_c += sz

        def get_bucket(tk, am):
            k = (tk, am, True)
            if k not in global_buckets:
                global_buckets[k] = {"pos": [], "norm": [], "uv": [], "idx": []}
            return global_buckets[k]

        for oi in range(obj_total):
            off = obj_tbl_ptr + oi * obj_size
            ints = struct.unpack(">9I", data[off:off+36])
            oid = ints[1]
            nm = data[off+36:off+68].split(b"\x00")[0].decode("ascii", errors="ignore")
            if nm not in ("fldManshipE", "fldManshipF", "fldManshipA") or oid not in want_ids:
                continue
            px, py, pz, rxd, ryd, rzd, sx, sy, sz = struct.unpack(">9f", data[off+68:off+104])
            mptr = ints[5]
            if not mptr or mptr + 8 > len(data): continue
            _, eptr = struct.unpack(">II", data[mptr:mptr+8])
            orel, _, trel = struct.unpack(">III", data[eptr:eptr+12])
            njcm_off = eptr + orel if orel else 0
            njtl_off = eptr + trel if trel else 0
            if not njcm_off or data[njcm_off:njcm_off+4] != b"NJCM": continue
            ltex = []
            if njtl_off and data[njtl_off:njtl_off+4] == b"NJTL":
                sz_tl = struct.unpack(">I", data[njtl_off+4:njtl_off+8])[0]
                btl = data[njtl_off+8:njtl_off+8+sz_tl]
                ap, cnt = struct.unpack(">II", btl[:8])
                for ti in range(cnt):
                    np_ = struct.unpack(">I", btl[ap+ti*12:ap+ti*12+4])[0]
                    ltex.append(btl[np_:].split(b"\x00")[0].decode("ascii", errors="ignore").lower())
            if not ltex: continue

            wmat = (mat4_translate(px, py, pz) @ mat4_rot_y(math.radians(ryd))
                    @ mat4_rot_x(math.radians(rxd)) @ mat4_rot_z(math.radians(rzd)) @ mat4_scale(sx, sy, sz))
            sz_cm = struct.unpack(">I", data[njcm_off+4:njcm_off+8])[0]
            body = data[njcm_off+8:njcm_off+8+sz_cm]
            vpos, vnorm, pcache = {}, {}, {}
            had = False

            def pv(voff, mat):
                rm = mat[:3, :3]
                vp = voff
                while vp + 4 <= len(body):
                    vsz, vh = struct.unpack(">HH", body[vp:vp+4])
                    vt = vh & 0xFF
                    if vt == 0xFF or vp + 8 > len(body): break
                    nv, ioff = struct.unpack(">HH", body[vp+4:vp+8])
                    st = (vsz - 1) * 4 // nv if nv else 0
                    cur = vp + 8
                    for vi in range(nv):
                        vx, vy, vz = struct.unpack_from(">3f", body, cur)
                        pw = mat @ np.array([vx, vy, vz, 1.0])
                        vpos[ioff+vi] = (float(pw[0]), float(pw[1]), float(pw[2]))
                        if vt in (0x29, 0x2A, 0x2B, 0x2C) and st >= 24:
                            nx, ny, nz = struct.unpack_from(">3f", body, cur+12)
                            nw = rm @ np.array([nx, ny, nz])
                            nl = float(np.linalg.norm(nw))
                            if nl > 1e-6: nw /= nl
                            vnorm[ioff+vi] = (float(nw[0]), float(nw[1]), float(nw[2]))
                        else:
                            vnorm[ioff+vi] = (0.0, 1.0, 0.0)
                        cur += st
                    vp += 4 + vsz * 4

            def pp_fn(poff):
                nonlocal had
                pp = poff; ctex = None; calp = "OPAQUE"
                while pp + 2 <= len(body):
                    ph = struct.unpack(">H", body[pp:pp+2])[0]
                    pt = ph & 0xFF; pf = (ph >> 8) & 0xFF
                    if pt == 0xFF: break
                    elif pt == 0: pp += 2
                    elif pt == 4: pcache[pf] = pp + 2; break
                    elif pt == 5:
                        if pf in pcache: pp_fn(pcache[pf])
                        pp += 2
                    elif 1 <= pt <= 3: pp += 2
                    elif pt in (8, 9):
                        tid = struct.unpack(">H", body[pp+2:pp+4])[0] & 0x1FFF
                        ctex = ltex[tid] if tid < len(ltex) else None
                        pp += 4
                    elif 16 <= pt <= 31:
                        psz = struct.unpack(">H", body[pp+2:pp+4])[0]
                        if (pt & 1) and pp + 8 <= len(body):
                            _, ra = struct.unpack(">HH", body[pp+4:pp+8])
                            calp = "BLEND" if ((ra >> 8) & 0xFF) < 250 else "OPAQUE"
                        pp += 4 + psz * 2
                    elif 64 <= pt <= 76:
                        psz = struct.unpack(">H", body[pp+2:pp+4])[0]
                        ep = pp + 4 + psz * 2
                        huv = pt in (0x41,0x42,0x44,0x45,0x47,0x48,0x4A,0x4B)
                        if not huv or not ctex or ctex not in local_gvr:
                            pp = ep; continue
                        tk = f"{stem}_{ctex}"
                        if tk not in global_textures: global_textures[tk] = local_gvr[ctex]
                        sh = struct.unpack(">H", body[pp+4:pp+6])[0]
                        uoff = (sh >> 14) & 3; ns = sh & 0x3FFF
                        udiv = 1023.0 if pt in (0x42,0x45,0x48,0x4B) else 255.0
                        hvn = pt in (0x43,0x44,0x45); hd8 = pt in (0x46,0x47,0x48)
                        ua = bool(pf & 8)
                        ea = calp
                        ex = local_gvr[ctex].getextrema()
                        if ex[3][0] < 255: ea = "BLEND" if (ua or ex[3][0] > 0) else "MASK"
                        elif ua: ea = "BLEND"
                        b = get_bucket(tk, ea)
                        sp = pp + 6
                        for _ in range(ns):
                            if sp + 2 > ep: break
                            sl = struct.unpack(">h", body[sp:sp+2])[0]; sp += 2
                            rev = sl < 0; cnt_s = abs(sl); sv = []
                            for vi in range(cnt_s):
                                if sp + 2 > ep: break
                                vidx = struct.unpack(">H", body[sp:sp+2])[0]; sp += 2
                                u = v = 0.0
                                if huv and sp + 4 <= ep:
                                    ur, vr = struct.unpack(">hh", body[sp:sp+4]); sp += 4
                                    u, v = ur/udiv, vr/udiv
                                if hvn: sp += 6
                                if hd8: sp += 4
                                if vi >= 2 and uoff: sp += uoff * 2
                                sv.append((vidx, u, v))
                            bi = len(b["pos"])
                            if any(vidx not in vpos for vidx, _, _ in sv): continue
                            for vidx, u, v in sv:
                                b["pos"].append(vpos[vidx]); b["norm"].append(vnorm.get(vidx,(0,1,0))); b["uv"].append((u,v))
                            for k in range(len(sv)-2):
                                i0, i1, i2 = bi+k, bi+k+1, bi+k+2
                                b["idx"].extend([i0,i2,i1] if ((k%2==1)^rev) else [i0,i1,i2])
                                had = True
                        pp = ep
                    elif 32 <= pt <= 35:
                        psz = struct.unpack(">H", body[pp+2:pp+4])[0]; pp += 4 + psz * 2
                    else: break

            def walk(rel, pm):
                if rel + 52 > len(body): return
                ev, mp, lx, ly, lz, ax, ay, az, lsx, lsy, lsz, ch, sb = struct.unpack(">II3f3i3fII", body[rel:rel+52])
                cm = pm @ nj_local_matrix(ev, lx, ly, lz, ax, ay, az, lsx, lsy, lsz)
                if mp and mp + 24 <= len(body):
                    vl, pl = struct.unpack(">II", body[mp:mp+8])
                    if vl: pv(vl, cm)
                    if pl: pp_fn(pl)
                if ch: walk(ch, cm)
                if sb: walk(sb, pm)

            walk(0, wmat)
            if had: count += 1

    tris, ntex, sz, _ = export_glb(global_buckets, global_textures, os.path.join(GLB_DIR, out_glb_name))
    print(f"Rebuilt {out_glb_name}: {count} models, {tris:,} tris, {ntex} tex, {sz/1024:.1f} KB")

export_filtered_ships(enemy_obj_keys, "ships_enemy.glb")
export_filtered_ships(npc_obj_keys, "ships_npc.glb")

#!/usr/bin/env python3
"""Convert a 3D-scan .glb (glTF Y-up) into a ROS map.pgm + map.yaml for map_server/AMCL.
Usage: python3 -I tools/glb_to_map.py scan.glb maps/ map [--free x0,y0,x1,y1 ...]
--free marks a rectangle (map frame, m) as free, e.g. the coloured squares, which are floor mats.
Needs numpy, scipy, pillow. Obstacles = surface 0.08-1.2 m above the levelled floor."""
import json, struct
import numpy as np
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
def load(path):
    d = open(path, 'rb').read()
    cl, = struct.unpack('<I', d[12:16]); j = json.loads(d[20:20 + cl])
    o = 20 + cl; bl, = struct.unpack('<I', d[o:o + 4]); bin_ = d[o + 8:o + 8 + bl]
    def acc(i):
        a = j['accessors'][i]; bv = j['bufferViews'][a['bufferView']]
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        n = NC[a['type']]; dt = np.dtype(CT[a['componentType']])
        stride = bv.get('byteStride', 0)
        if stride and stride != dt.itemsize * n:
            raw = np.frombuffer(bin_, np.uint8, a['count'] * stride, off).reshape(-1, stride)[:, :dt.itemsize * n]
            return np.frombuffer(raw.tobytes(), dt).reshape(-1, n)
        return np.frombuffer(bin_, dt, a['count'] * n, off).reshape(-1, n) if n > 1 else np.frombuffer(bin_, dt, a['count'], off)
    out = []
    for m in j['meshes']:
        for p in m['primitives']:
            v = acc(p['attributes']['POSITION']).astype(np.float64)
            uv = acc(p['attributes']['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in p['attributes'] else None
            f = acc(p['indices']).astype(np.int64).reshape(-1, 3)
            img = None
            if 'material' in p:
                mat = j['materials'][p['material']]
                t = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
                if t is not None:
                    im = j['images'][j['textures'][t['index']]['source']]
                    bv = j['bufferViews'][im['bufferView']]
                    img = bin_[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']]
            # glTF Y-up -> ROS Z-up: x=gx, y=-gz, z=gy
            v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
            out.append((v, f, uv, img))
    return out
def sample(v, f, uv=None, step=0.02):
    """Uniform-ish surface samples on all triangles (spacing ~step)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.ceil(area / (step * step))).astype(np.int64)
    idx = np.repeat(np.arange(len(f)), n)
    r1 = np.sqrt(np.random.rand(len(idx))); r2 = np.random.rand(len(idx))
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
    p = w0[:, None] * a[idx] + w1[:, None] * b[idx] + w2[:, None] * c[idx]
    q = None
    if uv is not None:
        q = w0[:, None] * uv[f[idx, 0]] + w1[:, None] * uv[f[idx, 1]] + w2[:, None] * uv[f[idx, 2]]
    return p, q


def main():
    import argparse, os
    from PIL import Image
    from scipy import ndimage as nd
    ap = argparse.ArgumentParser()
    ap.add_argument('glb'); ap.add_argument('out'); ap.add_argument('name')
    ap.add_argument('--free', action='append', default=[], help='x0,y0,x1,y1 rectangle forced free')
    ap.add_argument('--keep-m', type=float, default=0.25,
                    help='occupied cells farther than this from the court floor (outside clutter) become unknown')
    a = ap.parse_args(); glb, out, name = a.glb, a.out, a.name
    np.random.seed(0)
    P = np.concatenate([sample(v, f, step=0.03)[0] for v, f, _, _ in load(glb)])
    z = P[:, 2]; hist, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.02, 0.02))
    z0 = e[np.argmax(hist)] + 0.01
    m = np.abs(z - z0) < 0.08
    for _ in range(4):
        A = np.c_[P[m, 0], P[m, 1], np.ones(m.sum())]
        c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
        h = z - (P[:, :2] @ c[:2] + c[2]); m = np.abs(h) < 0.04
    res = 0.05; pad = 0.5
    mn = np.floor((P[:, :2].min(0) - pad) / res) * res
    ij = ((P[:, :2] - mn) / res).astype(int); W, H = ij.max(0) + 1 + int(pad / res)
    def count(mask):
        g = np.zeros((H, W), int); np.add.at(g, (ij[mask, 1], ij[mask, 0]), 1); return g
    band = (h > 0.08) & (h < 1.2)
    floor = count(np.abs(h) < 0.06) > 0
    cb = count(band); obst = cb >= 2
    obst = nd.binary_opening(obst, np.ones((2, 2))) | (nd.binary_dilation(obst) & obst & (cb >= 6))
    free = nd.binary_closing(floor, np.ones((3, 3)), iterations=2) | floor
    free = nd.binary_fill_holes(free) & ~obst
    lab, n = nd.label(free); sizes = nd.sum(free, lab, range(1, n + 1)); free = lab == (1 + np.argmax(sizes))
    for rect in a.free:
        x0, y0, x1, y1 = [float(v) for v in rect.split(',')]
        i0, j0 = ((np.array([x0, y0]) - mn) / res).astype(int); i1, j1 = ((np.array([x1, y1]) - mn) / res).astype(int)
        obst[j0:j1 + 1, i0:i1 + 1] = False; free[j0:j1 + 1, i0:i1 + 1] = True
    # Court only: keep obstacles within --keep-m of the court's free floor (walls, obstacles). Clutter scanned
    # outside the walls becomes unknown: as a big occupied blob it gives AMCL false matches once it drifts.
    keep = nd.binary_dilation(free, iterations=max(1, int(round(a.keep_m / res))))
    obst &= keep
    obst |= nd.binary_fill_holes(obst) & ~free   # solid obstacles (e.g. a box whose inside was not scanned)
    grid = np.full((H, W), 205, np.uint8); grid[free] = 254; grid[obst] = 0
    Image.fromarray(grid[::-1]).save(os.path.join(out, name + '.pgm'))
    with open(os.path.join(out, name + '.yaml'), 'w') as fo:
        fo.write('image: %s.pgm\nmode: trinary\nresolution: %.3f\norigin: [%.3f, %.3f, 0.0]\nnegate: 0\n'
                 'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (name, res, mn[0], mn[1]))
    print('%dx%d cells, origin %s' % (W, H, mn))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
check_static -- look at what the static layer found, on a clean aerial image.

Background: the per-pixel median of a capture's frames (moving cars vanish,
parked ones stay).  On it:
  white circle  + L#  = a parked car you confirmed earlier (analysis results.json)
  green diamond + S#  = static-layer find that matches one of them (within --radius m)
  orange diamond + S# = static-layer find that matches none: look at it --
                        an unlabeled real car, or a false alarm (roof, ground)?
  red circle          = a confirmed parked car the static layer missed
  grey circle         = a confirmed car inside the edge band (not reported, not scored)
  dashed frame        = the edge band (STATIC_EDGE_PX): same rule as track_live

Usage:
  python3 check_static.py STATIC_CSV RESULTS_JSON CAPTURE_NPZ OUT_PNG [--radius 5]
e.g.
  python3 check_static.py /root/halo/v2_results/find_any/static.csv \\
      /root/halo/v2_results/analysis/results.json \\
      /root/halo/v2_results/capture_v218.npz /root/halo/v2_results/find_any/static_check.png
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402


def greedy_pairs(found, truth, radius):
    """-> {found index: truth index} one-to-one within radius."""
    pairs = {}
    if not len(found) or not len(truth):
        return pairs
    F, T = np.asarray(found, float), np.asarray(truth, float)
    D = np.hypot(F[:, None, 0] - T[None, :, 0], F[:, None, 1] - T[None, :, 1])
    used = set()
    for k in np.argsort(D, axis=None):
        i, j = divmod(int(k), D.shape[1])
        if D[i, j] > radius:
            break
        if i in pairs or j in used:
            continue
        pairs[i] = j
        used.add(j)
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description='draw static-layer finds vs confirmed parked cars')
    ap.add_argument('static_csv')
    ap.add_argument('results_json')
    ap.add_argument('capture_npz')
    ap.add_argument('out_png')
    ap.add_argument('--radius', type=float, default=5.0)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    from PIL import Image, ImageDraw

    with open(a.static_csv) as f:
        found = [(float(r['x']), float(r['y']), float(r['score'])) for r in csv.DictReader(f)]
    with open(a.results_json) as f:
        lab = json.load(f).get('parked_xy') or []
    cap = np.load(a.capture_npz)
    pose = np.asarray(cap['pose'], float)
    bg = np.median(cap['rgb'], axis=0).astype(np.uint8)      # moving cars vanish
    lab = [xy for xy in lab if hc.in_view(xy[0], xy[1], pose)]
    E = hc.STATIC_EDGE_PX
    inner = [j for j, xy in enumerate(lab) if hc.in_view(xy[0], xy[1], pose, margin=E)]
    pairs_in = greedy_pairs([f[:2] for f in found], [lab[j] for j in inner], a.radius)
    pairs = {i: inner[k] for i, k in pairs_in.items()}
    hit_lab = set(pairs.values())

    S, TOP = 2, 44                         # draw at 2x; caption ABOVE the image
    im = Image.new('RGB', (hc.W * S, hc.H * S + TOP), (20, 22, 26))
    im.paste(Image.fromarray(bg).resize((hc.W * S, hc.H * S), Image.NEAREST), (0, TOP))
    d = ImageDraw.Draw(im)
    for k in range(0, hc.W * S, 16):       # dashed edge band
        for yy in (TOP + E * S, TOP + (hc.H - E) * S):
            d.line([k, yy, k + 8, yy], fill=(200, 200, 200), width=1)
    for k in range(TOP, TOP + hc.H * S, 16):
        for xx in (E * S, (hc.W - E) * S):
            d.line([xx, k, xx, k + 8], fill=(200, 200, 200), width=1)
    for j, (x, y) in enumerate(lab):
        u, v = hc.ground_to_pixel(x, y, pose)
        u, v = u * S, v * S + TOP
        col = ((150, 150, 150) if j not in inner else
               (255, 255, 255) if j in hit_lab else (255, 50, 50))
        d.ellipse([u - 14, v - 14, u + 14, v + 14], outline=col, width=3)
        d.text((u - 14, v + 15), f'L{j + 1}', fill=col)
    unmatched = []
    for i, (x, y, sc) in enumerate(found):
        u, v = hc.ground_to_pixel(x, y, pose)
        u, v = u * S, v * S + TOP
        ok = i in pairs
        col = (60, 230, 90) if ok else (255, 150, 30)
        d.polygon([(u, v - 11), (u + 11, v), (u, v + 11), (u - 11, v)], outline=col, width=3)
        d.text((u + 13, v - 7), f'S{i + 1}', fill=col)
        if not ok:
            unmatched.append((i + 1, x, y, sc))
    d.text((10, 6), f'static layer: {len(found)} finds, {len(pairs)} match the {len(inner)} '
                    f'confirmed parked cars inside the edge band (+-{a.radius:g} m)',
           fill=(235, 235, 235))
    d.text((10, 24), 'white L = found   red L = missed   grey L = in edge band (not scored)   '
                     'green S = matches   orange S = matches nothing: check by eye',
           fill=(160, 165, 175))
    os.makedirs(os.path.dirname(os.path.abspath(a.out_png)) or '.', exist_ok=True)
    im.save(a.out_png)
    print(f'图: {a.out_png}')
    print(f'静态层报出 {len(found)} 处, 其中 {len(pairs)} 处对上你确认过的停放车 (±{a.radius:g} m)')
    print(f'确认过的 {len(lab)} 辆里 {len(lab) - len(inner)} 辆在画面边缘一圈 (灰圈, 不报也不评), '
          f'评分只算里面的 {len(inner)} 辆')
    print(f'漏掉的确认车 (红圈): {len(inner) - len(hit_lab)} 辆')
    print(f'没对上的报出 (橙色, 请看图判断是"没标到的真车"还是"误报"): {len(unmatched)} 处')
    for k, x, y, sc in unmatched:
        print(f'   S{k:<3d} ({x:7.1f}, {y:7.1f})   分数 {sc:.2f}')


if __name__ == '__main__':
    main()

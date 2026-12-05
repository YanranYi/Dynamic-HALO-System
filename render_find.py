#!/usr/bin/env python3
"""
render_find -- one picture of a find run: both layers on the real aerial view.

Background: per-pixel median of a capture's frames (moving cars vanish, the
city stays).  On it, at one moment of the run:
  green box + arrow = a MOVING car the dynamic layer tracks (arrow = 2 s ahead)
  cyan diamond      = a PARKED car the static layer found

Usage:
  python3 render_find.py RUN_DIR CAPTURE_NPZ OUT_PNG [--t SECONDS]
e.g.
  python3 render_find.py /root/halo/v2_results/find_any \\
      /root/halo/v2_results/capture_v218.npz /root/halo/v2_results/find_any/find_view.png
RUN_DIR is a track_live --out folder (tracks.csv + static.csv).  Without --t,
the moment with the most tracked cars in the last third of the run is used.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_core as hc   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description='both layers of a find run on the aerial view')
    ap.add_argument('run_dir')
    ap.add_argument('capture_npz')
    ap.add_argument('out_png')
    ap.add_argument('--t', type=float, default=None)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    from PIL import Image, ImageDraw, ImageFont

    with open(os.path.join(a.run_dir, 'tracks.csv')) as f:
        rows = [r for r in csv.DictReader(f)]
    static = []
    sp = os.path.join(a.run_dir, 'static.csv')
    if os.path.exists(sp):
        with open(sp) as f:
            static = [(float(r['x']), float(r['y'])) for r in csv.DictReader(f)]
    ts = np.array(sorted({float(r['t']) for r in rows}))
    if not len(ts):
        raise SystemExit('tracks.csv 是空的')
    if a.t is None:
        late = ts[ts >= ts[0] + 2 * (ts[-1] - ts[0]) / 3]
        cnt = {t: sum(1 for r in rows if float(r['t']) == t) for t in late}
        t = max(cnt, key=cnt.get)
    else:
        t = float(ts[np.argmin(np.abs(ts - a.t))])
    moving = [r for r in rows if float(r['t']) == t]

    cap = np.load(a.capture_npz)
    pose = np.asarray(cap['pose'], float)
    bg = np.median(cap['rgb'], axis=0).astype(np.uint8)
    S, TOP = 2, 56
    im = Image.new('RGB', (hc.W * S, hc.H * S + TOP), (24, 26, 30))
    im.paste(Image.fromarray(bg).resize((hc.W * S, hc.H * S), Image.LANCZOS), (0, TOP))
    d = ImageDraw.Draw(im, 'RGBA')
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
        small = ImageFont.truetype('DejaVuSans.ttf', 18)
    except OSError:
        font = small = ImageFont.load_default()

    def px(x, y):
        u, v = hc.ground_to_pixel(x, y, pose)
        return u * S, v * S + TOP

    CYAN, GREEN = (40, 220, 245), (70, 235, 100)
    for x, y in static:
        u, v = px(x, y)
        pts = [(u, v - 16), (u + 16, v), (u, v + 16), (u - 16, v)]
        d.polygon(pts, fill=CYAN + (80,))
        try:
            d.polygon(pts, outline=CYAN, width=4)
        except TypeError:                       # Pillow < 9.1: no width for polygons
            d.line(pts + pts[:1], fill=CYAN, width=4)
    for r in moving:
        x, y = float(r['x']), float(r['y'])
        vx, vy = float(r['vx']), float(r['vy'])
        u, v = px(x, y)
        u2, v2 = px(x + 2.0 * vx, y + 2.0 * vy)
        d.line([u, v, u2, v2], fill=GREEN, width=4)
        d.ellipse([u2 - 5, v2 - 5, u2 + 5, v2 + 5], fill=GREEN)
        d.rectangle([u - 17, v - 17, u + 17, v + 17], outline=GREEN, width=4)
    d.text((14, 6), f'"find a car"  ->  {len(moving)} moving (dynamic layer)   +   '
                    f'{len(static)} parked (static layer)', font=font, fill=(240, 240, 240))
    d.text((14, 32), 'green box + arrow = moving car, tracked (arrow: 2 s ahead)      '
                     'cyan diamond = parked car, static layer', font=small, fill=(175, 180, 190))
    os.makedirs(os.path.dirname(os.path.abspath(a.out_png)) or '.', exist_ok=True)
    im.save(a.out_png)
    print(f'图: {a.out_png}   (t = {t:.1f} s, 在动 {len(moving)} 辆, 停着 {len(static)} 处)')


if __name__ == '__main__':
    main()

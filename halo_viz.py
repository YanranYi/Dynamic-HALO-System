"""
halo_viz -- drawing only, no ROS.

topdown()  a bird's-eye view of the camera footprint, for the GIF
annotate() the camera frame with tracks drawn on it, for the RViz image panel

Warnings are the tuples TrackerCore returns:
  (t, id_a, id_b, ttc, dmin, ax, ay, bx, by)
"""
import numpy as np

import halo_core as hc

GREEN = (60, 220, 90)
RED = (255, 70, 40)
WHITE = (255, 255, 255)
YELLOW = (215, 190, 40)
CYAN = (40, 215, 240)


def _label(t):
    sc = t.cls_score
    if sc is None:
        return f'#{t.id} {t.speed:.1f}'
    return f'#{t.id} car{100 * sc:.0f} {t.speed:.1f}'


def topdown(pose, live, warn, gt_xy, W_img=900, H_img=680, static=()):
    """Footprint (yellow), true vehicles (white circles), tracks (boxes + arrows)."""
    from PIL import Image, ImageDraw
    px, py, pz = float(pose[0]), float(pose[1]), float(pose[2])
    hx = (hc.H / 2) * pz / hc.FY        # half footprint along ros_x (rows)
    hy = (hc.W / 2) * pz / hc.FX        # half footprint along ros_y (columns)
    mx, my = hx * 1.12, hy * 1.12

    def xy(x, y):
        return ((py + my - y) / (2 * my) * W_img, (px + mx - x) / (2 * mx) * H_img)

    im = Image.new('RGB', (W_img, H_img), (22, 24, 28))
    d = ImageDraw.Draw(im)
    a, b = xy(px + hx, py + hy)
    c, e = xy(px - hx, py - hy)
    d.rectangle([min(a, c), min(b, e), max(a, c), max(b, e)], outline=YELLOW, width=3)
    for g in np.asarray(gt_xy, float).reshape(-1, 2):
        u, v = xy(g[0], g[1])
        d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=WHITE, width=2)
    hot = {w[1] for w in warn} | {w[2] for w in warn}
    for w in warn:
        u0, v0 = xy(w[5], w[6])
        u1, v1 = xy(w[7], w[8])
        d.line([u0, v0, u1, v1], fill=RED, width=3)
        d.text(((u0 + u1) / 2, (v0 + v1) / 2), f'{w[3]:.1f}s / {w[4]:.1f}m', fill=(255, 150, 90))
    for s_ in static or ():                     # static layer: cyan diamonds
        u, v = xy(s_['x'], s_['y'])
        d.polygon([(u, v - 12), (u + 12, v), (u, v + 12), (u - 12, v)], outline=CYAN, width=3)
    for t in live:
        u, v = xy(t.pos[0], t.pos[1])
        col = RED if t.id in hot else GREEN
        d.rectangle([u - 11, v - 11, u + 11, v + 11], outline=col, width=3)
        if t.speed > 0.3:
            u2, v2 = xy(t.pos[0] + t.vel[0] * 2.5, t.pos[1] + t.vel[1] * 2.5)
            d.line([u, v, u2, v2], fill=WHITE, width=2)
            d.ellipse([u2 - 3, v2 - 3, u2 + 3, v2 + 3], fill=WHITE)
        d.text((u + 14, v - 6), _label(t), fill=col)
    d.text((12, 10), f'drone {px:.0f},{py:.0f} @ {pz:.0f}m   tracks {len(live)}   '
                     f'true {len(np.asarray(gt_xy).reshape(-1, 2))}   warn {len(warn)}',
           fill=(235, 235, 235))
    d.text((12, 26), 'white circle = true vehicle   green box = tracked (moving)   '
                     'red = conflict predicted   cyan diamond = static layer (parked)',
           fill=(150, 155, 165))
    return im


def annotate(rgb, live, warn, gt_xy, pose):
    """Tracks drawn on the camera frame; returns a new uint8 H x W x 3 array."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.array(rgb, dtype=np.uint8, copy=True))
    d = ImageDraw.Draw(im)
    half = max(6.0, 8.0 * hc.FX / max(float(pose[2]), 1.0))       # an 8 m box

    def uv(x, y):
        u, v = hc.ground_to_pixel(x, y, pose)
        return float(u), float(v)

    for g in np.asarray(gt_xy, float).reshape(-1, 2):
        u, v = uv(g[0], g[1])
        if 0 <= u < hc.W and 0 <= v < hc.H:
            r = half * 0.55
            d.ellipse([u - r, v - r, u + r, v + r], outline=WHITE, width=1)
    hot = {w[1] for w in warn} | {w[2] for w in warn}
    for w in warn:
        ua, va = uv(w[5], w[6])
        ub, vb = uv(w[7], w[8])
        d.line([ua, va, ub, vb], fill=RED, width=2)
        d.text(((ua + ub) / 2, (va + vb) / 2), f'{w[3]:.1f}s/{w[4]:.0f}m', fill=(255, 170, 110))
    for t in live:
        u, v = uv(t.pos[0], t.pos[1])
        col = RED if t.id in hot else GREEN
        d.rectangle([u - half, v - half, u + half, v + half], outline=col, width=2)
        if t.speed > 0.3:
            u2, v2 = uv(t.pos[0] + t.vel[0] * 2.0, t.pos[1] + t.vel[1] * 2.0)
            d.line([u, v, u2, v2], fill=WHITE, width=2)
            d.ellipse([u2 - 2, v2 - 2, u2 + 2, v2 + 2], fill=WHITE)
        d.text((u + half + 2, v - half), _label(t), fill=col)
    d.text((6, 6), f'{len(live)} tracked   {len(warn)} conflict warnings', fill=(255, 255, 0))
    return np.asarray(im, dtype=np.uint8)

"""Pictures of the grasp bank's saved hand-over states (grasps.py), and where on the mug each grasp holds it.

Each saved state is put back into its plant's scene (no physics step) and drawn close up from the side and from above.
For every grasp it also measures, in the mug's own frame (origin at its base, handle on -x):
  height  -> cm above the mug's base of the point between the two fingers
  offset  -> cm between the mug's axis and the line through the two fingers (0 = the fingers close across the centre)
  angle   -> deg around the mug of that point (180 = on the handle's side)
and prints plain's failure rate by each, over the whole bank.

-> results/grasp-views/<bank>/sheet.png: top rows the grasps plain failed with the narrowest finger opening, bottom
   rows grasps it watered (random), each tile side | top, captioned with unit, opening, height, offset, plain's result.
-> results/grasp-views/<bank>/grasps.csv: the measures for every grasp.

Needs the bank locally (results/<bank>/<model>/*.pkl; download worldmodel/<bank>/ from the Hub).

Usage: ./run grasp-views                      the sheet + the table, grasps-train
       ./run grasp-views right-0-17 left-0-4  the sheet for these grasps only
"""
import csv
import os
import pickle
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

import evaluate as ev

BANK = os.environ.get("BANK", "grasps-train")
MODEL = os.environ.get("MODEL", "libero-4s-dart-full-xxl-sd-rel-b64-dagger1")
ROOT = Path(__file__).parent / "results"
N = 8             # tiles per group on the sheet
SIZE = 300        # px per view
DISTANCE = 0.30   # m, camera to the mug
SEED = 0          # which random watered grasps are shown


def fingers(m, d):
    """World positions (2, 3) of the two fingertip pads (where the fingers touch the mug)."""
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    ids = [i for i, n in enumerate(names) if n and ("finger_joint1_tip" in n or "finger_joint2_tip" in n)]
    assert len(ids) == 2, f"fingertip bodies: {[names[i] for i in ids]}"
    return d.xpos[ids].copy()


def measure(e):
    """Where the grasp holds the mug, in the mug's frame: height cm, offset cm, angle deg (see the docstring)."""
    pos, rot, _ = ev.mug_pose(e)
    f = rot.inv().apply(fingers(e.sim.model._model, e.sim.data._data) - pos)  # fingers in the mug frame
    mid, u = f.mean(0), f[1, :2] - f[0, :2]
    u /= np.linalg.norm(u)
    offset = abs(u[0] * f[0, 1] - u[1] * f[0, 0])  # distance from the axis (0, 0) to the fingers' line, in the mug's xy
    return 100 * mid[2], 100 * offset, np.degrees(np.arctan2(mid[1], mid[0])) % 360


def put(env, g):
    """Set the saved state into env (no step)."""
    m, d = env.env.sim.model._model, env.env.sim.data._data
    mujoco.mj_setState(m, d, g["mj"], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)


def views(env, renderer):
    """Close-up side and top views of the mug (H, 2W, 3) BGR."""
    pos = ev.mug_pose(env.env)[0]
    cam = mujoco.MjvCamera()
    out = []
    for azimuth, elevation in ((180, -15), (180, -80)):  # from the robot's side; from above
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = pos + [0, 0, 0.05], DISTANCE, azimuth, elevation
        renderer.update_scene(env.env.sim.data._data, cam)
        out.append(renderer.render()[:, :, ::-1].copy())
    return np.hstack(out)


def tile(env, renderer, name, g, r):
    img = views(env, renderer)
    color = (90, 200, 90) if g["plain"]["watered"] else (80, 80, 230)
    for i, line in enumerate([f"{name}  plain {'watered' if g['plain']['watered'] else 'FAILED'}",
                              f"opening {100 * g['egp']['width']:.1f} cm  height {r[0]:.1f} cm",
                              f"offset {r[1]:.1f} cm  angle {r[2]:.0f} deg"]):
        cv2.putText(img, line, (6, 18 + 18 * i), 0, 0.5, color, 1, cv2.LINE_AA)
    return img


def rates(rows, key, edges):
    f = np.array([r["failed"] for r in rows])
    x = np.array([r[key] for r in rows])
    print(f"  {key}:")
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi)
        if s.any():
            print(f"    {lo:6.1f} .. {hi:6.1f}: {s.sum():5d} grasps, plain fails {f[s].mean():.0%}")


def main():
    folder = ROOT / BANK / MODEL
    assert folder.is_dir(), f"no grasp bank at {folder}: download worldmodel/{BANK}/ from the Hub"
    out = ROOT / "grasp-views" / BANK
    out.mkdir(parents=True, exist_ok=True)
    bank = {p.stem: pickle.loads(p.read_bytes()) for p in sorted(folder.glob("*.pkl"))}
    renderers = {}  # one per plant: each plant's scene is its own model
    rows = []
    for name, g in bank.items():  # measure every grasp
        env = ev.scene(g["plant"])
        put(env, g)
        h, o, a = measure(env.env)
        rows.append(dict(unit=name, plant=g["plant"], failed=int(not g["plain"]["watered"]),
                         opening_cm=round(100 * float(g["egp"]["width"]), 2), height=round(h, 2), offset=round(o, 2),
                         angle=round(a, 1)))
    with open(out / "grasps.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} grasps, plain fails {np.mean([r['failed'] for r in rows]):.0%}; by where it holds the mug:")
    rates(rows, "height", [-5, 2, 4, 6, 8, 10, 20])
    rates(rows, "offset", [0, 0.5, 1, 1.5, 2, 3, 10])
    rates(rows, "angle", [0, 45, 135, 225, 315, 361])
    rates(rows, "opening_cm", [0, 4.5, 5, 5.5, 10])

    if sys.argv[1:]:
        groups = [[n for n in sys.argv[1:] if n in bank]]
    else:
        failed = sorted((r for r in rows if r["failed"]), key=lambda r: r["opening_cm"])[:N]
        watered = [r for r in rows if not r["failed"]]
        pick = np.random.default_rng(SEED).choice(len(watered), N, replace=False)
        groups = [[r["unit"] for r in failed], [watered[i]["unit"] for i in pick]]
    by = {r["unit"]: r for r in rows}
    sheet = []
    for names in groups:
        tiles = []
        for name in names:
            g = bank[name]
            env = ev.scene(g["plant"])
            put(env, g)
            if g["plant"] not in renderers:
                renderers[g["plant"]] = mujoco.Renderer(env.env.sim.model._model, SIZE, SIZE)
            tiles.append(tile(env, renderers[g["plant"]], name, g, (by[name]["height"], by[name]["offset"], by[name]["angle"])))
        for i in range(0, len(tiles), 2):  # two tiles (four views) per row
            row = tiles[i:i + 2] + [np.zeros_like(tiles[0])] * (2 - len(tiles[i:i + 2]))
            sheet.append(np.hstack(row))
    cv2.imwrite(str(out / "sheet.png"), np.vstack(sheet))
    print(f"-> {out / 'sheet.png'}, {out / 'grasps.csv'}")


if __name__ == "__main__":
    main()

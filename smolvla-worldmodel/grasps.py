"""Grasp bank: the plain policy grasps and lifts the mug, and the sim is saved at the replan where the pour benchmark
hands over to the arm under test; then plain keeps pouring, which labels the grasp with plain's outcome from it.
Any later run can then pour from these exact states: no grasp phase, no wasted non-carried trial, every arm pours
from the identical state, and training can pick grasps by plain's label (e.g. more of those it failed).

Per carried trial -> results/grasps-<bank>/<model>/<unit>.pkl (see bank.save(); "plain": the label; bank.py pours from them), beside pour's
<unit>.json (the whole trial; a unit with a json and no pkl was not carried). The label is one sample: plain's pour
is random (SmolVLA's noise). Each grasp is reloaded into the env right after, and a fixed chunk
run from both the in-memory state and the reloaded file: reload_mm (gripper or any droplet, 0 = exact) in the pkl and
on the unit's line.

Two banks (GRASPS):
  bench (default): the pour benchmark's trials, same names and seeds (SPOTS, SEED as pour-*), pairs with its tables
                   -> grasps[-s<seed>][-spots<spots>]
  train:           random training-style starts (as dsrl.py's), new seeds -> grasps-train

Usage: ./run grasps [--jobs 22]                   bench bank, spots 5-8, seed set 0
       SEED=10000 ./run grasps [--jobs 22]        another seed set
       GRASPS=train ./run grasps [--jobs 22]      training bank
"""
import json
import os
import pickle

import numpy as np

import pour  # noqa: F401 (patches evaluate and cheat: pour-only trials, old rules by default); this file patches on top
import cheat
import evaluate as ev
from bank import load, save  # the state saved and reloaded

BANK = os.environ.get("GRASPS", "bench")  # env var so the workers see it
TRAIN_SEED = 100_000    # train bank seeds: none of eval (< 30_000), judge, DSRL training (40_000-65_000) or starts (70_000+)
TRAIN_TRIALS = 900      # train bank trials per plant (~75% carried: ~2,000 grasps)
AREA = ((-24.0, 14.0), (27.0, 30.0))  # cm: random mug starts, as dsrl.py (importing it would patch evaluate)
KEEP_OUT = 4.0          # cm from spots 5-8, the benchmark's unseen spots
CHECK_STEPS = ev.N_ACTION_STEPS  # actions run from the saved and the reloaded state to compare them

_act, _reset, _run_unit = ev.act, ev.reset, ev.run_unit
_g = {}  # this process's running trial: the saved grasp and the in-memory check


def random_start(rng):
    """A mug start (cm) in AREA, at least KEEP_OUT from spots 5-8 (as dsrl.py)."""
    while True:
        xy = tuple(rng.uniform(*AREA))
        if min(np.hypot(*np.subtract(xy, ev.SPOTS[s])) for s in (5, 6, 7, 8)) > KEEP_OUT:
            return xy


def reset(env, spot, rng, jitter=ev.MUG_JITTER):
    _g.clear()
    if spot == 0:  # evaluate.reset reads the start from SPOTS
        ev.SPOTS[0] = random_start(rng)
    return _reset(env, spot, rng, 0.0 if spot == 0 else jitter)


def run(env, chunk):
    """Run the chunk's first CHECK_STEPS actions; returns [gripper xyz, droplet xyz...] (m)."""
    for a in chunk[:CHECK_STEPS]:
        env.step(a)
    e = env.env
    return np.r_[e.sim.data.site_xpos[e.robots[0].eef_site_id], e.droplet_positions().ravel()]


def act(model, frame, task):
    """pour's act; at the hand-over replan (mug carried for the first time): save and check the in-memory rewind;
    plain then pours on, with this same chunk first."""
    run_, env = cheat._run, cheat._run["env"]
    e = env.env
    if run_["lifted"] or "grasp" in _g or not cheat.carried(e):
        return _act(model, frame, task)
    g = save(e)
    chunk = _act(model, frame, task)  # the plain policy's chunk here: the check runs it (cameras/policy don't move the sim)
    snap = cheat.snapshot(e)
    g["chunk"], g["check_end"] = chunk, run(env, chunk)
    cheat.restore(e, snap)
    _g["grasp"] = g
    return chunk


def run_unit(unit, name, *args, **kwargs):
    """cheat's run_unit (plain's whole pour), then the grasp (if carried) with plain's outcome -> <unit>.pkl,
    reloaded and checked first."""
    out = _run_unit(unit, name, *args, **kwargs)
    g = _g.get("grasp")
    if g is None:
        return out
    r = json.loads((cheat.RESULTS / name / f"{unit}.json").read_text())["trials"][0]
    plant, spot, t = unit.split("-")
    env = ev.scene(plant)
    seed = ev.trial_seed(plant, int(spot), int(t))
    _reset(env, int(spot), np.random.default_rng(seed))  # another start first, so nothing carries over by chance
    load(env, g)
    end = run(env, g["chunk"])
    g.update(unit=unit, plant=plant, spot=int(spot), spot_cm=tuple(ev.SPOTS[int(spot)]), seed=seed, model=name,
             reload_mm=round(float(np.abs(end - g["check_end"]).max() * 1000), 3),
             plain={k: r[k] for k in ("watered", "in_target", "in_wrong", "spilled", "in_mug", "ended", "steps")})
    path = cheat.RESULTS / name / f"{unit}.pkl"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(g))
    tmp.rename(path)  # a killed worker never leaves half a file
    print(f"  {unit}: grasp saved at step {g['step']}, reload_mm {g['reload_mm']}, plain watered {r['watered']}", flush=True)
    return out


# at import, so the spawned eval workers get them too
ev.act, ev.reset, ev.run_unit = act, reset, run_unit
if BANK == "train":
    ev.trial_seed = lambda plant, spot, t: TRAIN_SEED + 10_000 * ev.PLANTS.index(plant) + t
    ev.UNITS = [f"{p}-0-{t}" for t in range(TRAIN_TRIALS) for p in ev.PLANTS]
    cheat.RESULTS = ev.RESULTS = pour.RESULTS_ROOT / "grasps-train"
else:
    cheat.RESULTS = ev.RESULTS = pour.RESULTS_ROOT / f"grasps{pour.tag()}"

if __name__ == "__main__":
    assert cheat.ARM == "plain", "the bank is the plain policy's grasps"
    ev.main()

"""Pours from the grasp bank (grasps.py): each trial starts at a saved hand-over state instead of grasping first, so
there is no grasp phase, no trial lost to a missed grasp, and every arm pours from the identical state that plain's
label (its own pour from there) came from. Set BANK=<bank folder> on a pour run:

  eval (pour-plain, pour-rltoken): one pour per grasp -> results/bank-<bank>-<arm>[-<run>]/<model>/<grasp>.json.
        grasps-train: only its held-out quarter (t % HOLD_OUT == 0, ~500 grasps), which training never draws from.
  FAILED=1 (pour-plain, pour): every training grasp plain failed, once with plain again (did it fail by luck?) and once
        with the cheat (8 options, sim look-ahead: can any pour water from there?) -> bank-<bank>-failed-<arm>/.
        Triage: luck (plain's rerun waters), fixable (only the cheat waters), lost (neither: the grasp is the problem).
  train (rltoken): every round's trials start from grasps of grasps-train's other three quarters, of the trial's
        plant, a share FAIL_SHARE of them grasps plain failed (~25% of the bank): more practice where plain goes wrong.
        With the triage run (FAIL_POOL = "savable"), only failed grasps that are luck or fixable: no practice on lost ones.
  BANK_MIX=weak (rltoken, pour-rltoken): most trials start where plain pours worst, by how far the mug must travel to
        the pot (group()): each training round draws MIX_EPISODES grasps per group and plant; the eval pours from every
        held-out weak grasp and a third of the others. bank-compare splits RL Token's runs by group.
  VIDEO="<grasp> <grasp> ..." (pour-plain, pour, pour-rltoken): only these grasps, each filmed
        -> bank-<bank>-videos-<arm>/<model>/videos/<grasp>.mp4 (scene camera | wrist camera).
  ./run bank-compare: every bank-* run paired with plain's labels: watered over all grasps (the headline), and split
        by plain's label (fixed / kept); then the triage, when both FAILED=1 runs are there.

Plain's label is a single pour (SmolVLA samples noise), so on the grasps it failed even plain itself waters some of
the time by luck: bank-<bank>-plain (ARM=plain) measures that, and checks the loader (over all grasps it should water
about as often as the labels). Compare an arm's "fixed" against plain's, not against 0.

Needs the bank locally: results/<bank>/<model>/ with each grasp's .pkl and .json (./run grasps writes them; on a new
pod download worldmodel/<bank>/ from the Hub first).

Usage: BANK=grasps-train ./run pour-plain [--jobs 12]               plain from the held-out grasps (baseline + loader check)
       BANK=grasps-train RLT_RUN=leash ./run pour-rltoken [--jobs 12]  RL Token from the same grasps
       BANK=grasps ./run pour-rltoken ...                            the benchmark's grasps (spots 5-8; -s10000, -spots1234...)
       BANK=grasps-train FAILED=1 ./run pour-plain [--jobs 12]      triage: plain again on the failed training grasps
       BANK=grasps-train FAILED=1 ./run pour [--jobs 12]            triage: the cheat on them
       BANK=grasps-train PROBE=1 ./run pour-plain [--jobs 12]       why plain lets go (release_probe.py)
       BANK=grasps-train RLT_RUN=bank ./run rltoken [--jobs 12]      train RL Token from the bank, failures over-sampled
       BANK=grasps-train VIDEO="right-0-517 left-0-248" ./run pour-plain   films plain pouring from these grasps
       ./run bank-compare                                             the table
"""
import json
import os
import pickle
import zlib
from math import comb
from pathlib import Path

import mujoco
import numpy as np
import torch

import cheat  # not pour: its importers (pour.py run as the script, grasps.py, rltoken.py) have patched it in already
import eval_grasp_position as egp
import evaluate as ev
import grasp_position as gp

BANK = os.environ.get("BANK", "")  # env var so the workers see it
ROOT = Path(cheat.__file__).parent / "results"
HOLD_OUT = 4            # grasps-train: grasps with t % HOLD_OUT == 0 are for evals only, the rest for training
FAIL_SHARE = 0.5        # training: share of trials started from a grasp plain failed
GRASP_UNIT = 50         # training units with t % 100 >= this start from scratch: rltoken.py's grasp episodes
MIX = os.environ.get("BANK_MIX") == "weak"
GROUPS = ("rightward", "far_left", "rest")  # plain waters 57%, 74%, 87% of these hand-overs
MIX_EPISODES = dict(rightward=dict(middle=4, right=8), far_left=dict(left=6), rest=dict(left=2, middle=2, right=2))  # per round
FAIL_POOL = "savable"   # training's failed grasps: "savable" (luck or fixable, needs the triage runs) or "all"
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION  # everything mj_step reads: qpos, qvel, act, warm start, ctrl, mocap, time...
EGP_KEYS = ("held", "closing", "width", "start", "obs")  # the grasp memory's per-trial part (not "stats": the model's)

_b = {}  # this process: the grasp the running trial starts from, the training pools


# ------------------------------------------------------------------------------------------------ save / load a state
def fields(e):
    """The Python-side numbers a rewind restores (cheat.snapshot's), by object: env, robot, controller, gripper."""
    keep = lambda o: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(o).items()
                      if isinstance(v, (np.ndarray, int, float, bool, np.generic))}
    r = e.robots[0]
    return [keep(o) for o in (e, r, r.controller, r.gripper)]


def save(e):
    """The state now -> dict: MuJoCo's full integration state, the Python-side fields, the grasp memory, the mug's
    start (pour's carried/on-table read it) and where the gripper and droplets are (for checks)."""
    m, d = e.sim.model._model, e.sim.data._data
    mj = np.empty(mujoco.mj_stateSize(m, SPEC))
    mujoco.mj_getState(m, d, mj, SPEC)
    return dict(mj=mj, fields=fields(e),
                egp={k: egp._last[k] for k in EGP_KEYS}, gp=gp.CURRENT.numpy().copy(),
                mug_start=cheat._run["start"].copy(), step=int(e.timestep),
                ends=np.r_[e.sim.data.site_xpos[e.robots[0].eef_site_id], e.droplet_positions().ravel()])


def load(env, g):
    """Put a saved grasp into env (from scene(plant), after evaluate.reset for that trial); returns its observation."""
    e, r = env.env, env.env.robots[0]
    m, d = e.sim.model._model, e.sim.data._data
    mujoco.mj_setState(m, d, g["mj"], SPEC)
    mujoco.mj_forward(m, d)
    for o, f in zip((e, r, r.controller, r.gripper), g["fields"]):
        for k, v in f.items():
            setattr(o, k, v.copy() if isinstance(v, np.ndarray) else v)
    egp._last.update({k: g["egp"][k] for k in EGP_KEYS})
    gp.CURRENT = torch.from_numpy(g["gp"].copy())
    cheat._run.update(start=g["mug_start"].copy(), lifted=False)
    return g["egp"]["obs"]


# ------------------------------------------------------------------------------------------------ the bank
def folder(bank=None):
    return ROOT / (bank or BANK) / cheat.MODEL


def grasps(bank=None, held_out=None):
    """The bank's grasps (units with a pkl); held_out True / False: grasps-train's eval / training part."""
    names = sorted(p.stem for p in folder(bank).glob("*.pkl"))
    if (bank or BANK) == "grasps-train" and held_out is not None:
        names = [n for n in names if (int(n.split("-")[2]) % HOLD_OUT == 0) == held_out]
    return names


def label(name, bank=None):
    """Plain's own pour from this grasp: its trial result (watered, in_target, ...)."""
    return json.loads((folder(bank) / f"{name}.json").read_text())["trials"][0]


def group(name, bank=None):
    """A grasp's group: the mug must go > 8 cm to the right to its pot, > 40 cm to the left, or neither."""
    go = ev.episodes.SETUP["pots"][name.split("-")[0]][0] - json.loads((folder(bank) / f"{name}.json").read_text())["spot_cm"][0]
    return "rightward" if go > 8 else "far_left" if go < -40 else "rest"


def mix_units(rnd):
    """BANK_MIX: a training round's units; t % 100 // 10 is the group (all below GRASP_UNIT: pours)."""
    return [f"{p}-0-{rnd * 100 + 10 * k + i}" for k, g in enumerate(GROUPS) for p, n in MIX_EPISODES[g].items() for i in range(n)]


def unit_group(unit):
    return GROUPS[int(unit.split("-")[2]) % 100 // 10]


def triage(bank="grasps-train"):
    """{grasp: "luck" / "fixable" / "lost"} for the failed training grasps both FAILED=1 runs poured from."""
    runs = [ROOT / f"bank-{bank}-failed-{arm}" / cheat.MODEL for arm in ("plain", "cheat")]
    if not all(r.is_dir() for r in runs):
        return {}
    w = lambda r, n: bool(json.loads((r / f"{n}.json").read_text())["trials"][0]["watered"])
    both = sorted({f.stem for f in runs[0].glob("*.json")} & {f.stem for f in runs[1].glob("*.json")})
    return {n: "luck" if w(runs[0], n) else "fixable" if w(runs[1], n) else "lost" for n in both}


def training():
    return os.environ.get("DSRL") == "train"  # rltoken.py's training (it sets DSRL before this file is imported)


def choose(unit):
    """The grasp a trial starts from. Eval: the unit is the grasp. Training: drawn for this unit (the same draw when a
    run resumes) from the training grasps of its plant (BANK_MIX: and group), a failed one with probability FAIL_SHARE."""
    if not training():
        return unit
    if "pools" not in _b:
        pools, t = {}, triage(BANK) if FAIL_POOL == "savable" else None
        assert t is None or t, f"FAIL_POOL savable: no triage runs at {ROOT}/bank-{BANK}-failed-*: run them or set FAIL_POOL all"
        for n in grasps(held_out=False):
            watered = bool(label(n)["watered"])
            if watered or t is None or t.get(n) in ("luck", "fixable"):  # a failed grasp the triage skipped is left out too
                pools.setdefault((n.split("-")[0], *([group(n)] if MIX else []), watered), []).append(n)
        _b["pools"] = pools
        print(f"training grasps (plant, {'group, ' if MIX else ''}plain watered): " + ", ".join(f"{k}: {len(v)}" for k, v in sorted(pools.items())), flush=True)
    rng = np.random.default_rng(zlib.crc32(unit.encode()))
    pool = _b["pools"][(unit.split("-")[0], *([unit_group(unit)] if MIX else []), bool(rng.random() >= FAIL_SHARE))]
    return pool[rng.integers(len(pool))]


# ------------------------------------------------------------------------------------------------ evaluate patches
def reset(env, spot, rng, jitter=ev.MUG_JITTER):
    """The patched-in reset (a clean scene and trial log), then the grasp's state on top."""
    if _b["grasp"] is None:  # a grasp episode: the patched-in reset's own start
        return _reset(env, spot, rng, jitter)
    g = pickle.loads((folder() / f"{_b['grasp']}.pkl").read_bytes())
    ev.SPOTS[0] = tuple(g["spot_cm"])  # a spot-0 trial's start: evaluate.reset and the result's spot_cm read it
    _reset(env, spot, rng, jitter)
    ev.SPOTS[0] = tuple(g["spot_cm"])  # training's reset draws a random start into it
    obs = load(env, g)
    env.env.timestep = 1  # pour.py ends a trial by setting evaluate's step limit to the env's step (checked after
    # each step, so 1 ends it on the same step as a full trial does), and records carried = this step: not 0, falsy
    return obs


def trial(*args, **kwargs):
    """VIDEO: the patched-in trial, filmed (cheat.run_unit only films trial 0 of a spot) to videos/<grasp>.mp4."""
    if os.environ.get("VIDEO"):
        args = (*args[:5], cheat.RESULTS / cheat.MODEL / "videos" / f"{_b['grasp']}.mp4", *args[6:])
    return _trial(*args, **kwargs)


def run_unit(unit, *args, **kwargs):
    _b["grasp"] = None if training() and int(unit.split("-")[2]) % 100 >= GRASP_UNIT else choose(unit)
    if training() and _b["grasp"] is None:
        print(f"  {unit}: grasp episode (random mug start, the actor from the first replan)", flush=True)
    elif training():
        print(f"  {unit}: from grasp {_b['grasp']} (plain {'watered' if label(_b['grasp'])['watered'] else 'failed'})", flush=True)
    return _run_unit(unit, *args, **kwargs)


def use():
    """Start every trial from the bank (call last: it wraps whatever reset and run_unit are patched in by then).
    Eval: the units are the bank's grasps, results in their own folder; training keeps the caller's units and folders."""
    global _reset, _run_unit, _trial
    assert folder().is_dir(), f"no grasp bank at {folder()}: run ./run grasps, or download worldmodel/{BANK}/ from the Hub"
    _reset, _run_unit, _trial = ev.reset, ev.run_unit, cheat.trial
    ev.reset, ev.run_unit, cheat.trial = reset, run_unit, trial
    if not training():
        failed, video, probe = bool(os.environ.get("FAILED")), os.environ.get("VIDEO", "").split(), bool(os.environ.get("PROBE"))
        ev.UNITS = (video if video else [n for n in grasps(held_out=False) if not label(n)["watered"]] if failed
                    else grasps(held_out=True if BANK == "grasps-train" else None))
        if MIX and not (video or failed or probe):
            ev.UNITS = [n for n in ev.UNITS if group(n) != "rest" or int(n.split("-")[2]) % (3 * HOLD_OUT) == 0]
        assert set(ev.UNITS) <= set(grasps()), f"not in the bank: {sorted(set(ev.UNITS) - set(grasps()))}"
        run = os.environ.get("RLT_RUN", "") if cheat.ARM == "rltoken" else ""
        part = "-probe" if probe else "-videos" if video else "-failed" if failed else ""
        cheat.RESULTS = ev.RESULTS = ROOT / f"bank-{BANK}{part}-{cheat.ARM}{'-' + run if run else ''}"
        if probe:
            import release_probe
            release_probe.use()  # its own units, and the probes


# ------------------------------------------------------------------------------------------------ the table
def sign_p(a, b):
    """Two-sided sign test: a fixed vs b broke."""
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pairs(run, bank):
    """[(arm's result, plain's label)] for every grasp the run poured from."""
    out = []
    for f in sorted((ROOT / run / cheat.MODEL).glob("*.json")):
        if (folder(bank) / f"{f.stem}.json").exists():
            out.append((json.loads(f.read_text())["trials"][0], label(f.stem, bank)))
    return out


def row(p):
    """One table row from pairs(): counts, sign test, and the split by plain's label."""
    w = lambda r: bool(r["watered"])
    fixed = sum(w(a) and not w(l) for a, l in p)
    broke = sum(w(l) and not w(a) for a, l in p)
    failed = [a for a, l in p if not w(l)]
    good = [a for a, l in p if w(l)]
    return dict(n=len(p), arm=sum(w(a) for a, _ in p), plain=sum(w(l) for _, l in p), fixed=fixed, broke=broke,
                p=sign_p(fixed, broke), fixed_of=(sum(map(w, failed)), len(failed)), kept_of=(sum(map(w, good)), len(good)),
                drops=(np.mean([a["in_target"] for a, _ in p]), np.mean([l["in_target"] for _, l in p])))


def compare():
    banks = sorted((d.name for d in ROOT.glob("grasps*") if d.is_dir()), key=len, reverse=True)
    print(f"{'run':44} {'grasps':>6} {'arm':>9} {'plain':>9} {'fixed/broke':>11} {'p':>5}  "
          f"{'on plain-failed':>15} {'on plain-watered':>16}  drops arm/plain")
    for d in sorted(ROOT.glob("bank-*")):
        bank = next((b for b in banks if d.name.startswith(f"bank-{b}-")), None)
        p = pairs(d.name, bank) if bank else []
        if not p:
            continue
        r = row(p)
        pct = lambda k, n: f"{k}/{n} {k / max(n, 1):.0%}"
        print(f"{d.name:44} {r['n']:6d} {r['arm'] / r['n']:9.0%} {r['plain'] / r['n']:9.0%} {r['fixed']:5d}/{r['broke']:<5d} "
              f"{r['p']:5.2f}  {pct(*r['fixed_of']):>15} {pct(*r['kept_of']):>16}  {r['drops'][0]:.2f}/{r['drops'][1]:.2f}")
        if "-rltoken" in d.name and bank == "grasps-train":
            by = {f.stem: group(f.stem, bank) for f in sorted((ROOT / d.name / cheat.MODEL).glob("*.json"))}
            for g in ("weak", *GROUPS):  # weak: the first two together
                q = [x for x, k in zip(p, by.values()) if k == g or g == "weak" and k != "rest"]
                if q:
                    r = row(q)
                    print(f"    {g:40} {r['n']:6d} {r['arm'] / r['n']:9.0%} {r['plain'] / r['n']:9.0%} {r['fixed']:5d}/{r['broke']:<5d} {r['p']:5.2f}")
    print("arm/plain: share watered, over the same grasps (plain: its label). fixed: the arm watered where plain's label "
          "didn't; compare with bank-<bank>-plain's own fixed (luck), not with 0.")
    for d in sorted(ROOT.glob("bank-*-probe-*")):
        import release_probe
        release_probe.table(d.name)
    t = triage()
    if t:
        print(f"\ntriage of the failed training grasps ({len(t)}): luck = plain's rerun waters, fixable = only the cheat, lost = neither")
        for plant in [*ev.PLANTS, "all"]:
            k = [v for n, v in t.items() if plant in ("all", n.split("-")[0])]
            print(f"  {plant:7} {len(k):4d}   " + "   ".join(f"{c} {k.count(c):4d} {k.count(c) / max(len(k), 1):4.0%}"
                                                       for c in ("luck", "fixable", "lost")))


if __name__ == "__main__":
    compare()

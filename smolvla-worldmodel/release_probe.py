"""Why does plain let go of the mug right after the lift? Probes the policy's inputs during plain pours from the grasp bank.

Plain pours from bank grasps as usual (same seed, same actions as a plain rerun: the probes put the random state back).
At each of the first PROBE_REPLANS replans after the hand-over, the policy is also asked SAMPLES more times per
variant of its input, and P(open) = the share of those chunks that command "open" in the part a replan runs:
  real    -> the input as it is
  width   -> the finger width in the robot state from the reference grasp
  wrist   -> the wrist camera image from the reference grasp
  scene   -> the scene camera image from the reference grasp
  all     -> all three
The reference is the opposite kind of grasp of the same plant, saved at its hand-over: for a narrow grip (finger opening
under NARROW_CM) a good one plain watered, for a normal grip a narrow one plain failed. The input whose swap moves
P(open) most is what the policy reads the grasp from: narrow grasps' P(open) should drop, normal ones' rise.

Units: PER_GROUP random bank grasps with a narrow grip, and PER_GROUP normal ones plain watered -> bank-<bank>-probe-plain/.
The probes are in each replan's log ("probe": {variant: P(open)}); ./run bank-compare prints the table.

Usage: BANK=grasps-train PROBE=1 ./run pour-plain [--jobs 12]
"""
import pickle

import numpy as np
import torch

import bank
import cheat
import evaluate as ev
from dataset.export_lerobot import CAMERAS, observe

PROBE_REPLANS = 6       # replans probed after the hand-over (3 s: the early release comes at ~1.5 s)
SAMPLES = 8             # chunks drawn per variant
PER_GROUP = 25          # grasps probed per group (narrow, normal); more later: a rerun skips the done ones
NARROW_CM = 4.5         # finger opening below this: a narrow grip
NORMAL_CM = (5.2, 5.6)  # a normal grip: plain's usual opening on a carried mug
GOOD_REF_CM = 5.4       # the good reference: the watered grasp of the plant closest to this opening
SEED = 0                # which grasps are probed
SCENE, WRIST = CAMERAS  # the frame's image keys: agentview, wrist
VARIANTS = ("real", "width", "wrist", "scene", "all")

_p = {}  # this process: the reference frames per (plant, kind), the replans probed this trial


def opening(name, bank_name=None):
    return 100 * float(pickle.loads((bank.folder(bank_name) / f"{name}.pkl").read_bytes())["egp"]["width"])


def units():
    """PER_GROUP narrow grasps and PER_GROUP normal ones plain watered (random, fixed by SEED)."""
    names = bank.grasps()
    w = {n: opening(n) for n in names}
    narrow = [n for n in names if w[n] < NARROW_CM]
    normal = [n for n in names if NORMAL_CM[0] <= w[n] <= NORMAL_CM[1] and bank.label(n)["watered"]]
    rng = np.random.default_rng(SEED)
    pick = lambda g: [g[i] for i in sorted(rng.choice(len(g), min(PER_GROUP, len(g)), replace=False))]
    return pick(narrow) + pick(normal)


def reference(plant, narrow):
    """The opposite kind of grasp of this plant: (narrow trial) a watered one near GOOD_REF_CM, else the narrowest failed."""
    names = [n for n in bank.grasps() if n.startswith(plant + "-")]
    if narrow:
        good = [n for n in names if bank.label(n)["watered"]]
        return min(good, key=lambda n: abs(opening(n) - GOOD_REF_CM))
    return min((n for n in names if not bank.label(n)["watered"]), key=opening)


def swap(frame, ref, variant):
    """frame with the variant's inputs taken from the reference frame."""
    f = dict(frame)
    if variant in ("width", "all"):
        f["observation.state"] = frame["observation.state"].copy()
        f["observation.state"][6:8] = ref["observation.state"][6:8]  # the two finger positions
    if variant in ("wrist", "all"):
        f[WRIST] = ref[WRIST]
    if variant in ("scene", "all"):
        f[SCENE] = ref[SCENE]
    return f


def p_open(model, frame, task):
    """Share of SAMPLES chunks that command "open" within the steps a replan runs."""
    policy, pre, post = model
    batch = {k: torch.from_numpy(frame[k]).permute(2, 0, 1).float().div(255)[None].repeat(SAMPLES, 1, 1, 1) for k in CAMERAS}
    batch["observation.state"] = torch.from_numpy(frame["observation.state"])[None].repeat(SAMPLES, 1)
    batch["task"] = [task] * SAMPLES
    with torch.inference_mode():
        chunks = post(policy.predict_action_chunk(pre(batch))).cpu().numpy()
    return float((chunks[:, :ev.N_ACTION_STEPS, 6].min(1) < 0).mean())


def reset(env, spot, rng, jitter=ev.MUG_JITTER):
    """The bank's reset; first, once per process and plant, the reference frames (that plant's scene, its grasp loaded)."""
    grasp = bank._b["grasp"]
    plant = grasp.split("-")[0]
    for narrow in (True, False):
        if (plant, narrow) not in _p:
            bank._b["grasp"] = reference(plant, narrow)
            _reset(env, spot, np.random.default_rng(0), jitter)
            _p[plant, narrow] = (bank._b["grasp"], observe(env.env))
    bank._b["grasp"] = grasp
    _p["probed"] = 0
    return _reset(env, spot, rng, jitter)


def act(model, frame, task):
    """The patched-in act (plain's chunk is what runs), then the probes, logged on this replan's entry."""
    chunk = _act(model, frame, task)
    run = cheat._run
    if "carried" in run and _p["probed"] < PROBE_REPLANS:
        _p["probed"] += 1
        g = bank._b["grasp"]
        name, ref = _p[g.split("-")[0], opening(g) < NARROW_CM]
        state = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        run["log"][-1]["probe"] = dict(ref=name, **{v: p_open(model, swap(frame, ref, v), task) for v in VARIANTS})
        torch.set_rng_state(state[0])  # the pour itself goes on exactly as without the probes
        if state[1] is not None:
            torch.cuda.set_rng_state_all(state[1])
    return chunk


def use():
    """Call from bank.use(), after its patches."""
    global _reset, _act
    _reset, _act = ev.reset, ev.act
    ev.reset, ev.act = reset, act
    ev.UNITS = units()


def table(run):
    """Mean P(open) per variant over the probed replans, narrow and normal grips apart (and plain's pour outcome)."""
    import json
    rows = {True: [], False: []}
    name = run.removeprefix("bank-").split("-probe")[0]  # ./run bank-compare sets no BANK
    for f in sorted((bank.ROOT / run / cheat.MODEL).glob("*.json")):
        t = json.loads(f.read_text())["trials"][0]
        probes = [e["probe"] for e in t["log"] if "probe" in e]
        if probes:
            rows[opening(f.stem, name) < NARROW_CM].append((probes, bool(t["watered"])))
    print(f"\nrelease probe ({run}): P(open) over the first {PROBE_REPLANS} replans after the hand-over; "
          "each variant takes those inputs from the opposite kind of grasp")
    print(f"  {'grip':8} {'trials':>6} {'watered':>8}  " + "  ".join(f"{v:>6}" for v in VARIANTS))
    for narrow, r in rows.items():
        if r:
            m = [np.mean([p[v] for probes, _ in r for p in probes]) for v in VARIANTS]
            print(f"  {'narrow' if narrow else 'normal':8} {len(r):6d} {np.mean([w for _, w in r]):8.0%}  "
                  + "  ".join(f"{x:6.2f}" for x in m))

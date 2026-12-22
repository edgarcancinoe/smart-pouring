"""RL Token (Xu et al. 2026, Physical Intelligence, "RL Token: Bootstrapping Online RL with Vision-Language-Action
Models") on the pour: SmolVLA stays frozen and proposes its chunk; a small actor, trained online, refines it.

1. The token (./run rltoken-token). A small encoder reads SmolVLA's prefix embeddings (cameras, task and state after
   its VLM layers: what SmolVLA "sees") through one learned query token -> z_rl. A decoder must rebuild every embedding
   from z_rl alone (autoregressive, teacher-forced), so z_rl is a compressed summary of SmolVLA's view. Trained on the
   frames of the judge recordings (the policy's own rollouts, every phase), SmolVLA frozen -> token.pt (+ Hub).
2. RL (./run rltoken). Pour trials in rounds, as dsrl.py (same random mug starts and seeds, reward, warm-up, W&B, Hub).
   At each pour replan SmolVLA proposes its chunk ã; the actor sees x = (z_rl, state, grasp memory, plant) and ã and
   outputs the 10 actions to run: ã + a bounded correction (the gripper too when RLT_GRIP is set). TD3-style: twin
   critics, exploration noise around the actor, actor loss -Q + BETA |a - ã|^2 (stay near SmolVLA's proposal). The
   critic also sees the sim (cheat.state), as in dsrl.py; the paper's critic sees only x.
-> results/rltoken/<model>/: token.pt, <unit>.json + data/<unit>.npz per trial, actor.pt, learner.pt, dsrl.json + .png
   (per round, dsrl.py's report) -> the Hub's worldmodel/rltoken/<model>/ and W&B
shortcut: the actor is a residual (ã + correction); the paper's actor outputs the chunk with ã as an input and target
shortcut: no reference-chunk dropout and no target actor (the paper drops ã for part of each batch; TD3 keeps one)
shortcut: the token's prefix is recomputed at each replan beside SmolVLA's own (one more VLM pass per pour replan)
shortcut: the token is trained on the judge recordings' frames, not on demos (the paper: the task's demos)

Usage: ./run rltoken-token              the token encoder-decoder -> token.pt (+ Hub)
       ./run rltoken [--jobs 18]        online RL -> results/rltoken/<model>/
       RLT_RUN=<name> ./run rltoken     a separate run (same token): results/rltoken-<name>/<model>/, Hub worldmodel/rltoken-<name>/
       ./run pour-rltoken [--jobs 18]   the pour benchmark at spots 5-8 with the trained actor (no exploration)
       BANK=<bank> ...                  either one from the grasp bank's saved grasps (bank.py)
       RLT_GRIP=2.5 ...                 the actor steers the gripper too (set it for that run's eval as well)
       BANK=<bank> RLT_GRASP=critic|value|full|off ./run rltoken   training also runs grasp episodes (see GRASP)
       RLT_FROM_START=1 ./run pour-rltoken  the benchmark with the actor acting from the start (grasp and pour)
       ./run weak-pours, then ./run weak-pours-test     pours only, most from the bank's starts plain is weak on (bank.py, BANK_MIX)
       RLT_GRASP=only RLT_GRIP=2.5 ./run rltoken        grasp only, no bank (set both for its eval as well)
       RLT_GRASP=only RLT_GRIP=2.5 ./run pour-rltoken   the benchmark: the actor grasps, plain SmolVLA pours
       RLT_RUN=<name> ./run grasp-starts   that actor's grasps from grasps-train's held-out right-plant starts (plain's
                                        attempts from them are in the bank) -> results/starts-rltoken-<name>/
       RLT_BETA=0.5 RLT_ROUNDS=20 ...   the leash and the number of rounds; rerun with more rounds to continue a run

Grasp episodes (BANK, RLT_GRASP not off; from round GRASP_FROM): a share of each round starts from a random mug start,
the actor acting from the first replan, and stops at the hand-over. What the hand-over is worth (the grasp's reward):
  critic (default): RL Token's own critic there (the last transition bootstraps from it, as any other)
  value: a small value model fit once on the bank's labels (the drops plain netted from each hand-over), frozen
  full:  no stop: the episode pours on, and the water is the reward (as one long episode)
The other episodes pour from the bank's hand-overs, as without them.
Grasp only (RLT_GRASP=only, no BANK): every episode is a grasp episode, from round 0, most for the right plant
(ONLY_EPISODES); it stops at the hand-over, worth HELD_REWARD, and a missed grasp gets nothing.
shortcut: the grasp episodes' own hand-overs are never poured from in critic/value; pours come from the bank only
"""
import json
import os
import tempfile
import time

os.environ.setdefault("ARM", "rltoken")  # before cheat reads it (also in the spawned workers)
os.environ.setdefault("DSRL", "eval" if os.environ.get("RLT") == "eval" else "train")  # dsrl.py's training patches

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dsrl  # noqa: F401 (patches evaluate and cheat: pour-only trials, random starts, per-trial npz); patched again below
import cheat
import evaluate as ev
import grasp_position as gp
import runs
from dataset.export_lerobot import CAMERAS
from judge_check import HUB, MODEL, data_files

TRAIN = dsrl.TRAIN
# the token
RECORDINGS = ("judge-data", "judge-full")  # judge recordings whose frames train it
TOKEN_ROWS = 6_000      # frames drawn from them (RAM: about 0.4 MB each)
TOKEN_WIDTH = 256       # z_rl's size, and the encoder-decoder's width
TOKEN_LAYERS = 2        # per encoder and decoder
TOKEN_STEPS = 3_000
TOKEN_BATCH = 32
TOKEN_LR = 3e-4
HELD_OUT = 0.1          # share of the frames kept to measure reconstruction
# RL
ROUNDS = int(os.environ.get("RLT_ROUNDS", 30))  # a finished run continues when rerun with a higher one
C = ev.N_ACTION_STEPS   # actions the actor outputs (the ones run before the next replan)
N_A = len(ev.OPEN)
SCALE = np.r_[0.16, 0.22, 0.18, 0.11, 0.04, 0.05]  # spread (std) of SmolVLA's pour actions per dim (judge recordings), the gripper's out
DELTA = 0.5             # the correction is at most DELTA x SCALE per action (1.0 let the first run's actor sit at the edge)
SIGMA = 0.3             # exploration noise while training: SIGMA x SCALE
GRASP = os.environ.get("RLT_GRASP", "critic")  # with BANK: what scores a grasp episode's hand-over (docstring); off: none; only: grasp only, no BANK
ONLY_EPISODES = dict(left=5, middle=5, right=14)  # only: episodes per round (plain misses 7%, 11%, 37% of its grasps)
HELD_REWARD = 10.0      # only: what reaching the hand-over is worth, in drops (a full mug)
GRASP_FROM = dsrl.WARMUP  # first round with grasp episodes: the critic has seen pours by then
GRASP_SHARE = 0.5       # share of a round's episodes that are grasp episodes
FROM_START = os.environ.get("RLT_FROM_START") == "1"  # eval: the actor acts from the first replan (grasp and pour)
STARTS = os.environ.get("RLT_STARTS", "").split()  # eval: plants whose held-out grasps-train starts are tried, up to the hand-over
VALUE_STEPS = 2_000     # value: full-batch steps fitting it on the bank's training grasps
GRIP = float(os.environ.get("RLT_GRIP", 0))  # the gripper's scale (0: not steered, every run before the bank's); 2.5 ->
                        # max correction 1.25, enough to flip SmolVLA's open (-1) to closed; the fingers move 2%/step
                        # by the command's sign (robosuite), so one noisy step barely moves them
BETA = float(os.environ.get("RLT_BETA", 2.0))  # actor loss + BETA x sum((a - ã) / SCALE)^2: stay near SmolVLA's chunk (0.1 was ~3 vs Q ~100: no leash;
                        # the first run's actor went to the edge, its critic over-rated it, its pours collapsed)
TARGET_NOISE, TARGET_CLIP = 0.2, 0.5  # TD3 target smoothing, x SCALE: the critic's target averages over nearby chunks
GAMMA = 0.95            # per replan
UTD = 2                 # gradient steps per new transition (dsrl.py's 10 let its critic diverge)
POLICY_EVERY = 2        # critic steps per actor step (TD3)
REWARD_SCALE = dsrl.REWARD_SCALE
WARMUP = dsrl.WARMUP    # rounds of critic-only updates: the actor stays at SmolVLA's chunk
BATCH = 256
LR = 3e-4
TAU = 0.005
RUN = os.environ.get("RLT_RUN", "")  # a run's name: its own folders here and on the Hub ("" = the first run's)
TOKEN_DIR, TOKEN_HUB = cheat.RESULTS.parent / "rltoken" / MODEL, f"worldmodel/rltoken/{MODEL}/token.pt"  # one token for every run
OUT = cheat.RESULTS.parent / f"rltoken{'-' + RUN if RUN else ''}" / MODEL
HUB_DIR = f"worldmodel/rltoken{'-' + RUN if RUN else ''}/{MODEL}"
N_OBS, N_PRIV = dsrl.N_OBS, dsrl.N_PRIV
N_X = TOKEN_WIDTH + N_OBS
N_REF = C * N_A
STEER = torch.from_numpy(np.tile(np.r_[SCALE, GRIP], C)).float()  # per action number: its scale (the gripper's: GRIP)
NORM = torch.from_numpy(np.tile(np.r_[SCALE, 1.0], C)).float()   # divides actions into about unit size

_r = {}  # this process: the token model, the actor (and its file's mtime), the value model
bank = None  # bank.py, when BANK is set (imported at the end)


# ------------------------------------------------------------------------------------------------ the token
def prefix(policy, b):
    """SmolVLA's prefix after its VLM layers for a preprocessed batch b -> embeddings (B, M, width) float32 and
    which tokens are real (B, M) bool (language padding is not)."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    m = policy.model
    images, img_masks = policy.prepare_images(b)
    state = policy.prepare_state(b)
    emb, pad, att = m.embed_prefix(images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], state=state)
    out, _ = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, 1) - 1,
                                       past_key_values=None, inputs_embeds=[emb, None], use_cache=True)  # as sample_actions: the prefix-only pass
    return out[0].float(), pad.bool()


def layers(n):
    layer = nn.TransformerEncoderLayer(TOKEN_WIDTH, 4, 4 * TOKEN_WIDTH, dropout=0.0, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n)


class Token(nn.Module):
    """SmolVLA's prefix embeddings -> z_rl (TOKEN_WIDTH,), and back (the reconstruction that trains it)."""

    def __init__(self, width, tokens):
        super().__init__()
        self.width, self.tokens = width, tokens
        self.inp = nn.Linear(width, TOKEN_WIDTH)
        self.pos = nn.Parameter(torch.randn(tokens + 1, TOKEN_WIDTH) * 0.02)
        self.query = nn.Parameter(torch.randn(TOKEN_WIDTH) * 0.02)  # the learned <rl> token
        self.enc, self.dec = layers(TOKEN_LAYERS), layers(TOKEN_LAYERS)
        self.out = nn.Linear(TOKEN_WIDTH, width)

    def encode(self, emb, real):
        """emb (B, M, width), real (B, M) -> z_rl (B, TOKEN_WIDTH): the query token's output after attending to all."""
        n, m = emb.shape[:2]
        x = torch.cat([self.inp(emb) + self.pos[:m], (self.query + self.pos[m]).expand(n, 1, -1)], 1)
        ignore = torch.cat([~real, torch.zeros(n, 1, dtype=torch.bool, device=real.device)], 1)
        return self.enc(x, src_key_padding_mask=ignore)[:, -1]

    def loss(self, emb, real):
        """Rebuild each embedding from z_rl and the ones before it (teacher-forced, causal) -> mean squared error over
        the real tokens, and that error over the embeddings' variance (1 = no better than their mean)."""
        m = emb.shape[1]
        z = self.encode(emb, real)
        x = torch.cat([z[:, None], self.inp(emb[:, :-1])], 1) + self.pos[:m]
        h = self.dec(x, mask=nn.Transformer.generate_square_subsequent_mask(m, device=emb.device), is_causal=True)
        err = ((self.out(h) - emb) ** 2).mean(-1)
        mse = (err * real).sum() / real.sum()
        var = ((emb - emb[real].mean(0)) ** 2).mean(-1)[real].mean()
        return mse, mse.detach() / var


def token_frames():
    """TOKEN_ROWS frames of the judge recordings -> {camera: (n, H, W, 3) uint8}, state (n, 8), grasp memory (n, 3),
    plant (n,). Needs the policy loaded (grasp_memory's stats)."""
    from judge_train import grasp_memory
    files = [f for r in RECORDINGS for f in data_files(r)]
    sizes = [len(np.load(f)["state"]) for f in files]
    rng = np.random.default_rng(0)
    pick = rng.choice(sum(sizes), size=min(TOKEN_ROWS, sum(sizes)), replace=False)
    starts = np.cumsum([0] + sizes)
    out = {c: [] for c in CAMERAS} | {"state": [], "grasp": [], "plant": []}
    for i, f in enumerate(files):
        rows = pick[(pick >= starts[i]) & (pick < starts[i + 1])] - starts[i]
        if not len(rows):
            continue
        z = np.load(f)
        g = grasp_memory(f, z)
        for c in CAMERAS:
            out[c].append(z[c][rows])
        out["state"].append(z["state"][rows]), out["grasp"].append(g[rows])
        out["plant"] += [str(z["plant"])] * len(rows)
    print(f"{len(pick)} frames from {len(files)} recorded trials", flush=True)
    return {k: (np.array(v) if k == "plant" else np.concatenate(v)) for k, v in out.items()}


def train_token():
    """The token encoder-decoder on SmolVLA's frozen prefix embeddings of the recorded frames -> OUT/token.pt + Hub."""
    import wandb
    from huggingface_hub import HfApi
    model = ev.load_model(MODEL)  # first: grasp_memory() needs its stats
    policy, pre, _ = model
    f = token_frames()
    n = len(f["state"])
    gp.TABLE = torch.from_numpy(f["grasp"])  # the grasp slots by the batch's "index", as in training
    policy.train()  # prepare_state reads TABLE while training (state dropout P stays 0)
    rng = np.random.default_rng(0)
    test = rng.random(n) < HELD_OUT

    def embed(rows):
        batch = {c: torch.from_numpy(f[c][rows]).permute(0, 3, 1, 2).float().div(255) for c in CAMERAS}
        batch["observation.state"] = torch.from_numpy(f["state"][rows])
        batch["task"] = [f"Water the {p} plant" for p in f["plant"][rows]]
        with torch.no_grad():
            b = pre(batch)
            b["index"] = torch.from_numpy(rows)
            return prefix(policy, b)

    emb, real = embed(np.arange(2))
    tok = Token(emb.shape[-1], emb.shape[1] + 48).to(emb.device)  # + room: the prompt pads to the batch's longest
    opt = torch.optim.AdamW(tok.parameters(), TOKEN_LR)
    wandb.init(project=dsrl.WANDB_PROJECT, name=f"rltoken-token-{MODEL}",
               config=dict(frames=n, width=TOKEN_WIDTH, layers=TOKEN_LAYERS, steps=TOKEN_STEPS, batch=TOKEN_BATCH, lr=TOKEN_LR))
    for step in range(1, TOKEN_STEPS + 1):
        emb, real = embed(rng.choice(np.flatnonzero(~test), TOKEN_BATCH))
        loss, share = tok.loss(emb, real)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                _, held = tok.loss(*embed(rng.choice(np.flatnonzero(test), TOKEN_BATCH)))
            row = dict(loss=loss.item(), unexplained=share.item(), held_out_unexplained=held.item())
            wandb.log(row, step=step)
            print(f"token step {step}/{TOKEN_STEPS}: {row}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=tok.cpu().state_dict(), width=tok.width, tokens=tok.tokens), TOKEN_DIR / "token.pt")
    HfApi().upload_file(path_or_fileobj=TOKEN_DIR / "token.pt", path_in_repo=TOKEN_HUB, repo_id=HUB, repo_type="dataset")
    wandb.finish()
    print(f"-> {TOKEN_DIR / 'token.pt'} (+ Hub {TOKEN_HUB})")


def token_model(device):
    """This process's frozen token encoder (OUT/token.pt, else the Hub's)."""
    if "token" not in _r:
        path = TOKEN_DIR / "token.pt"
        if not path.exists():
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(HUB, TOKEN_HUB, repo_type="dataset")
        t = torch.load(path, weights_only=True)
        tok = Token(t["width"], t["tokens"])
        tok.load_state_dict(t["state"])
        _r["token"] = tok.to(device).eval()
    return _r["token"]


# ------------------------------------------------------------------------------------------------ RL
class Actor(nn.Module):
    """x = (z_rl, obs), ã (N_REF,) -> the actions to run: ã + a bounded correction (the gripper only if GRIP)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_X))
        self.register_buffer("std", torch.ones(N_X))
        self.net = dsrl.mlp(N_X + N_REF, N_REF)
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)  # fresh: exactly SmolVLA's chunk

    def forward(self, x, ref):
        h = self.net(torch.cat([(x - self.mean) / self.std, ref / NORM.to(ref)], -1))
        return ref + DELTA * STEER.to(ref) * torch.tanh(h)


class Critic(nn.Module):
    """(x, priv, actions) -> two Q estimates."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_X + N_PRIV))
        self.register_buffer("std", torch.ones(N_X + N_PRIV))
        self.q1, self.q2 = dsrl.mlp(N_X + N_PRIV + N_REF, 1), dsrl.mlp(N_X + N_PRIV + N_REF, 1)

    def forward(self, x, p, a):
        h = torch.cat([(torch.cat([x, p], -1) - self.mean) / self.std, a / NORM.to(a)], -1)
        return self.q1(h)[:, 0], self.q2(h)[:, 0]


def actor():
    """This process's actor, reloaded when actor.pt changes (training: after every round). Eval: from the Hub if not here."""
    path = OUT / "actor.pt"
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HUB, f"{HUB_DIR}/actor.pt", repo_type="dataset")
    mtime = os.path.getmtime(path)
    if _r.get("mtime") != mtime:
        a = Actor()
        a.load_state_dict(torch.load(path, weights_only=True))
        _r.update(actor=a.eval(), mtime=mtime)
    return _r["actor"]


def pick(model, frame, task, s):
    """cheat's noise_policy: SmolVLA's chunk, refined by the actor from the RL token; the replan is recorded."""
    policy, pre, post = model
    batch = {key: torch.from_numpy(frame[key]).permute(2, 0, 1).float().div(255)[None] for key in CAMERAS}
    batch["observation.state"] = torch.from_numpy(frame["observation.state"])[None]
    batch["task"] = [task]
    with torch.inference_mode():
        b = pre(batch)
        emb, real = prefix(policy, b)  # first: predict_action_chunk rewrites b's camera entries
        z = token_model(emb.device).encode(emb, real)[0].cpu()
        ref = post(policy.predict_action_chunk(b))[0, :C].cpu().reshape(-1).float()
    o = dsrl.obs(frame, task)
    x = torch.cat([z, torch.from_numpy(o)])
    with torch.no_grad():
        a = actor()(x[None], ref[None])[0]
    if TRAIN or dsrl.SAMPLE:  # SAMPLE=1: a test with training's noise
        a = a + SIGMA * STEER * torch.randn(N_REF)
    e = cheat._run["env"].env
    st = e.watering_stats()
    dsrl._w["steps"].append(dict(tok=z.numpy(), obs=o, priv=dsrl.priv(s), ref=ref.numpy(), a=a.numpy(), good=st["target"],
                                 bad=st["spilled"] + sum(st[p] for p in e.pot_names if p != e.target_pot),
                                 grasp=grasp_episode(), vf=value_features(s, cheat.grip(e), task.split()[2])))
    return a.view(C, N_A).numpy()


def handed_over(z):
    """A grasp episode (npz) that stopped at the hand-over (critic / value; full ones pour on)."""
    return "grasp" in z and bool(z["grasp"][0]) and str(z["ended"]) == "hand-over"


def transitions(files):
    """npz files -> tensors x, priv, ref, a, reward, next x, next priv, next ref, done (one row per replan).
    A grasp episode stopped at the hand-over: its last replan (the hand-over) is only the last transition's next state;
    critic: that transition bootstraps from it; value / only: it ends there, rewarded by value() of the hand-over /
    HELD_REWARD."""
    cols = {k: [] for k in ("x", "p", "ref", "a", "r", "x2", "p2", "ref2", "d")}
    nxt = lambda v: np.r_[v[1:], v[-1:]]
    for f in files:
        z = np.load(f)
        good, bad = np.r_[z["good"], z["end_good"]], np.r_[z["bad"], z["end_bad"]]
        x = np.c_[z["tok"], z["obs"]]
        n = len(x)
        row = dict(x=x, p=z["priv"], ref=z["ref"], a=z["a"], r=np.diff(good) - np.diff(bad), x2=nxt(x), p2=nxt(z["priv"]),
                   ref2=nxt(z["ref"]), d=np.arange(n) == n - 1)
        if handed_over(z):
            if n < 2:
                continue
            row = {k: v[:n - 1].copy() for k, v in row.items()}
            row["d"][-1] = GRASP != "critic"
            if GRASP != "critic":
                row["r"][-1] += HELD_REWARD if GRASP == "only" else value(z["vf"][-1:])[0]
        for k, v in row.items():
            cols[k].append(v)
    return {k: torch.from_numpy(np.concatenate(v).astype(np.float32)) for k, v in cols.items()}


def new_learner():
    a, c, t = Actor(), Critic(), Critic()
    t.load_state_dict(c.state_dict())
    return dict(actor=a, critic=c, target=t, round=0, curve=[],
                opt_a=torch.optim.Adam(a.parameters(), LR), opt_c=torch.optim.Adam(c.parameters(), LR))


def update(L, data, steps, dev, train_actor=True):
    """steps TD3-style gradient steps on data (transitions()); train_actor=False: the critic only (WARMUP).
    Returns the last batch's critic loss, the critic's Q of the actor's chunk, how far that chunk is from SmolVLA's (in
    SCALEs) and, if it trained, the actor's loss."""
    a, c, t = L["actor"].to(dev), L["critic"].to(dev), L["target"].to(dev)
    d = {k: v.to(dev) for k, v in data.items()}
    n, norm = len(d["r"]), NORM.to(dev)
    for step in range(steps):
        i = torch.randint(n, (BATCH,), device=dev)
        with torch.no_grad():
            a2 = a(d["x2"][i], d["ref2"][i])
            a2 = a2 + (TARGET_NOISE * torch.randn_like(a2)).clamp(-TARGET_CLIP, TARGET_CLIP) * STEER.to(a2)  # TD3 target smoothing
            y = REWARD_SCALE * d["r"][i] + GAMMA * (1 - d["d"][i]) * torch.min(*t(d["x2"][i], d["p2"][i], a2))
        q1, q2 = c(d["x"][i], d["p"][i], d["a"][i])
        loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        L["opt_c"].zero_grad()
        loss_c.backward()
        L["opt_c"].step()
        if train_actor and step % POLICY_EVERY == 0:
            act = a(d["x"][i], d["ref"][i])
            leash = (((act - d["ref"][i]) / norm) ** 2).sum(-1)
            loss_a = (BETA * leash - torch.min(*c(d["x"][i], d["p"][i], act))).mean()
            L["opt_a"].zero_grad()
            loss_a.backward()
            L["opt_a"].step()
        with torch.no_grad():
            for pt, pc in zip(t.parameters(), c.parameters()):
                pt.lerp_(pc, TAU)
    with torch.no_grad():
        act = a(d["x"][i], d["ref"][i])
        q = torch.min(*c(d["x"][i], d["p"][i], act)).mean().item()
        off = (((act - d["ref"][i]) / norm) ** 2).sum(-1).sqrt().mean().item()
    out = dict(critic_loss=loss_c.item(), q=q, off_smolvla=off)
    if train_actor:  # its first step always trains the actor (step 0)
        out["actor_loss"] = loss_a.item()
    return out


def save(L):
    """learner.pt (to resume) and actor.pt (what the workers load).
    shortcut: the optimizers' state isn't kept (it lives on the GPU): a resumed run restarts Adam's moments"""
    torch.save({k: (v.state_dict() if hasattr(v, "state_dict") else v) for k, v in L.items() if not k.startswith("opt")},
               OUT / "learner.pt")
    torch.save({k: v.cpu() for k, v in L["actor"].state_dict().items()}, OUT / "actor.tmp")
    os.replace(OUT / "actor.tmp", OUT / "actor.pt")  # whole file at once: a worker never reads half of it


def load():
    L = new_learner()
    if (OUT / "learner.pt").exists():
        for k, v in torch.load(OUT / "learner.pt", weights_only=False).items():
            if hasattr(L.get(k), "load_state_dict"):
                L[k].load_state_dict(v)
            else:
                L[k] = v
    return L


def scale_inputs(L, data):
    """Fix the networks' input scaling from data's states (once per learner)."""
    L["actor"].mean.copy_(data["x"].mean(0)), L["actor"].std.copy_(data["x"].std(0).clamp(min=1e-2))
    xp = torch.cat([data["x"], data["p"]], -1)
    for c in (L["critic"], L["target"]):
        c.mean.copy_(xp.mean(0)), c.std.copy_(xp.std(0).clamp(min=1e-2))
    L["scaled"] = True


def train():
    """ROUNDS x (EPISODES pour trials with the current actor, then UTD TD3 steps per new replan)."""
    assert bank is None or not bank.MIX or GRASP == "off", "BANK_MIX trains pours only: set RLT_GRASP=off"
    assert GRASP != "only" or bank is None, "RLT_GRASP=only starts every episode before the grasp: run it without BANK"
    OUT.mkdir(parents=True, exist_ok=True)
    token_model("cpu")  # fail now, not in every worker, if the token isn't trained yet
    dev = runs.device()
    L = load()
    L["wandb_id"] = L.get("wandb_id") or f"rltoken-{int(time.time())}"  # kept in learner.pt: a resumed run continues the same W&B run
    wb = dict(name=f"rltoken{'-' + RUN if RUN else ''}-{MODEL}", id=L["wandb_id"],
              config=dict(model=MODEL, rounds=ROUNDS, episodes=dsrl.EPISODES, delta=DELTA, sigma=SIGMA, grip=GRIP, beta=BETA,
                          grasp=GRASP if grasping() else "off", grasp_from=GRASP_FROM, grasp_share=GRASP_SHARE,
                          gamma=GAMMA, utd=UTD, reward_scale=REWARD_SCALE, warmup=WARMUP, batch=BATCH, lr=LR, tau=TAU))
    wb = dsrl.wb_open(L["curve"], **wb)
    dsrl.catch_up(L, update, transitions, scale_inputs, dev)  # a fresh learner beside recorded pours: learn from them first
    save(L)  # the workers need an actor (fresh: SmolVLA's chunk, plus exploration noise)
    for rnd in range(L["round"], ROUNDS):
        per = dsrl.EPISODES // len(ev.PLANTS)
        n_g = round(GRASP_SHARE * per) if grasping() and rnd >= GRASP_FROM else 0
        units = ([f"{p}-0-{rnd * 100 + i}" for i in range(per - n_g) for p in ev.PLANTS]
                 + [f"{p}-0-{rnd * 100 + bank.GRASP_UNIT + i}" for i in range(n_g) for p in ev.PLANTS]
                 if GRASP != "only" else [f"{p}-0-{rnd * 100 + i}" for p, n in ONLY_EPISODES.items() for i in range(n)])
        if bank is not None and bank.MIX:  # pours only, most from the starts plain is weak on
            units = bank.mix_units(rnd)
        ev.UNITS = units
        ev.main()
        files = sorted((OUT / "data").glob("*.npz"))
        mine = [f for f in files if f.stem in units]
        if not mine:
            print(f"round {rnd}: no pour in this round (none carried?), next round")
            continue
        data = transitions(files)
        if not L.get("scaled"):  # input scaling, fixed from the first round's states
            scale_inputs(L, data)
        new = transitions(mine)
        t0 = time.time()
        stats = update(L, data, UTD * len(new["r"]), dev, train_actor=rnd >= WARMUP)
        ends = [np.load(f) for f in mine]
        pours = [z for z in ends if not ("grasp" in z and z["grasp"][0])] or [dict(end_good=np.nan, watered=np.nan)]
        grasps = [z for z in ends if "grasp" in z and z["grasp"][0]]
        g = (dict(grasp_episodes=len(grasps), handover=round(float(np.mean([str(z["ended"]) in ("hand-over", "poured", "time", "mug back on the table")
                                                                          for z in grasps])), 2),
                  grasp_watered=round(float(np.mean([z["watered"] for z in grasps])), 2)) if grasps else {})
        if GRASP == "only":  # hand-overs per plant
            g |= {f"held_{p}": round(float(np.mean([str(np.load(f)["ended"]) == "hand-over" for f in mine if f.stem.startswith(p)] or [np.nan])), 2)
                  for p in ev.PLANTS}
        if bank is not None and bank.MIX:  # watered per group
            g |= {f"watered_{k}": round(float(np.mean([z["watered"] for f, z in zip(mine, ends) if bank.unit_group(f.stem) == k] or [np.nan])), 2)
                  for k in bank.GROUPS}
        row = dict(round=rnd, episodes=len(mine), replans=len(new["r"]), all_replans=len(data["r"]),
                   drops=round(float(np.mean([z["end_good"] for z in pours])), 2),
                   watered=round(float(np.mean([z["watered"] for z in pours])), 2), **g,
                   reward=round(float(new["r"].sum()) / len(mine), 2), **{k: round(v, 4) for k, v in stats.items()},
                   update_s=round(time.time() - t0))
        L["curve"].append(row)
        L["round"] = rnd + 1
        for k in ("actor", "critic", "target"):
            L[k].cpu()
        save(L)
        dsrl.report(L["curve"])
        wb.log(row, step=rnd)
        print(f"\n=== RL token round {rnd}: {row}\n", flush=True)
    wb.finish()


# ------------------------------------------------------------------------------------------------ grasp episodes
def grasping():
    """Training runs grasp episodes: RLT_GRASP only, or from the bank and not off."""
    return TRAIN and (GRASP == "only" or bank is not None and GRASP != "off")


def grasp_episode():
    """The running trial is a grasp episode (training: RLT_GRASP=only, or bank.run_unit left it no saved grasp; eval:
    RLT_FROM_START or RLT_GRASP=only)."""
    return ((grasping() and (GRASP == "only" or bank._b.get("grasp", "") is None))
            or (not TRAIN and (FROM_START or GRASP == "only")))


def value_features(s, g, plant):
    """What the value model reads at a hand-over, from cheat.state() and cheat.grip() (or a log entry holding both):
    mug mouth vs pot (cm, xyz), tilt, height, finger gap (mm), hand-to-mug (cm), the plant."""
    return np.r_[s["mouth_cm"], s["tilt"], s["up_cm"], g["gap_mm"], g["hand_mug_cm"], [plant == p for p in ev.PLANTS]].astype(np.float32)


def value(vf):
    """value: hand-over features (n, ...) -> the drops plain nets from there (in_target - in_wrong - spilled), from a
    small MLP fit once per process on the bank's training grasps' labels (seconds); its fit on the held-out grasps is
    printed. shortcut: frozen (plain's pour, not the actor's); refit it on the actor's pours if the grasp chases it"""
    if "value" not in _r:
        def rows(held_out):
            X, y = [], []
            for n in bank.grasps(held_out=held_out):
                t = bank.label(n)
                e = next(e for e in t["log"] if e["step"] >= t["carried"])  # the hand-over's replan
                X.append(value_features(e, e, n.split("-")[0])), y.append(t["in_target"] - t["in_wrong"] - t["spilled"])
            return torch.from_numpy(np.array(X)), torch.tensor(y, dtype=torch.float32)
        (X, y), (Xh, yh) = rows(False), rows(True)
        torch.manual_seed(0)
        m, s = X.mean(0), X.std(0).clamp(min=1e-3)
        net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        for _ in range(VALUE_STEPS):
            loss = F.mse_loss(net((X - m) / s)[:, 0], y)
            opt.zero_grad(), loss.backward(), opt.step()
        f = lambda v: net((torch.as_tensor(v, dtype=torch.float32) - m) / s)[:, 0].detach().numpy()
        ph, w = f(Xh), (yh >= 5).numpy()  # watered: at least half the drops in the target pot (rough)
        auc = np.mean([a > b for a in ph[w] for b in ph[~w]]) if w.any() and (~w).any() else float("nan")
        print(f"value model: {len(y)} training grasps; held-out {len(yh)}: corr {np.corrcoef(ph, yh)[0, 1]:.2f}, "
              f"AUC (drops >= 5) {auc:.2f}", flush=True)
        _r["value"] = f
    return _r["value"](vf)


_look, _pour_act = cheat.look, ev.act


def look(s):
    """The replans the actor refines: a grasp episode's from the start, then the pour's (eval of RLT_GRASP=only: plain pours)."""
    return (grasp_episode() and not cheat._run["lifted"]) or ((TRAIN or GRASP != "only") and _look(s))


def act(model, frame, task):
    """pour.act; a grasp episode (critic / value / only) stops at the hand-over, and so do STARTS' trials."""
    chunk = _pour_act(model, frame, task)
    run = cheat._run
    if (TRAIN or STARTS) and grasp_episode() and GRASP != "full" and "carried" in run and "ended" not in run:
        run["ended"] = "hand-over"
        ev.MAX_STEPS = run["env"].env.timestep  # as pour.act: evaluate.trial stops after this step
    return chunk


# at import, so the spawned eval workers get them too: dsrl.py's trial machinery, this file's actor and folders
cheat.noise_policy = pick
cheat.look = look
ev.act = act
dsrl.OUT, dsrl.HUB_DIR = OUT, HUB_DIR  # its trial() saves the replans to OUT/data, its report() uploads OUT
if TRAIN:
    cheat.RESULTS = ev.RESULTS = OUT.parent
elif os.environ.get("RLT") == "eval":  # the pour benchmark (DSRL=eval): its folder names the run, like pour-dsrl's
    cheat.RESULTS = ev.RESULTS = dsrl.ROOT / f"pour-rltoken{'-' + RUN if RUN else ''}{dsrl.pour.tag()}{'-fromstart' if FROM_START else ''}"
if STARTS and not TRAIN:  # grasps.py's train bank: the same starts and seeds, so each trial pairs with plain's there
    ev.reset, ev.HIT = dsrl.reset, "lifted"
    ev.trial_seed = lambda plant, spot, t: 100_000 + 10_000 * ev.PLANTS.index(plant) + t  # grasps.TRAIN_SEED
    ev.UNITS = [f"{p}-0-{t}" for t in range(0, 900, 4) for p in STARTS]  # held out: t % 4 == 0 (bank.HOLD_OUT)
    cheat.RESULTS = ev.RESULTS = dsrl.ROOT / f"starts-rltoken{'-' + RUN if RUN else ''}{'-sampled' if dsrl.SAMPLE else ''}"
if os.environ.get("BANK") and __name__ in ("__main__", "__mp_main__"):  # pours from saved grasps: bank.py (after the patches above)
    import bank
    bank.use()

if __name__ == "__main__":
    if os.environ.get("RLT") == "token":
        train_token()
    elif TRAIN:
        train()
    else:
        ev.main()

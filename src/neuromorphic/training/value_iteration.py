"""Approximate value iteration for a "moves to solved" judge (EXP-073).

The judge learns from its OWN look-ahead through the simulator: a state's target is one move plus
the best child's value under a frozen copy of the judge. EXP-086 adds a two-move target, built
from grandchildren only (`target_depth=2`), and EXP-089 a three-move one from great-grandchildren
only (`target_depth=3`). No distance table is read here; probe and exclusion
lists arrive as plain arguments. Training builds a graph through the spiking encoder in arm A, so
nothing in this module may route through Brain.step or the look-ahead helpers, which run under
no_grad.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromorphic.envs.cube import SOLVED, apply_move, inverse_action, is_solved


READOUTS = ("concept", "wide")


class Judge(nn.Module):
    def __init__(self, encoder_fn, sensory: nn.Module, T: int, content: int, hidden: int = 128,
                 readout: str = "concept"):
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"unknown readout {readout!r}; expected one of {READOUTS}")
        self.encoder_fn = encoder_fn
        self.sensory = sensory
        self.T = T
        self.readout = readout
        n_in = content if readout == "concept" else content + sensory.fc1.out_features
        self.head = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def encode(self, states, generator):
        """Spikes on the judge's device. The generator picks the stream (EXP-084): a CPU generator
        draws on the CPU, exactly as before, and the spikes are then moved (a no-op on CPU), so
        evaluation sees the same random stream on every device. A device generator draws on the
        device, which is faster for training but a different stream."""
        dev = next(self.head.parameters()).device
        if generator is None or generator.device.type == "cpu":
            obs = torch.as_tensor(np.array(states), dtype=torch.long)
            return self.encoder_fn(obs, T=self.T, generator=generator).to(dev)
        obs = torch.as_tensor(np.array(states), dtype=torch.long, device=generator.device)
        return self.encoder_fn(obs, T=self.T, generator=generator)

    def concept(self, states, generator):
        spikes = self.encode(states, generator)
        return self.sensory(spikes).mean(dim=0)

    def _wide(self, states, generator):
        """Concept mean rate then hidden mean rate, from ONE encoding and ONE pass. Mirrors
        SensoryCortex.forward step for step (reset, then fc1 -> lif1 -> fc2 -> lif2 per t)."""
        spikes = self.encode(states, generator)
        s = self.sensory
        s.reset()
        mem1, mem2 = s.mem1, s.mem2
        hidden, concept = [], []
        for t in range(spikes.shape[0]):
            spk1, mem1 = s.lif1(s.fc1(spikes[t]), mem1)
            spk2, mem2 = s.lif2(s.fc2(spk1), mem2)
            hidden.append(spk1)
            concept.append(spk2)
        s.mem1, s.mem2 = mem1, mem2
        return torch.cat([torch.stack(concept).mean(dim=0), torch.stack(hidden).mean(dim=0)],
                         dim=1)

    def features(self, states, generator):
        if self.readout == "concept":
            return self.concept(states, generator)
        return self._wide(states, generator)

    def forward(self, states, generator):
        return F.softplus(self.head(self.features(states, generator))).squeeze(-1)


def judge_from_brain(brain, hidden: int = 128, readout: str = "concept") -> Judge:
    return Judge(brain._encoder, copy.deepcopy(brain.sensory), brain.T, brain.content, hidden,
                 readout)


def random_walk_states(n, max_len, rng, n_actions, exclude, *, start=SOLVED,
                       apply_fn=apply_move):
    out = []
    while len(out) < n:
        s = start
        for _ in range(rng.randint(1, max_len)):
            s = apply_fn(s, rng.randrange(n_actions))
        if s not in exclude:
            out.append(s)
    return out


def bellman_targets(states, jt, n_actions, generator, draws=1, *, apply_fn=apply_move,
                    goal_fn=is_solved):
    with torch.no_grad():
        children = [apply_fn(s, a) for s in states for a in range(n_actions)]
        vals = torch.stack([jt(children, generator) for _ in range(draws)]).mean(dim=0)
        solved_child = torch.tensor([goal_fn(c) for c in children], device=vals.device)
        vals = torch.where(solved_child, torch.zeros_like(vals), vals)
        best = vals.view(len(states), n_actions).min(dim=1).values
        y = 1.0 + best
        solved = torch.tensor([goal_fn(s) for s in states], device=y.device)
        return torch.where(solved, torch.zeros_like(y), y)


def two_move_targets(states, jt, n_actions, generator, draws=1, *, apply_fn=apply_move,
                     goal_fn=is_solved, inverse_fn=inverse_action):
    """EXP-086's target: min over a of 1 if child c_a is solved, else 1 + min over b of (1 if
    c_ab is solved else 1 + V'(c_ab)), with b never undoing a. The judge sees grandchildren only,
    never children. Each state's grandchildren are deduplicated within that state (27 on the
    2x2), never across the batch, so every state costs the same and duplicates in a batch keep
    their own encodings. One batched call per draw, as bellman_targets."""
    with torch.no_grad():
        flat, index = [], []  # index[i][a][b]: position in flat, or None for the backtrack
        for s in states:
            mine, rows = {}, []
            for a in range(n_actions):
                c = apply_fn(s, a)
                row = []
                for b in range(n_actions):
                    if b == inverse_fn(a):
                        row.append(None)
                        continue
                    g = apply_fn(c, b)
                    if g not in mine:
                        mine[g] = len(flat)
                        flat.append(g)
                    row.append(mine[g])
                rows.append(row)
            index.append(rows)
        vals = torch.stack([jt(flat, generator) for _ in range(draws)]).mean(dim=0)
        dev = vals.device
        vals = vals.tolist()
        solved_g = [goal_fn(g) for g in flat]
        out = []
        for s, rows in zip(states, index):
            if goal_fn(s):
                out.append(0.0)
                continue
            best = float("inf")
            for a, row in enumerate(rows):
                if goal_fn(apply_fn(s, a)):
                    best = min(best, 1.0)
                    continue
                inner = min(1.0 if solved_g[k] else 1.0 + vals[k] for k in row if k is not None)
                best = min(best, 1.0 + inner)
            out.append(best)
        return torch.tensor(out, dtype=torch.float32, device=dev)



def three_move_targets(states, jt, n_actions, generator, draws=1, *, apply_fn=apply_move,
                       goal_fn=is_solved, inverse_fn=inverse_action):
    """EXP-089's target: min over a of 1 if child c_a is solved, else 1 + min over b of (1 if
    c_ab is solved, else 1 + min over c of (1 if c_abc is solved else 1 + V'(c_abc))), with no
    move undoing the one before it. Endpoints equal to a child of s (three quarter turns of one
    face) are left out: evaluating V' on a child is the d-1 guess the longer target removes. The
    judge sees 120 great-grandchildren per non-solved state on the 2x2, never a child or
    grandchild, deduplicated within the state and never across the batch. One batched call per
    draw. Kept apart from two_move_targets so depth 2 stays byte-identical."""
    with torch.no_grad():
        flat, index = [], []  # index[i][a][b]: flat positions of the kept endpoints
        for s in states:
            kids = {apply_fn(s, a) for a in range(n_actions)}
            mine, rows = {}, []
            for a in range(n_actions):
                c = apply_fn(s, a)
                row = []
                for b in range(n_actions):
                    if b == inverse_fn(a):
                        row.append(None)
                        continue
                    g = apply_fn(c, b)
                    cell = []
                    for d in range(n_actions):
                        if d == inverse_fn(b):
                            continue
                        e = apply_fn(g, d)
                        if e in kids:
                            continue
                        if e not in mine:
                            mine[e] = len(flat)
                            flat.append(e)
                        cell.append(mine[e])
                    row.append((g, cell))
                rows.append(row)
            index.append(rows)
        vals = torch.stack([jt(flat, generator) for _ in range(draws)]).mean(dim=0)
        dev = vals.device
        vals = vals.tolist()
        solved_e = [goal_fn(e) for e in flat]
        out = []
        for s, rows in zip(states, index):
            if goal_fn(s):
                out.append(0.0)
                continue
            best = float("inf")
            for a, row in enumerate(rows):
                if goal_fn(apply_fn(s, a)):
                    best = min(best, 1.0)
                    continue
                mid = float("inf")
                for entry in row:
                    if entry is None:
                        continue
                    g, cell = entry
                    if goal_fn(g):
                        mid = min(mid, 1.0)
                        continue
                    if cell:
                        mid = min(mid, 1.0 + min(1.0 if solved_e[k] else 1.0 + vals[k]
                                                 for k in cell))
                best = min(best, 1.0 + mid)
            out.append(best)
        return torch.tensor(out, dtype=torch.float32, device=dev)

def sync_target(judge):
    # `judge.sensory` may already have run a live-graph forward (train_step in arm A), which
    # leaves `mem1`/`mem2` as non-leaf tensors attached to that graph. torch's deepcopy protocol
    # raises on a non-leaf tensor, so reset the membrane state to fresh leaf zeros first. This is
    # a strict no-op on the next real forward, which calls `reset()` itself regardless.
    judge.sensory.reset()
    jt = copy.deepcopy(judge)
    for p in jt.parameters():
        p.requires_grad_(False)
    return jt


def make_optimizer(judge, arm):
    if arm in ("A", "W"):
        return torch.optim.Adam([{"params": judge.head.parameters(), "lr": 1e-3},
                                 {"params": judge.sensory.parameters(), "lr": 1e-4}])
    if arm == "B":
        for p in judge.sensory.parameters():
            p.requires_grad_(False)
        return torch.optim.Adam(judge.head.parameters(), lr=1e-3)
    raise ValueError(f"unknown arm {arm!r}")


def train_step(judge, jt, optimizer, states, n_actions, generator, draws=1, target_depth=1):
    if target_depth == 1:
        y = bellman_targets(states, jt, n_actions, generator, draws)
    elif target_depth == 2:
        y = two_move_targets(states, jt, n_actions, generator, draws)
    elif target_depth == 3:
        y = three_move_targets(states, jt, n_actions, generator, draws)
    else:
        raise ValueError(f"target_depth must be 1, 2 or 3, not {target_depth!r}")
    loss = F.mse_loss(judge(states, generator), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss)


def _rank(values):
    """Average ranks (1-indexed), ties sharing the mean of the ranks they span."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation: Pearson correlation of average ranks (ties averaged)."""
    rx = _rank(list(x))
    ry = _rank(list(y))
    n = len(rx)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    dx = [a - mean_rx for a in rx]
    dy = [a - mean_ry for a in ry]
    num = sum(a * b for a, b in zip(dx, dy))
    den = (sum(a * a for a in dx) * sum(b * b for b in dy)) ** 0.5
    # Zero variance in x or y (e.g. every entry tied at one rank) makes the correlation
    # undefined, not zero: NaN, so a degenerate probe cannot silently read as "uncorrelated".
    return num / den if den > 0 else float("nan")


def probe_judge(judge, probe, generator):
    """Score `judge` against a fixed (state, true_distance) probe set.

    All probe states are encoded in ONE batched call under torch.no_grad(), matching the
    batching discipline `bellman_targets` already uses for children.
    """
    states = [s for s, _ in probe]
    dists = [d for _, d in probe]
    with torch.no_grad():
        vals = judge(states, generator).tolist()

    spearman_all = spearman(dists, vals)

    by_dist = {}
    for d, v in zip(dists, vals):
        by_dist.setdefault(d, []).append(v)
    mean_j_by_distance = {str(d): sum(vs) / len(vs) for d, vs in by_dist.items()}

    pairs_7_11 = [(d, v) for d, v in zip(dists, vals) if 7 <= d <= 11]
    if len(pairs_7_11) >= 2:
        d711, v711 = zip(*pairs_7_11)
        spearman_7_11 = spearman(list(d711), list(v711))
    else:
        # Not enough depth-7-to-11 entries in this probe to correlate; NaN so a probe set with
        # no deep entries cannot silently read as "measured, uncorrelated".
        spearman_7_11 = float("nan")

    means_7_11 = [mean_j_by_distance[str(d)] for d in range(7, 12) if str(d) in mean_j_by_distance]
    # Vacuously True with fewer than two distances present: there is no adjacent pair to violate
    # monotonicity, so there is nothing for this flag to catch at that point.
    monotone_7_11 = all(means_7_11[k] < means_7_11[k + 1] for k in range(len(means_7_11) - 1))

    return {
        "spearman_all": spearman_all,
        "spearman_7_11": spearman_7_11,
        "mean_j_by_distance": mean_j_by_distance,
        "monotone_7_11": monotone_7_11,
    }


def _to_cpu(obj):
    """Every tensor in a (nested) state dict moved to the CPU, so a checkpoint saved on a GPU loads
    anywhere with no map_location. On CPU tensors `.cpu()` returns the same tensor."""
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, dict):
        # Same mapping type and module `_metadata` (an OrderedDict state dict carries version
        # info), so a CPU checkpoint pickles exactly as before.
        out = type(obj)((k, _to_cpu(v)) for k, v in obj.items())
        if hasattr(obj, "_metadata"):
            out._metadata = obj._metadata
        return out
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _off_cpu(obj) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.device.type != "cpu"
    if isinstance(obj, dict):
        return any(_off_cpu(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_off_cpu(v) for v in obj)
    return False


def _checkpoint_payload(sd):
    """The state dict itself on CPU, so a CPU checkpoint pickles byte for byte as before (the
    optimizer's dict shares objects between param groups, which any rebuild would split). A CPU
    copy only when some tensor is on a device."""
    return _to_cpu(sd) if _off_cpu(sd) else sd


def _save_checkpoint(ckpt_dir, judge, jt, opt, next_update, rng, generator, probes):
    torch.save(_checkpoint_payload(judge.state_dict()), ckpt_dir / "judge.pt")
    torch.save(_checkpoint_payload(jt.state_dict()), ckpt_dir / "jt.pt")
    torch.save(_checkpoint_payload(opt.state_dict()), ckpt_dir / "opt.pt")
    rstate = rng.getstate()
    state = {
        "update": next_update,
        "random_state": [rstate[0], list(rstate[1]), rstate[2]],
        "generator_state": generator.get_state().tolist(),
        "probes": probes,
    }
    if generator.device.type != "cpu":
        # Only off the CPU, so a CPU run's state.json keeps exactly its old keys (EXP-084).
        state["generator_device"] = generator.device.type
    (ckpt_dir / "state.json").write_text(json.dumps(state))


def train_judge(judge, arm, *, n_updates, batch, max_len, n_actions, exclude, probe, seed,
                sync_every, probe_every, draws, ckpt_dir, log=print, device="cpu",
                target_depth=1, on_batch=None):
    """Resumable approximate value iteration. Deterministic given `seed`: one
    `random.Random(seed)` drives the walks and one `torch.Generator().manual_seed(seed)` drives
    the stochastic encoding. Each probe pass uses its OWN `torch.Generator().manual_seed(seed)`
    (not the training generator): a probe never advances the training RNG, so how many times a
    call happens to probe (including the unconditional probe at the end of a short, resumed call)
    cannot change the training trajectory. It also means every probe in the history is scored
    under identical encoding noise, so a change in spearman_7_11 across checkpoints reflects the
    judge, not encoder randomness.

    `device` (EXP-084): off the CPU, the judge trains there and the training generator lives
    there too (the fast stream, a different trajectory from a CPU run). Probes keep their CPU
    generator, the exact stream. A checkpoint is resumed only on the device kind it was saved on,
    since its generator state belongs to that generator.

    `max_len` (EXP-085) is an int, or a callable taking the absolute update index and returning
    that update's max walk length, so a resumed run continues its schedule where it stopped.

    `target_depth` (EXP-086): 1 is bellman_targets, unchanged; 2 is two_move_targets; 3 is
    three_move_targets (EXP-089). It is not
    stored in the checkpoint, so the caller passes the same value on every resume.

    `on_batch` (EXP-092), when given, is called as `on_batch(update, states)` after each step and
    before that update's checkpoint, with the very list the step trained on. It must not change
    the list or draw from any generator used here.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "state.json"
    device = torch.device(device)
    if state_path.exists():
        saved = json.loads(state_path.read_text()).get("generator_device", "cpu")
        if saved != device.type:
            raise ValueError(f"{state_path}: checkpoint was saved on device {saved!r}, cannot "
                             f"resume it on device {device.type!r}")

    judge.to(device)
    rng = random.Random(seed)
    generator = (torch.Generator() if device.type == "cpu"
                 else torch.Generator(device=device)).manual_seed(seed)
    opt = make_optimizer(judge, arm)
    probes = []
    start = 0
    jt = sync_target(judge)

    if state_path.exists():
        state = json.loads(state_path.read_text())
        judge.load_state_dict(torch.load(ckpt_dir / "judge.pt", map_location="cpu"))
        jt = sync_target(judge)
        jt.load_state_dict(torch.load(ckpt_dir / "jt.pt", map_location="cpu"))
        opt = make_optimizer(judge, arm)
        opt.load_state_dict(torch.load(ckpt_dir / "opt.pt", map_location="cpu"))
        rs = state["random_state"]
        rng.setstate((rs[0], tuple(rs[1]), rs[2]))
        generator.set_state(torch.tensor(state["generator_state"], dtype=torch.uint8))
        start = state["update"]
        probes = state["probes"]

    t0 = time.time()
    loss_last = None
    for update in range(start, n_updates):
        if update % sync_every == 0:
            jt = sync_target(judge)
        ml = max_len(update) if callable(max_len) else max_len
        states = random_walk_states(batch, ml, rng, n_actions, exclude)
        loss_last = train_step(judge, jt, opt, states, n_actions, generator, draws, target_depth)
        if on_batch is not None:
            on_batch(update, states)
        if update % probe_every == 0 or update == n_updates - 1:
            probe_result = probe_judge(judge, probe, torch.Generator().manual_seed(seed))
            probes.append(probe_result)
            _save_checkpoint(ckpt_dir, judge, jt, opt, update + 1, rng, generator, probes)
            log(f"update {update}: loss {loss_last:.6f} "
                f"spearman_7_11 {probe_result['spearman_7_11']}")

    wall_s = time.time() - t0
    final_probe = probes[-1] if probes else probe_judge(judge, probe,
                                                         torch.Generator().manual_seed(seed))
    return {"updates": n_updates, "wall_s": wall_s, "loss_last": loss_last,
            "probes": probes, "final_probe": final_probe}

#!/usr/bin/env python3
"""
Key-value distance-generalization (d_kv) experiments, in the same style as
dist_gen_GrosNever.py (Nevermann & Gros, "Distance generalization in transformers:
why bother with positional encoding?", arXiv:2609.11913).

Gros & Nevermann vary only the distance between source and recall, with the answer
sitting right next to the source (gap fixed). Here we add a SECOND, independent
dimension: the gap between a key and its value.

    ... K7  f f f  V3  [ ..... delay ..... ]  Q  K7  ->  V3
        ^key  gap   ^value                    ^marker ^query key  ^target (recall)
        |<-- d_kv -->|
                    |<------ d_vq ------>|   (value -> query key; analog of the paper's delay)
        |<----------------- d_qk ------------------->|  (key -> query key) = d_kv + d_vq

  d_kv = pos(value)      - pos(key)          1 = adjacent (the Gros & Nevermann case)
  d_vq = pos(query key)  - pos(value)        must be >= 2 (room for the Q marker)
  d_qk = pos(query key)  - pos(key) = d_kv + d_vq     (derived, reported in meta)

Contents
  1. Task-switching-style stream generator (blocks of key-value-recall) - Numpy only
  2. Sanity tools: invariants + shortcut-rule accuracies (heuristics)
  3. Data loading / teacher-forced evaluation over d_kv, d_vq (1-D sweeps + 2-D grid)
  4. Demo / self-test

Token layout (type readable from id):
    0 .. n_filler-1                      filler tokens
    n_filler .. +n_key-1                 KEY tokens
    next n_val ids                       VALUE tokens (classes)
    R = n_base                           start of a random segment (as in Gros & Nevermann)
    Q = n_base + 1                       query marker
Only the token after "Q <key>" is a prediction target (the value bound to that key).

Nuisance variables (so position/recency cannot substitute for binding):
  * blocks are concatenated into a stream and a random window is cut -> absolute position random
  * random lead-in filler before each block
  * n_pairs-1 distractor key-value pairs with the SAME gap d_kv, before and (if room) after the
    queried pair; keys/values sampled without replacement inside a block
  * decoy value tokens scattered outside any key->value gap; one is forced between the queried
    value and the query (when there is room) so "most recent value" is not the answer for d_vq >= 3
  * gap tokens are plain filler: never a key, value, R or Q token
"""
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader


# --------------------------------------------------------------------------- #
# 1. Data: key-value stream generator (numpy)
# --------------------------------------------------------------------------- #
@dataclass
class KVTaskConfig:
    n_filler: int = 64          # filler tokens
    n_key: int = 32             # key tokens
    n_val: int = 16             # value tokens = number of classes (chance = 1/n_val)
    seq_len: int = 256          # context window T
    n_pairs: int = 4            # 1 queried pair + (n_pairs-1) distractor pairs per block
    n_decoys: int = 3           # stray value tokens with no key, never inside a gap
    mu: float = 6.0             # mean duration of a random (R) filler segment
    l_max: int = 9              # Binomial(n=l_max, p=mu/l_max)
    dist_kv: tuple = (1, 9)     # key->value gap d_kv, half-open [lo, hi)
    dist_vq: tuple = (15, 25)   # value->query distance d_vq, half-open [lo, hi), must be >= 2
    lead: tuple = (4, 25)       # extra random lead-in filler per block, half-open [lo, hi)
    min_pos: int = 18           # first positions excluded from loss/accuracy

    # derived ids
    @property
    def n_base(self):
        return self.n_filler + self.n_key + self.n_val

    @property
    def key0(self):
        return self.n_filler

    @property
    def val0(self):
        return self.n_filler + self.n_key

    @property
    def R(self):
        return self.n_base

    @property
    def Q(self):
        return self.n_base + 1

    @property
    def vocab_size(self):
        return self.n_base + 2

    @property
    def num_classes(self):
        return self.n_val


def _pack(rng, m, region_len, block_len, offset):
    """Uniformly random non-overlapping start positions for m blocks inside a region."""
    if m == 0:
        return []
    assert region_len >= m * block_len, "region too small for the requested blocks"
    x = np.sort(rng.integers(0, region_len - m * block_len + 1, size=m))
    return (x + np.arange(m) * block_len + offset).tolist()


class KVTaskGenerator:
    """Generates token streams of concatenated key-value-recall blocks.

    Example block (d_kv = 3, d_vq = 9, n_pairs = 2; K/V = key/value, f = filler):
        R f f f f K2 f f V9  R f f K7 f f V3 f f f f f f  Q K7  V3
        |      lead-in      |   queried pair  |  mid (d_vq-2)  |query| target
    """

    def __init__(self, cfg, seed=0):
        assert cfg.n_key >= cfg.n_pairs and cfg.n_val >= cfg.n_pairs
        assert cfg.dist_kv[0] >= 1 and cfg.dist_vq[0] >= 2, "need d_kv >= 1 and d_vq >= 2"
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    # helper functions
    def _rand_filler(self, k):
        return self.rng.integers(0, self.cfg.n_filler, size=k)

    def _segment_len(self):
        c = self.cfg
        return max(1, int(self.rng.binomial(c.l_max, c.mu / c.l_max)))

    def _sample_dist(self, rng_pair):
        lo, hi = rng_pair
        return lo if hi <= lo else int(self.rng.integers(lo, hi))

    def _filler(self, d):
        """Exactly d tokens made of consecutive random segments (R, filler..., R, filler...)."""
        out = []
        while len(out) < d:
            out.append(self.cfg.R)
            out.extend(self._rand_filler(self._segment_len()).tolist())
        return np.array(out[:d], dtype=np.int64)

    # one block
    def block(self):
        c, rng = self.cfg, self.rng
        g = self._sample_dist(c.dist_kv) # d_kv
        dvq = self._sample_dist(c.dist_vq) # d_vq
        assert g >= 1 and dvq >= 2
        b, m = g + 1, c.n_pairs - 1 # pair footprint, number of distractor pairs
        mid = dvq - 2 # tokens strictly between value and Q marker

        keys = rng.choice(c.n_key, size=c.n_pairs, replace=False)
        vals = rng.choice(c.n_val, size=c.n_pairs, replace=False) # pair 0 = queried pair

        n_after = int(rng.integers(0, min(m, mid // b) + 1))  # distractors after the value
        n_before = m - n_after
        lead = n_before * b + self._sample_dist(c.lead)

        P = lead                                    # key position of the queried pair
        p_val = P + g
        mid0 = P + b                                # first mid position
        Qp = mid0 + mid                             # Q marker
        q_pos = Qp + 1                              # query key
        a_pos = q_pos + 1                           # answer (target)

        blk = np.empty(a_pos + 1, dtype=np.int64)
        blk[:lead] = self._filler(lead)
        blk[mid0:Qp] = self._filler(mid)
        blk[P + 1:p_val] = self._rand_filler(g - 1)                 # gap: plain filler only
        blk[P], blk[p_val] = c.key0 + keys[0], c.val0 + vals[0]
        blk[Qp], blk[q_pos], blk[a_pos] = c.Q, c.key0 + keys[0], c.val0 + vals[0]

        occupied = np.zeros(len(blk), dtype=bool)
        occupied[P:p_val + 1] = True
        starts = _pack(rng, n_before, lead, b, 0) + _pack(rng, n_after, mid, b, mid0)
        for j, s in enumerate(starts, start=1):                     # distractor pairs, same d_kv
            blk[s] = c.key0 + keys[j]
            blk[s + 1:s + g] = self._rand_filler(g - 1)
            blk[s + g] = c.val0 + vals[j]
            occupied[s:s + b] = True

        # decoy values: only in free lead/mid cells (never inside a gap), never the answer value
        free = np.concatenate([np.flatnonzero(~occupied[:lead]),
                               mid0 + np.flatnonzero(~occupied[mid0:Qp])])
        pool = np.setdiff1d(np.arange(c.n_val), [vals[0]])
        chosen = []
        free_mid = free[free >= mid0]
        if len(free_mid) and c.n_decoys > 0:
            chosen.append(int(rng.choice(free_mid)))
        rest = np.setdiff1d(free, chosen)
        k = min(c.n_decoys - len(chosen), len(rest))
        if k > 0:
            chosen += rng.choice(rest, size=k, replace=False).tolist()
        for pos in chosen:
            blk[pos] = c.val0 + int(rng.choice(pool))

        meta = dict(d_kv=g, d_vq=dvq, d_qk=g + dvq, key_pos=P, val_pos=p_val,
                    q_pos=q_pos, ans_pos=a_pos, length=len(blk))
        return blk, meta

    # the actual stream
    def stream(self, min_len):
        """Return (tokens, events, metas).
        events = [(src_start, recall_start, recall_end)] where src_start is the position of the
        queried KEY and the recall is the single value token after the query key.
        metas  = per-block dicts with absolute positions (key_pos, val_pos, q_pos, ans_pos, ...)."""
        toks, events, metas = [], [], []
        while len(toks) < min_len:
            blk, md = self.block()
            base = len(toks)
            toks.extend(blk.tolist())
            for k in ("key_pos", "val_pos", "q_pos", "ans_pos"):
                md[k] += base
            md["block_start"] = base
            events.append((md["key_pos"], md["ans_pos"], md["ans_pos"] + 1))
            metas.append(md)
        return toks, events, metas

    def sample(self):
        """One training/eval window of T+1 tokens and its recall mask."""
        c = self.cfg
        T1 = c.seq_len + 1
        for _ in range(50):          # retry until the window has a scorable recall
            toks, events, _ = self.stream(2 * T1)
            start = int(self.rng.integers(0, len(toks) - T1 + 1))
            mask = np.zeros(len(toks), dtype=bool)
            for src_start, r0, r1 in events:
                if src_start >= start:      # queried key must be visible in the window
                    mask[r0:r1] = True
            w = mask[start:start + T1]
            if w[c.min_pos:].any():
                break
        x = np.asarray(toks[start:start + T1], dtype=np.int64)
        return x, w

    def batch(self, batch_size):
        xs, ms = zip(*(self.sample() for _ in range(batch_size)))
        return np.stack(xs), np.stack(ms)


def format_sequence(x, mask, cfg, raw=False):
    """Filler is printed as its raw id (e.g. 41). Keys/values/markers are labelled K7, V3, R, Q
    for readability; raw=True prints every token as its raw integer id instead."""
    parts = []
    for t, m in zip(x.tolist(), mask.tolist()):
        if raw:
            s = str(t)
        elif t == cfg.R:
            s = "R"
        elif t == cfg.Q:
            s = "Q"
        elif t >= cfg.val0:
            s = f"V{t - cfg.val0}"
        elif t >= cfg.key0:
            s = f"K{t - cfg.key0}"
        else:
            s = str(t)
        parts.append(f"[{s}]" if m else s)
    return " ".join(parts)


def _fixed_cfg(cfg, d_kv, d_vq):
    return KVTaskConfig(**{**asdict(cfg), "dist_kv": (d_kv, d_kv), "dist_vq": (d_vq, d_vq)})


# --------------------------------------------------------------------------- #
# 2. Sanity tools
# --------------------------------------------------------------------------- #
'''
def check_invariants(cfg, n_streams=50, seed=0):
    """Structural checks on generated streams; raises AssertionError on any violation."""
    gen = KVTaskGenerator(cfg, seed=seed)
    is_val = lambda a: (a >= cfg.val0) & (a < cfg.R)
    is_key = lambda a: (a >= cfg.key0) & (a < cfg.val0)
    n = 0
    for _ in range(n_streams):
        toks, _, metas = gen.stream(4 * (cfg.seq_len + 1))
        a = np.asarray(toks)
        for md in metas:
            k, v, q, r = md["key_pos"], md["val_pos"], md["q_pos"], md["ans_pos"]
            assert v - k == md["d_kv"] and q - v == md["d_vq"] and md["d_qk"] == q - k
            assert a[q - 1] == cfg.Q and a[q] == a[k] and a[r] == a[v]
            assert is_key(a[k]) and is_val(a[v])
            gap = a[k + 1:v]
            assert not is_key(gap).any() and not is_val(gap).any() and not (gap >= cfg.R).any(), "gap not plain filler"
            blk = a[md["block_start"]:q - 1]
            assert (blk == a[k]).sum() == 1, "query key must appear exactly once earlier in its block"
            assert (a[k:q - 1] == a[v]).sum() == 1, "answer value must appear exactly once before the query"
            n += 1
    return n


def heuristic_accuracies(cfg, d_kv, d_vq, n_blocks=300, seed=0):
    """Accuracy of simple rules at one (d_kv, d_vq) cell.
      type_rule : value token following the latest earlier occurrence of the query key (intended
                  general solution; must be 1.0)
      recency   : most recent value token before the query  (is 1.0 at d_vq=2, should drop for d_vq>=3)
      adjacent  : token right after the latest earlier key occurrence (only right when d_kv=1)
    Elsewhere the shortcuts score ~0 (never the answer by construction)."""
    ecfg = _fixed_cfg(cfg, d_kv, d_vq)
    gen = KVTaskGenerator(ecfg, seed=seed)
    toks, _, metas = gen.stream(n_blocks * (d_kv + d_vq + 8))
    a = np.asarray(toks)
    is_val = (a >= cfg.val0) & (a < cfg.R)
    hit = {"recency": 0, "adjacent": 0, "type_rule": 0}
    for md in metas:
        q, y = md["q_pos"], a[md["ans_pos"]]
        body = np.arange(len(a)) < q - 1                     # everything before the Q marker
        kp = np.flatnonzero((a == a[q]) & body)[-1]
        hit["recency"] += a[np.flatnonzero(is_val & body)[-1]] == y
        hit["adjacent"] += a[kp + 1] == y
        hit["type_rule"] += a[kp + 1 + np.flatnonzero(is_val[kp + 1:q - 1])[0]] == y
    return {k: v / len(metas) for k, v in hit.items()}
'''

# --------------------------------------------------------------------------- #
# 3. Data loading / evaluation
# --------------------------------------------------------------------------- #
class StreamDataset(IterableDataset):
    """Infinite stream of pre-batched (tokens, mask) tensors."""

    def __init__(self, cfg, batch_size, seed):
        self.cfg, self.bs, self.seed = cfg, batch_size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        gen = KVTaskGenerator(self.cfg, seed=self.seed * 1000 + wid)
        while True:
            x, m = gen.batch(self.bs)
            yield torch.from_numpy(x), torch.from_numpy(m)


def target_mask(mask, min_pos):
    """Mask over next-token targets (target j is token j+1); drops first min_pos tokens."""
    tm = mask[:, 1:].clone()
    tm[:, : max(min_pos - 1, 0)] = False
    return tm


def evaluate_cell(model, cfg, d_kv, d_vq, n_samples, device, seed=12345, chunk=128, use_amp=False):
    """Teacher-forced accuracy on the recall token at one fixed (d_kv, d_vq)."""
    if d_kv + d_vq + 2 > cfg.seq_len - cfg.min_pos:         # key->answer cannot fit in the window
        return float("nan")
    gen = KVTaskGenerator(_fixed_cfg(cfg, d_kv, d_vq), seed=seed + 1000 * d_kv + d_vq)
    correct = total = 0
    for lo in range(0, n_samples, chunk):
        x, m = gen.batch(min(chunk, n_samples - lo))
        x, m = torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x[:, :-1])
        tm = target_mask(m, cfg.min_pos)
        pred = logits.argmax(-1)
        correct += ((pred == x[:, 1:]) & tm).sum().item()
        total += tm.sum().item()
    return correct / total if total else float("nan")


def evaluate_distances(model, cfg, axis, fixed, values, n_samples, device, **kw):
    """1-D sweep. axis='vq': vary d_vq with d_kv=fixed (d_kv=1 -> the Gros & Nevermann setting).
                  axis='kv': vary d_kv with d_vq=fixed (the new key-value dimension)."""
    model.eval()
    if axis == "vq":
        accs = [evaluate_cell(model, cfg, fixed, d, n_samples, device, **kw) for d in values]
    else:
        accs = [evaluate_cell(model, cfg, d, fixed, n_samples, device, **kw) for d in values]
    model.train()
    return accs


def evaluate_grid(model, cfg, kv_values, vq_values, n_samples, device, **kw):
    """2-D sweep -> array [len(kv_values), len(vq_values)] (the 'both dimensions' experiment)."""
    model.eval()
    g = np.array([[evaluate_cell(model, cfg, a, c, n_samples, device, **kw) for c in vq_values]
                  for a in kv_values])
    model.train()
    return g


def run_eval(model, cfg, device, use_amp, kv_values, vq_values, n_samples, fixed_kv=1, fixed_vq=None):
    """The three Stage-4 evaluations: isolated d_vq sweep, isolated d_kv sweep, 2-D grid."""
    fixed_vq = fixed_vq if fixed_vq is not None else cfg.dist_vq[0]
    return {
        "vq_sweep": {"d_kv": fixed_kv, "d_vq": list(vq_values),
                     "acc": evaluate_distances(model, cfg, "vq", fixed_kv, vq_values, n_samples, device, use_amp=use_amp)},
        "kv_sweep": {"d_vq": fixed_vq, "d_kv": list(kv_values),
                     "acc": evaluate_distances(model, cfg, "kv", fixed_vq, kv_values, n_samples, device, use_amp=use_amp)},
        "grid": {"d_kv": list(kv_values), "d_vq": list(vq_values),
                 "acc": evaluate_grid(model, cfg, kv_values, vq_values, n_samples, device, use_amp=use_amp).tolist()},
    }


def plot_results(out, path, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, key, xl, rng_ in ((axs[0], "vq_sweep", "d_vq", cfg["dist_vq"]),
                              (axs[1], "kv_sweep", "d_kv", cfg["dist_kv"])):
        r = out[key]
        ax.plot(r[xl], r["acc"])
        ax.axvspan(rng_[0], rng_[1], alpha=0.15, color="C0")      # training range
        ax.set_xlabel(xl); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    g = out["grid"]
    im = axs[2].imshow(np.array(g["acc"]), origin="lower", vmin=0, vmax=1, aspect="auto")
    axs[2].set_xticks(range(len(g["d_vq"]))); axs[2].set_xticklabels(g["d_vq"], fontsize=6)
    axs[2].set_yticks(range(len(g["d_kv"]))); axs[2].set_yticklabels(g["d_kv"], fontsize=6)
    axs[2].set_xlabel("d_vq"); axs[2].set_ylabel("d_kv")
    fig.colorbar(im, ax=axs[2]); fig.tight_layout(); fig.savefig(path, dpi=150)
    print("saved", path)


'''
# Training loop sketch (needs the Stage-2 Transformer with the PE methods)
def train(args):
    cfg = make_cfg(args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.pos}_kv_seed{args.seed}"

    model = Transformer(cfg.vocab_size, args.d_model, args.layers, args.heads,
                        args.pos, args.dropout, cfg.seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    loader = DataLoader(StreamDataset(cfg, args.batch_size, args.seed), batch_size=None,
                        num_workers=args.workers, prefetch_factor=4 if args.workers else None,
                        persistent_workers=args.workers > 0)
    for step, (x, m) in enumerate(loader, start=1):
        if step > args.steps:
            break
        x, m = x.to(device), m.to(device)
        tm = target_mask(m, cfg.min_pos)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.float()[tm], x[:, 1:][tm])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

    kv_values = list(range(1, args.eval_kv_max + 1, args.eval_step))
    vq_values = list(range(2, args.eval_vq_max + 1, args.eval_step))
    out = {"args": vars(args), "task_config": asdict(cfg),
           **run_eval(model, cfg, device, use_amp, kv_values, vq_values, args.eval_samples)}
    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    plot_results(out, os.path.join(args.out_dir, f"{tag}.png"), asdict(cfg))
'''

# --------------------------------------------------------------------------- #
# 4. Presets, config helper, demo
# --------------------------------------------------------------------------- #
# Training ranges for the three Stage-4 experiments (test beyond them to probe generalization).
PRESETS = {
    "dqk_only": dict(dist_kv=(1, 2), dist_vq=(15, 25)),   # Gros & Nevermann-like: gap fixed at 1, vary distance
    "dkv_only": dict(dist_kv=(1, 9), dist_vq=(20, 21)),   # vary key->value gap, fixed delay
    "joint":    dict(dist_kv=(1, 9), dist_vq=(15, 25)),   # both vary; test the 2-D grid
}


def make_cfg(args):
    kw = dict(PRESETS[args.preset]) if getattr(args, "preset", None) else {}
    return KVTaskConfig(n_filler=args.n_filler, n_key=args.n_key, n_val=args.n_val,
                        seq_len=args.seq_len, n_pairs=args.n_pairs, **kw)


def demo(args, raw=False):
    cfg = make_cfg(args)
    gen = KVTaskGenerator(cfg, seed=args.seed)
    print("Tokens in [brackets] are recall targets (they enter loss/accuracy).\n")
    for _ in range(args.n_samples):
        x, m = gen.sample()
        print(format_sequence(x[: args.show_len], m[: args.show_len], cfg, raw), "\n")


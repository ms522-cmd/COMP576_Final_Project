#!/usr/bin/env python3
"""
d_kv distance-generalization task (key -> value distance), inspired by
Nevermann & Gros, "Distance generalization in transformers: why bother with
positional encoding?" (arXiv:2609.11913).  Independent implementation.

Block layout (all tokens numeric 0..M-1 except the control token K = M):

    [lead: random numerics]  K  k (a #)  [gap: d_qk-2 numerics, value hidden inside]  K  --> v
                             ^key         ^offsets 1 .. d_qk-2 after k                ^query ^target

    d_qk = pos(query K) - pos(key K)
    d_kv = pos(v)       - pos(k)            (offset of the value after the numeric key k)
    v    = (k + d_kv) mod M                 (the hidden relation; never shown to the model)

Nothing marks the value.  The model has to find the key K (G&N-style, by position),
read k, and then search the offsets after k for the one whose token equals
(k + offset) mod M.  The value cannot be found by type,
by a marker, or from k alone.

Uniqueness: every filler token at offset o is drawn uniformly from the M-1 values that
differ from (k + o) mod M, so exactly one offset in the gap satisfies the relation.

No distinct tokens or value marks.  Vocabulary = M numerics + K  ->  vocab_size = M + 1.
Only the token after the query K (the value) is a prediction target.

Presets
  dkv   : d_qk fixed, d_kv trained on small offsets, tested on larger ones  (isolated axis)
  joint : d_qk and d_kv both vary; evaluate the full (d_kv, d_qk) grid

Caveat on M: v depends on d_kv only through d_kv mod M.  If the training d_kv range covers
fewer than M residues, unseen d_kv also needs unseen arithmetic (not just distance
resolution).  make_cfg() warns when this happens.

Contents
  1. Config + block/stream generator (numpy only)
  2. Sanity tools (invariants, shortcut-rule accuracies)
  3. Data loading + teacher-forced evaluation (d_kv sweep, 2-D grid)
  4. Presets, plotting, demo, self-test
"""
import warnings
from dataclasses import dataclass, asdict

import numpy as np

import torch
from torch.utils.data import IterableDataset, DataLoader


# --------------------------------------------------------------------------- #
# 1. Config + generator
# --------------------------------------------------------------------------- #
@dataclass
class KVTaskConfig:
    M: int = 8                  # numeric tokens 0..M-1; value relation is mod M; chance = 1/M
    seq_len: int = 256          # context window T
    dist_qk: tuple = (15, 25)   # d_qk, half-open [lo, hi)
    dist_kv: tuple = (1, 9)     # d_kv, half-open [lo, hi); needs 1 <= d_kv <= d_qk - 2
    lead: tuple = (4, 25)       # random numeric lead-in before each block, half-open
    min_pos: int = 18           # first positions excluded from loss/accuracy

    @property
    def K(self): # control token id
        return self.M

    @property
    def vocab_size(self):
        return self.M + 1


def _max_of(r):
    """Largest value a half-open range (lo, hi) can produce (hi <= lo means fixed at lo)."""
    lo, hi = r
    return lo if hi <= lo else hi - 1


def _values_of(r):
    return range(r[0], _max_of(r) + 1)


def validate_structure(cfg):
    assert cfg.M >= 2, "M must be >= 2"
    assert cfg.dist_kv[0] >= 1, "need d_kv >= 1"
    assert _max_of(cfg.dist_kv) <= cfg.dist_qk[0] - 2, \
        "every sampled d_kv must satisfy d_kv <= d_qk - 2 (max d_kv <= min d_qk - 2)"


def residue_coverage(cfg):
    """Number of distinct d_kv mod M residues in the training range (M = full coverage)."""
    return len({d % cfg.M for d in _values_of(cfg.dist_kv)})


class KVTaskGenerator:
    """Concatenated key-value blocks; see module docstring for the layout."""

    def __init__(self, cfg, seed=0):
        validate_structure(cfg)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def _sample(self, r):
        lo, hi = r
        return lo if hi <= lo else int(self.rng.integers(lo, hi))

    def block(self):
        """One block and its meta (positions are relative to the block start)."""
        c, rng = self.cfg, self.rng
        d_qk = self._sample(c.dist_qk)
        d_kv = self._sample(c.dist_kv)
        assert 1 <= d_kv <= d_qk - 2

        k = int(rng.integers(c.M))
        lead = rng.integers(0, c.M, size=self._sample(c.lead))

        offs = np.arange(1, d_qk - 1)                    # offsets 1 .. d_qk-2 after k
        forbidden = (k + offs) % c.M                     # what the relation would demand there
        t = rng.integers(0, c.M - 1, size=len(offs))
        gap = t + (t >= forbidden)                       # uniform over values != forbidden
        gap[d_kv - 1] = forbidden[d_kv - 1]              ### the true value, v = (k + d_kv) % M
        v = int(gap[d_kv - 1])

        key_pos = len(lead)
        blk = np.concatenate([lead, [c.K, k], gap, [c.K, v]]).astype(np.int64)
        meta = dict(d_qk=d_qk, d_kv=d_kv, k=k, v=v, key_pos=key_pos,
                    val_pos=key_pos + 1 + d_kv, q_pos=key_pos + d_qk,
                    ans_pos=key_pos + d_qk + 1, length=len(blk))
        return blk, meta

    def stream(self, min_len):
        """Return (tokens, events, metas); events = [(key_pos, ans_pos)] in stream coordinates."""
        toks, events, metas = [], [], []
        while len(toks) < min_len:
            blk, md = self.block()
            base = len(toks)
            toks.extend(blk.tolist())
            for name in ("key_pos", "val_pos", "q_pos", "ans_pos"):
                md[name] += base
            md["block_start"] = base
            events.append((md["key_pos"], md["ans_pos"]))
            metas.append(md)
        return toks, events, metas

    def sample(self):
        """One window of T+1 tokens and its target mask (the value tokens only)."""
        c = self.cfg
        T1 = c.seq_len + 1
        for _ in range(50): # retry until the window has a target
            toks, events, _ = self.stream(2 * T1)
            start = int(self.rng.integers(0, len(toks) - T1 + 1))
            mask = np.zeros(len(toks), dtype=bool)
            for key_pos, ans_pos in events:
                if key_pos >= start: # key K must be visible in the window
                    mask[ans_pos] = True
            w = mask[start:start + T1]
            if w[c.min_pos:].any():
                break
        x = np.asarray(toks[start:start + T1], dtype=np.int64)
        return x, w

    def batch(self, batch_size):
        xs, ms = zip(*(self.sample() for _ in range(batch_size)))
        return np.stack(xs), np.stack(ms)


def format_sequence(x, mask, cfg):
    """K printed as K, numerics as integers, prediction targets in [brackets] (just for printing/visual purposes only; not in training)."""
    parts = []
    for t, m in zip(x.tolist(), mask.tolist()):
        s = "K" if t == cfg.K else str(t)
        parts.append(f"[{s}]" if m else s)
    return " ".join(parts)


def _fixed_cfg(cfg, d_kv, d_qk):
    return KVTaskConfig(**{**asdict(cfg), "dist_kv": (d_kv, d_kv), "dist_qk": (d_qk, d_qk)})


# --------------------------------------------------------------------------- #
# 2. Sanity tools
# --------------------------------------------------------------------------- #
def check_invariants(cfg, n_streams=50, seed=0):
    """Structural checks on generated streams; raises AssertionError on any violation."""
    gen = KVTaskGenerator(cfg, seed=seed)
    n = 0
    for _ in range(n_streams):
        toks, _, metas = gen.stream(4 * (cfg.seq_len + 1))
        a = np.asarray(toks)
        for md in metas:
            kp, q, ans = md["key_pos"], md["q_pos"], md["ans_pos"]
            d_qk, d_kv = md["d_qk"], md["d_kv"]
            k = a[kp + 1]
            assert a[kp] == cfg.K and a[q] == cfg.K and q - kp == d_qk
            assert md["val_pos"] - (kp + 1) == d_kv
            assert a[ans] == (k + d_kv) % cfg.M == a[md["val_pos"]]
            gap = a[kp + 2:q]
            assert len(gap) == d_qk - 2 and (gap < cfg.M).all(), "gap must be numeric only"
            assert (a[md["block_start"]:kp] < cfg.M).all(), "lead must be numeric only"
            offs = np.arange(1, d_qk - 1)
            hits = np.flatnonzero(gap == (k + offs) % cfg.M) + 1
            assert len(hits) == 1 and hits[0] == d_kv, "relation must hold at exactly one offset"
            n += 1
    return n


def heuristic_accuracies(cfg, n_blocks=2000, seed=0):
    """Accuracy of simple rules over the cfg's own (training) distribution.
      oracle                : scan offsets for token == (k+offset) % M (must be 1.0)
      copy_key              : answer = k
      best_fixed_offset_key : best single offset after k, always answer that token
      best_fixed_lag_query  : best single lag before the query K, always answer that token
      chance                : 1 / M
    Everything except the oracle should be far below 1 unless the config is degenerate
    (e.g. d_kv and d_qk both fixed makes the value sit at a constant position)."""
    gen = KVTaskGenerator(cfg, seed=seed)
    G = _max_of(cfg.dist_qk)
    off_hit, lag_hit = np.zeros(G + 1), np.zeros(G + 1)
    oracle = copy_key = 0
    for _ in range(n_blocks):
        blk, md = gen.block()
        kp, q, v, k, d_qk = md["key_pos"], md["q_pos"], md["v"], md["k"], md["d_qk"]
        offs = np.arange(1, d_qk - 1)
        gap = blk[kp + 2:q]
        hit = np.flatnonzero(gap == (k + offs) % cfg.M)
        oracle += len(hit) == 1 and gap[hit[0]] == v
        copy_key += k == v
        off_hit[offs] += gap == v
        lag_hit[1:d_qk - 1] += blk[q - np.arange(1, d_qk - 1)] == v
    return {"oracle": oracle / n_blocks, "copy_key": copy_key / n_blocks,
            "best_fixed_offset_key": float(off_hit.max() / n_blocks),
            "best_fixed_lag_query": float(lag_hit.max() / n_blocks),
            "chance": 1.0 / cfg.M}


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


def evaluate_cell(model, cfg, d_kv, d_qk, n_samples, device, seed=12345, chunk=128, use_amp=False):
    """Teacher-forced accuracy on the value token at one fixed (d_kv, d_qk)."""
    if d_kv < 1 or d_kv > d_qk - 2 or d_qk + 2 > cfg.seq_len - cfg.min_pos:
        return float("nan")                              # infeasible cell
    gen = KVTaskGenerator(_fixed_cfg(cfg, d_kv, d_qk), seed=seed + 1000 * d_kv + d_qk)
    correct = total = 0
    with torch.no_grad():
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


def evaluate_dkv(model, cfg, d_qk, kv_values, n_samples, device, **kw):
    """Isolated d_kv sweep at fixed d_qk."""
    model.eval()
    accs = [evaluate_cell(model, cfg, d, d_qk, n_samples, device, **kw) for d in kv_values]
    model.train()
    return accs


def evaluate_grid(model, cfg, kv_values, qk_values, n_samples, device, **kw):
    """2-D sweep -> array [len(kv_values), len(qk_values)]; NaN where d_kv > d_qk - 2."""
    model.eval()
    g = np.array([[evaluate_cell(model, cfg, a, c, n_samples, device, **kw) for c in qk_values]
                  for a in kv_values])
    model.train()
    return g


def run_eval(model, cfg, device, use_amp, kv_values, qk_values, n_samples, fixed_qk=None):
    """The two evaluations: isolated d_kv sweep (fixed d_qk) and the (d_kv, d_qk) grid."""
    fixed_qk = fixed_qk if fixed_qk is not None else cfg.dist_qk[0]
    return {
        "dkv_sweep": {"d_qk": fixed_qk, "d_kv": list(kv_values),
                      "acc": evaluate_dkv(model, cfg, fixed_qk, kv_values, n_samples, device,
                                          use_amp=use_amp)},
        "grid": {"d_kv": list(kv_values), "d_qk": list(qk_values),
                 "acc": evaluate_grid(model, cfg, kv_values, qk_values, n_samples, device,
                                      use_amp=use_amp).tolist()},
    }

# --------------------------------------------------------------------------- #
# 4. Presets, plotting, demo, self-test
# --------------------------------------------------------------------------- #
PRESETS = {
    # isolated d_kv: d_qk fixed (key found at a fixed lag), value offset trained small, tested large
    "dkv":   dict(dist_qk=(32, 33), dist_kv=(1, 9)),
    # both vary: train a box, evaluate the whole (d_kv, d_qk) grid
    "joint": dict(dist_qk=(15, 25), dist_kv=(1, 9)),
}


def make_cfg(preset=None, **overrides):
    params = dict(PRESETS[preset]) if preset else {}
    params.update(overrides)
    for key in ("dist_qk", "dist_kv", "lead"):
        if key in params:
            params[key] = tuple(params[key])
    cfg = KVTaskConfig(**params)
    validate_structure(cfg)
    cov = residue_coverage(cfg)
    if cov < cfg.M:
        warnings.warn(f"training d_kv range covers {cov}/{cfg.M} residues mod M: unseen d_kv "
                      f"will also need unseen arithmetic, not just distance resolution.")
    return cfg


def plot_results(out, path, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    r = out["dkv_sweep"]
    axs[0].plot(r["d_kv"], r["acc"])
    axs[0].axvspan(cfg["dist_kv"][0], _max_of(cfg["dist_kv"]) + 1, alpha=0.15, color="C0")
    axs[0].axhline(1.0 / cfg["M"], ls=":", color="gray")          # chance
    axs[0].set_xlabel("d_kv"); axs[0].set_ylabel("accuracy"); axs[0].set_ylim(0, 1.02)
    axs[0].set_title(f"isolated d_kv (d_qk = {r['d_qk']})", fontsize=9)
    g = out["grid"]
    acc = np.ma.masked_invalid(np.array(g["acc"], dtype=float))
    im = axs[1].pcolormesh(g["d_qk"], g["d_kv"], acc, shading="nearest", vmin=0, vmax=1)
    qlo, qhi = cfg["dist_qk"][0], _max_of(cfg["dist_qk"])
    klo, khi = cfg["dist_kv"][0], _max_of(cfg["dist_kv"])
    axs[1].add_patch(Rectangle((qlo - 0.5, klo - 0.5), qhi - qlo + 1, khi - klo + 1,
                               fill=False, ec="w", lw=1.5))       # training box
    axs[1].set_xlabel("d_qk"); axs[1].set_ylabel("d_kv")
    fig.colorbar(im, ax=axs[1]); fig.tight_layout(); fig.savefig(path, dpi=150)
    print("saved", path)


def demo(preset="dkv", n_samples=1, show_len=120, seed=0, **overrides):
    cfg = make_cfg(preset, **overrides)
    gen = KVTaskGenerator(cfg, seed=seed)
    blk, md = gen.block()
    print(f"one block: d_qk={md['d_qk']} d_kv={md['d_kv']} k={md['k']} -> v=(k+d_kv)%{cfg.M}={md['v']}")
    print(format_sequence(blk, np.arange(len(blk)) == md["ans_pos"], cfg), "\n")
    print("Windows; tokens in [brackets] are targets (they enter loss/accuracy).\n")
    for _ in range(n_samples):
        x, m = gen.sample()
        print(format_sequence(x[:show_len], m[:show_len], cfg), "\n")


def self_test():
    for name in PRESETS:
        cfg = make_cfg(name)
        n = check_invariants(cfg, n_streams=30)
        print(f"[{name}] invariants OK on {n} blocks | residues {residue_coverage(cfg)}/{cfg.M} | "
              f"{heuristic_accuracies(cfg)}")


'''
# Training loop sketch (needs the Stage-2 Transformer with the PE methods)
def train(args):
    cfg = make_cfg(args.preset, M=args.M)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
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
    kv_values = list(range(1, args.eval_kv_max + 1))
    qk_values = list(range(3, args.eval_qk_max + 1, args.eval_step))
    out = {"task_config": asdict(cfg),
           **run_eval(model, cfg, device, use_amp, kv_values, qk_values, args.eval_samples)}

Sanity check/preliminary run
self_test()
demo("dkv", n_samples=1)
'''

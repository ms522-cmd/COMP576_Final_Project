#!/usr/bin/env python3
"""
Distance-generalization experiments with delay-copy task switching.

Independent re-implementation (NOT the authors' code) of Nevermann & Gros tasks
described in paper, "Distance generalization in transformers: why bother with
positional encoding?" (arXiv:2609.11913), Sec. 3 and App. A.

Contents
  1. Task-switching data generator (R / C / S tasks) - Numpy
  2. Distance-generalization evaluation (teacher-forced accuracy vs. delay)
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from dataclasses import dataclass, field, asdict
import sys, types, importlib.util, collections, os
import numpy as np

# --------------------------------------------------------------------------- #
# 1. Data: task-switching generator (using numpy)
# Following parameters are from paper definitions/settings
# --------------------------------------------------------------------------- #
@dataclass
class TaskConfig:
    n_base: int = 128           # data tokens are 0 .. n_base-1
    seq_len:int = 256          # context window T
    memory:int = 10            # m: number of source tokens
    mu: float = 6.0               # mean duration of a random segment
    l_max: int = 9              # Binomial(n=l_max, p=mu/l_max)
    tasks: str = "C"            # any non-empty subset of "CS"
    dist_c: tuple = (15, 25)      # delay range for C, half-open [lo, hi)
    dist_s: tuple = (25, 35)      # delay range for S, half-open [lo, hi)
    min_pos:int = 18           # first positions excluded from loss/accuracy

    # token ids of the control tokens
    @property
    def R(self):
        return self.n_base

    @property
    def C(self):
        return self.n_base + 1

    @property
    def S(self):
        return self.n_base + 2

    @property
    def vocab_size(self):
        return self.n_base + 3


class TaskSwitchGenerator:
    """Generates token streams of concatenated delay-copy blocks.

    Example block (C task, m = 3, d = 9):
        R 3 8 6  C  R 7 2 5 4 R 0 8 3  C  3 8 6
        |  source |   filler (d rand tokens) | recall |
    For S the recall contains only the even-valued source tokens, in order.
    Only the recall tokens are prediction targets.
    """

    def __init__(self, cfg, seed=0):
        assert cfg.tasks and set(cfg.tasks) <= {"C", "S"}, "tasks must be a subset of 'CS'"
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    # Helper functions
    def _rand_tokens(self, k):
        return self.rng.integers(0, self.cfg.n_base, size=k).tolist()

    def _segment_len(self):
        c = self.cfg
        return max(1, int(self.rng.binomial(c.l_max, c.mu / c.l_max)))

    def _sample_dist(self, rng_pair):
        lo, hi = rng_pair
        return lo if hi <= lo else int(self.rng.integers(lo, hi))

    def _filler(self, d):
        """Exactly d tokens made of consecutive random (R) segments."""
        out = []
        while len(out) < d:
            out.append(self.cfg.R)
            out.extend(self._rand_tokens(self._segment_len()))
        return out[:d]

    # the actual streams - creating a task
    def stream(self, min_len):
        """Return (tokens, events). events = [(src_start, recall_start, recall_end)]."""
        c = self.cfg
        toks = []
        events = []
        while len(toks) < min_len:
            task = c.tasks[int(self.rng.integers(len(c.tasks)))]
            ctrl = c.C if task == "C" else c.S
            d = self._sample_dist(c.dist_c if task == "C" else c.dist_s)

            seg = max(self._segment_len(), c.memory)       # random segment >= m tokens
            toks.append(c.R)
            src_start = len(toks) + seg - c.memory
            toks.extend(self._rand_tokens(seg))
            source = toks[-c.memory:]

            toks.append(ctrl)
            toks.extend(self._filler(d))
            toks.append(ctrl)

            recall = source if task == "C" else [t for t in source if t % 2 == 0]
            r0 = len(toks)
            toks.extend(recall)
            events.append((src_start, r0, len(toks)))
        return toks, events

    def sample(self):
        """One training/eval window of T+1 tokens and its recall mask."""
        T1 = self.cfg.seq_len + 1
        toks, events = self.stream(2 * T1)
        start = int(self.rng.integers(0, len(toks) - T1 + 1))
        x = np.asarray(toks[start:start + T1], dtype=np.int64)
        mask = np.zeros(len(toks), dtype=bool)
        for src_start, r0, r1 in events:
            if src_start >= start:          # source must be visible in the window
                mask[r0:r1] = True
        return x, mask[start:start + T1]

    def batch(self, batch_size):
        xs, ms = zip(*(self.sample() for _ in range(batch_size)))
        return np.stack(xs), np.stack(ms)


def format_sequence(x, mask, cfg):
    names = {cfg.R: "R", cfg.C: "C", cfg.S: "S"}
    parts = []
    for t, m in zip(x.tolist(), mask.tolist()):
        s = names.get(t, str(t))
        parts.append(f"[{s}]" if m else s)
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# 2. Model (PyTorch)
# --------------------------------------------------------------------------- #
# to do (need Stage2 for final model configurations with implementable PE methods)



# ----------------------------------------------------------------------- #
# 3. Data loading / training
# ----------------------------------------------------------------------- #
class StreamDataset(IterableDataset):
    """Infinite stream of pre-batched (tokens, mask) tensors."""

    def __init__(self, cfg, batch_size, seed):
        self.cfg, self.bs, self.seed = cfg, batch_size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        gen = TaskSwitchGenerator(self.cfg, seed=self.seed * 1000 + wid)
        while True:
            x, m = gen.batch(self.bs)
            yield torch.from_numpy(x), torch.from_numpy(m)

def target_mask(mask, min_pos):
    """Mask over next-token targets (target j is token j+1); drops first min_pos tokens."""
    tm = mask[:, 1:].clone()
    tm[:, : max(min_pos - 1, 0)] = False
    return tm

def evaluate_distances(model, cfg, task, distances, n_samples,
                        device, seed=12345, chunk=128, use_amp=False):
    """Teacher-forced accuracy on recall tokens for fixed delays (single-task data)."""
    model.eval()
    accs = []
    for d in distances:
        ecfg = TaskConfig(**{**asdict(cfg), "tasks": task,
                                "dist_c": (d, d), "dist_s": (d, d)})
        gen = TaskSwitchGenerator(ecfg, seed=seed + d)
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
        accs.append(correct / total if total else float("nan"))
    model.train()
    return accs

def run_eval(model, cfg, args, device, use_amp, distances, n_samples):
    res = {}
    for task in cfg.tasks:
        res[task] = evaluate_distances(model, cfg, task, distances, n_samples, device,
                                        use_amp=use_amp)
    return res

'''
def train(args):
    cfg = make_cfg(args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.pos}_{cfg.tasks}_seed{args.seed}"

    model = Transformer(cfg.vocab_size, args.d_model, args.layers, args.heads,
                        args.pos, args.dropout, cfg.seq_len).to(device)
    print(f"{tag}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup))
    loader = DataLoader(StreamDataset(cfg, args.batch_size, args.seed), batch_size=None,
                        num_workers=args.workers, prefetch_factor=4 if args.workers else None,
                        persistent_workers=args.workers > 0)

    eval_d = list(range(1, args.eval_max + 1, args.eval_step))
    quick_d = list(range(0, args.eval_max + 1, 10))
    t0 = time.time()
    model.train()
    for step, (x, m) in enumerate(loader, start=1):
        if step > args.steps:
            break
        x, m = x.to(device), m.to(device)
        tm = target_mask(m, cfg.min_pos)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.float()[tm], x[:, 1:][tm])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0:
            print(f"step {step:6d}  loss {loss.item():.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  {time.time()-t0:.0f}s", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            r = run_eval(model, cfg, args, device, use_amp, quick_d, 64)
            for task, a in r.items():
                print(f"  [eval {task}] " + " ".join(f"d{d}:{v:.2f}" for d, v in zip(quick_d, a)),
                        flush=True)

    # final evaluation over the full distance range
    res = run_eval(model, cfg, args, device, use_amp, eval_d, args.eval_samples)
    out = {"args": vars(args), "task_config": asdict(cfg), "distances": eval_d,
            "accuracy": res,
            "cumulative_accuracy": {t: float(np.nansum(a)) for t, a in res.items()}}
    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"{tag}.pt"))
    print("cumulative accuracy (Eq. 3):", out["cumulative_accuracy"])
    if args.plot:
        plot_results(out, os.path.join(args.out_dir, f"{tag}.png"))
'''

# --------------------------------------------------------------------------- #
# 4. Test out sequences
# --------------------------------------------------------------------------- #

# Test sequence
from types import SimpleNamespace
args = SimpleNamespace(n_base=128, seq_len=256, memory=10, tasks="CS",
                       dist_c=(15, 25), dist_s=(15, 25), seed=0, n_samples=3, show_len=120)

def make_cfg(args):
    return TaskConfig(n_base=args.n_base, seq_len=args.seq_len, memory=args.memory,
                      tasks="".join(sorted(set(args.tasks.upper()))),
                      dist_c=tuple(args.dist_c), dist_s=tuple(args.dist_s))

import matplotlib
import matplotlib.pyplot as plt

def plot_results(out, path):
    matplotlib.use("Agg")
    cfg = out["task_config"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for task, acc in out["accuracy"].items():
        ax.plot(out["distances"], acc, label=task)
        lo, hi = cfg["dist_c"] if task == "C" else cfg["dist_s"]
        ax.axvspan(lo, hi, alpha=0.15, color="C0" if task == "C" else "C3")
    ax.set_xlabel("distance"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150)
    print("saved", path)


def demo(args):
    cfg = make_cfg(args)
    gen = TaskSwitchGenerator(cfg, seed=args.seed)
    print("Tokens in [brackets] are recall targets (they enter loss/accuracy).\n")
    for _ in range(args.n_samples):
        x, m = gen.sample()
        print(format_sequence(x[: args.show_len], m[: args.show_len], cfg), "\n")

#!/usr/bin/env python3
"""
Stage 4 harness: train / evaluate the Stage 2 Transformer (Stage 1 best config, all five PE methods)
on the two synthetic distance-generalization tasks (imported task modules):

    gn : Gros & Nevermann delay-copy tasks  (stage3_dist_qk*.py) - isolated d_qk  (C, S, CS)
    kv : relation-based key->value task     (stage3_dist_kv*.py) - isolated d_kv ('kv' preset)
                                                                    and d_kv x d_qk grid ('joint' preset)

Model = Stage 2 `TransformerQAModel` (same blocks, PE methods, causal attention) with only the readout
changed to a per-position LM head (TransformerLM).  The architecture is read from
`stage2.start_config`, so it cannot drift from the Stage 2 / Stage 1 configuration.
  * padding_idx=None: Stage 2 uses padding_idx=0, which would freeze token id 0 at a zero vector.
    In these tasks id 0 is a real data token and there is no padding (fixed-length windows).
  * the output layer has vocab_size outputs (it is the old `classifier`, now an LM head).

Metrics (all computed by build_sweeps(); nothing is stored that cannot be recomputed from a result JSON)
  in-range acc / DistGen acc : mean raw accuracy inside / outside the training range (notebook columns)
  Eq.3 (gn)                  : G&N cumulative accuracy, sum_{d=1..120} acc(d)   (scaled mean*120 if the
                               evaluated distances are not exactly 1..120; flagged in the printout)
  P (Eq.2), reach, S_total   : chance-corrected P_out / P_in, contiguous reach beyond training, total
  grid regions (kv)          : mean accuracy in-dist / OOD d_kv / OOD d_qk / OOD both

"""
# --------------------------------------------------------------------------- #
# 0. Previous stage & module imports
# --------------------------------------------------------------------------- #
import argparse
import gc
import importlib
import json
import random
import tempfile
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:                                    # notebook display; plain print elsewhere
    from IPython.display import display
except ImportError:                     # pragma: no cover
    def display(x):
        print(x)


def _import_first(*names):
    for n in names:
        try:
            return importlib.import_module(n)
        except ModuleNotFoundError as e:
            if e.name != n: # surfaces a missing dependency *inside* the module
                raise
    raise ModuleNotFoundError(f"none of {names} found next to stage4.py")


qk = _import_first("stage3_dist_qk", "stage3_dist_qk_updated", "stage3_dist_qk_updated_")
dkv = _import_first("stage3_dist_kv", "stage3_dist_dkv_updated", "stage3_dist_dkv_updated_",
                    "stage3_dist_dkv_updated__1")
from stage2 import (TransformerQAModel, PE_METHODS, PE_NAMES, normalize_mode,
                    start_config as STAGE2_CONFIG)

# --------------------------------------------------------------------------- #
# 1. Configuration
# --------------------------------------------------------------------------- #
# Architecture = the Stage 2 final model (Stage 1 best config).  Read from stage2.start_config.
MODEL_CONFIG = {k: STAGE2_CONFIG[k] for k in (
    "d_model", "ff_dim", "num_layers", "num_heads", "dropout", "causal", "position_mode",
    "query_chunk_size", "score_budget")}


@dataclass
class TrainConfig:
    # optimizer / lr / weight decay follow Stage 2 (start_config: adam, 3e-4, wd 0.0).
    # NOTE: the previous Stage 4 used AdamW + wd 1e-4; to restore it: TrainConfig(optimizer="adamw",
    # weight_decay=1e-4).  Keep one setting across all PE methods.
    optimizer: str = STAGE2_CONFIG["optimizer"]
    lr: float = STAGE2_CONFIG["lr"]
    weight_decay: float = STAGE2_CONFIG["weight_decay"]
    scheduler: str = STAGE2_CONFIG["scheduler"] # ReduceLROnPlateau on validation CE, stepped every eval_every steps
    lr_factor: float = 0.5 # same as Stage 1
    lr_patience: int = 3 # in units of evaluations (Stage 1: epochs)
    min_lr: float = 1e-5
    batch_size: int = 64
    steps: int = 20000
    eval_every: int = 500
    val_batches: int = 8 # fixed held-out batches for validation / plateau signal
    log_every: int = 100
    grad_clip: float = 1.0
    workers: int = 0
    seed: int = 420 # same SEED as Stage 1-2


EQ3_DMAX = 120 # G&N Eq. 3: sum over d = 1..120

DEFAULT_EVAL = dict(
    n_samples=128,                                       # windows per distance / grid cell
    gn_distances=list(range(1, EQ3_DMAX + 1)),           # G&N Eq. 3 grid (d = 1..120)
    kv_values=list(range(1, 31)),                        # isolated d_kv sweep (d_kv <= d_qk - 2 is feasible)
    fixed_qk=None,                                       # d_qk for the d_kv sweep; None -> largest training d_qk
    kv_grid_values=[1, 2, 4, 6, 8, 12, 16, 24, 32, 40],  # grid rows (d_kv)
    qk_values=[5, 10, 15, 20, 24, 30, 40, 60, 80, 100],  # grid columns (d_qk)
)

def merge_eval(ev):
    """DEFAULT_EVAL + overrides.  Accepts the old key `vq_values` as an alias of `qk_values`."""
    ev = dict(ev or {})
    if "vq_values" in ev and "qk_values" not in ev:
        ev["qk_values"] = ev.pop("vq_values")
    ev.pop("vq_values", None)
    return {**DEFAULT_EVAL, **ev}


# --------------------------------------------------------------------------- #
# 2. Model: Stage 2 Transformer with a per-position LM head
# --------------------------------------------------------------------------- #
class TransformerLM(TransformerQAModel):
    """Stage 2 TransformerQAModel with next-token (per-position) logits.
    forward(ids) -> [B, T, vocab_size].  `lengths` is optional (default: every window is full)."""
    def __init__(self, vocab_size, **kw):
        kw.setdefault("padding_idx", None) # id 0 is a real token here
        super().__init__(vocab_size, num_classes=vocab_size, **kw) # self.classifier = LM head

    def forward(self, ids, lengths=None):
        if lengths is None:
            lengths = torch.full((ids.size(0),), ids.size(1), device=ids.device, dtype=torch.long)
        return self.classifier(self.hidden_states(ids, lengths))


def build_model(model_cfg, vocab_size, seq_len):
    cfg = {**MODEL_CONFIG, **model_cfg}
    mode = normalize_mode(cfg["position_mode"])
    return TransformerLM(
        vocab_size, d_model=cfg["d_model"], num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
        ff_dim=cfg["ff_dim"], dropout=cfg["dropout"], position_mode=mode, causal=cfg["causal"],
        # APE table covers the window. Distance generalization changes distances inside a
        # fixed-length window, so APE is never asked for positions beyond seq_len here.
        max_length=seq_len if mode == "ape" else None,
        query_chunk_size=cfg["query_chunk_size"], score_budget=cfg["score_budget"])


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(saved["model_config"], saved["vocab_size"], saved["seq_len"])
    net.load_state_dict(saved["model_state_dict"])
    return net.to(device).eval()


def check_stage2_model():
    """Guard: the Stage 4 architecture is exactly the Stage 2 / Stage 1 final configuration."""
    for k, v in MODEL_CONFIG.items():
        assert STAGE2_CONFIG[k] == v, f"MODEL_CONFIG[{k}] differs from stage2.start_config"
    assert tuple(PE_METHODS) == ("nope", "sinusoidal", "ape", "rope", "alibi")
    c = MODEL_CONFIG
    return (f"Stage 2 model: d_model={c['d_model']}, ff={c['ff_dim']}, {c['num_layers']} layers x "
            f"{c['num_heads']} heads, dropout={c['dropout']}, causal={c['causal']}; PE in {list(PE_METHODS)}")


# --------------------------------------------------------------------------- #
# 3. Generalization metrics shared by the G&N (d_qk) and d_kv tasks
# --------------------------------------------------------------------------- #
"""Eq. 3 analog (cumulative accuracy), Eq. 2 analog (P = P_out / P_in), chance correction,
'reach', and region means for the (d_kv, d_qk) grid.
"""
def _mean(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def chance_corrected(acc, M):
    """(acc - 1/M) / (1 - 1/M), clipped to [0,1]; NaN (infeasible cells) preserved."""
    a = np.asarray(acc, dtype=float)
    return np.clip((a - 1.0 / M) / (1.0 - 1.0 / M), 0.0, 1.0)


def cumulative_accuracy(acc):
    """Eq. 3 analog: sum of accuracy over consecutive distances (step 1), NaNs skipped.
    Used for Distance Generalization (d_qk task)"""
    return float(np.nansum(np.asarray(acc, dtype=float)))


def dkv_generalization(d_kv, acc, kv_train_max, M):
    """Isolated sweep (fixed other distance). Chance-corrected Eq. 3 / Eq. 2 analogs."""
    d, a = np.asarray(d_kv), chance_corrected(acc, M)
    inn, out = d <= kv_train_max, (d > kv_train_max) & np.isfinite(a)
    P_in, P_out = np.nansum(a[inn]), np.nansum(a[out])
    return dict(S_total=float(np.nansum(a)), P_in=float(P_in), P_out=float(P_out),
                P=float(P_out / P_in) if P_in > 0 else float("nan"),
                mean_ood=float(np.nanmean(a[out])) if out.any() else float("nan"),
                n_in=int(inn.sum()), n_out=int(out.sum()))


def reach(d_kv, acc, kv_train_max, M, tau=0.5):
    """Largest contiguous distance beyond training with chance-corrected acc >= tau (0 if none)."""
    d, a = np.asarray(d_kv), chance_corrected(acc, M)
    r = 0
    for x, v in sorted(zip(d, a)):
        if x <= kv_train_max:
            continue
        if np.isfinite(v) and v >= tau:
            r = int(x - kv_train_max)
        else:
            break
    return r


def grid_regions(grid, kv_vals, qk_vals, kv_train, qk_train, M, corrected=True):
    """Mean accuracy per region of the (d_kv, d_qk) grid; train ranges inclusive.
    corrected=True -> chance-corrected, False -> raw accuracy (notebook-style)."""
    g = chance_corrected(grid, M) if corrected else np.asarray(grid, dtype=float)
    kv, qk_ = np.asarray(kv_vals)[:, None], np.asarray(qk_vals)[None, :]
    ikv = (kv >= kv_train[0]) & (kv <= kv_train[1])
    iqk = (qk_ >= qk_train[0]) & (qk_ <= qk_train[1])
    reg = {"in_dist": ikv & iqk, "ood_kv_only": ~ikv & iqk,
           "ood_qk_only": ikv & ~iqk, "ood_both": ~ikv & ~iqk}
    return {k: (float(np.nanmean(g[m])) if (m & np.isfinite(g)).any() else float("nan"),
                int((m & np.isfinite(g)).sum()))
            for k, m in reg.items()}


def _train_bounds(rng):
    """Inclusive (lo, hi) of a half-open training range (lo, hi); hi <= lo means a fixed value."""
    lo, hi = rng
    return (lo, lo) if hi <= lo else (lo, hi - 1)


def sweep_metrics(x, acc, rng, M, eq3_dmax=EQ3_DMAX):
    """All scalar metrics of one 1-D distance sweep (raw fractions + chance-corrected terms)."""
    x, a = np.asarray(x), np.asarray(acc, dtype=float)
    lo, hi = _train_bounds(rng)
    ok = np.isfinite(a)
    inn, shorter, longer = ok & (x >= lo) & (x <= hi), ok & (x < lo), ok & (x > hi)
    exact = bool(eq3_dmax and len(x) == eq3_dmax and (x == np.arange(1, eq3_dmax + 1)).all())
    if eq3_dmax:
        eq3 = cumulative_accuracy(a) if exact else _mean(a) * eq3_dmax    # scaled if coarse grid
    else:
        eq3 = float("nan")
    m = dict(chance=1.0 / M, train_lo=int(lo), train_hi=int(hi),
             in_range_acc=_mean(a[inn]), dist_gen_acc=_mean(a[shorter | longer]),
             shorter_acc=_mean(a[shorter]), longer_acc=_mean(a[longer]), mean_acc=_mean(a),
             eq3=float(eq3), eq3_exact=exact, n_points=int(ok.sum()))
    m.update(dkv_generalization(x, a, hi, M))
    m["reach"] = reach(x, a, hi, M)
    return m


def build_sweeps(out):
    """Uniform view of one run's 1-D sweeps (works for fresh results and reloaded JSONs).
    -> list of dict(key, label, x, acc, xl, rng, M, metrics)."""
    c, name, sw = out["task_config"], out["task"], []
    if "accuracy" in out:                                           # gn: isolated d_qk (delay)
        for k, acc in out["accuracy"].items():
            rng = c["dist_c"] if k == "C" else c["dist_s"]
            sw.append(dict(key=f"d_qk_{k}", label=f"{name} | d_qk ({k})", x=out["distances"], acc=acc,
                           xl="d_qk (delay)", rng=tuple(rng), M=c["n_base"], eq3_dmax=EQ3_DMAX))
    else:                                                           # kv: isolated d_kv
        s = out["dkv_sweep"]
        sw.append(dict(key="d_kv", label=f"{name} | d_kv @ d_qk={s['d_qk']}", x=s["d_kv"], acc=s["acc"],
                       xl="d_kv", rng=tuple(c["dist_kv"]), M=c["M"], eq3_dmax=None))
    for s in sw:
        s["x"], s["acc"] = np.asarray(s["x"]), np.asarray(s["acc"], dtype=float)
        s["metrics"] = sweep_metrics(s["x"], s["acc"], s["rng"], s["M"], s.pop("eq3_dmax"))
    return sw


def grid_summary(out):
    """Region means of the kv grid (raw and chance-corrected); None for gn runs."""
    if "grid" not in out:
        return None
    c, g = out["task_config"], out["grid"]
    G, M = np.asarray(g["acc"], dtype=float), c["M"]
    kv_tr, qk_tr = _train_bounds(c["dist_kv"]), _train_bounds(c["dist_qk"])
    args = (G, g["d_kv"], g["d_qk"], kv_tr, qk_tr, M)
    return dict(raw=grid_regions(*args, corrected=False), corrected=grid_regions(*args, corrected=True),
                mean_acc=_mean(G), chance=1.0 / M, kv_train=list(kv_tr), qk_train=list(qk_tr))


def collect_metrics(out):
    """JSON-able metrics block stored in every result file."""
    return {"sweeps": {s["key"]: s["metrics"] for s in build_sweeps(out)}, "grid": grid_summary(out)}


# --------------------------------------------------------------------------- #
# 4. Task adapter: one interface over the two task generator modules
# --------------------------------------------------------------------------- #
#  * evaluation grids live in DEFAULT_EVAL (gn_distances, kv_values, kv_grid_values, qk_values, fixed_qk)
#  * `fixed_qk` (d_qk of the isolated d_kv sweep) defaults to the largest *training* d_qk (32 for 'dkv',
#    24 for 'joint').  A larger value makes the sweep also OOD in d_qk.
#  * Task family: common function for generator, target_mask, StreamDataset, format_sequence and an
#    evaluate() that returns a dict understood by build_sweeps()/grid_summary().
class Task:
    """Wraps (generator module, config)."""
    def __init__(self, family, cfg, label):
        assert family in ("gn", "kv")
        self.family, self.cfg, self.label = family, cfg, label
        self.mod = qk if family == "gn" else dkv
        self.vocab_size, self.seq_len, self.min_pos = cfg.vocab_size, cfg.seq_len, cfg.min_pos

    @property
    def chance_classes(self):
        """Number of equally likely target values (chance accuracy = 1 / chance_classes)."""
        return self.cfg.n_base if self.family == "gn" else self.cfg.M

    def generator(self, seed):
        return (qk.TaskSwitchGenerator if self.family == "gn" else dkv.KVTaskGenerator)(self.cfg, seed=seed)

    def stream_dataset(self, batch_size, seed):
        return self.mod.StreamDataset(self.cfg, batch_size, seed)

    def val_batches(self, n, batch_size, seed):
        gen = self.generator(seed)
        return [gen.batch(batch_size) for _ in range(n)]

    def show(self, n=2, show_len=120, seed=0):
        gen = self.generator(seed)
        for _ in range(n):
            x, m = gen.sample()
            print(self.mod.format_sequence(x[:show_len], m[:show_len], self.cfg), "\n")

    def evaluate(self, model, device, use_amp, ev):
        """Distance-generalization evaluation -> JSON-able dict (metrics are derived by build_sweeps)."""
        ev = merge_eval(ev)
        if self.family == "gn":
            with torch.no_grad():
                acc = {t: qk.evaluate_distances(model, self.cfg, t, ev["gn_distances"], ev["n_samples"],
                                                device, use_amp=use_amp) for t in self.cfg.tasks}
            eq3 = {t: sweep_metrics(ev["gn_distances"], a, self.cfg.dist_c if t == "C" else self.cfg.dist_s,
                                    self.cfg.n_base)["eq3"] for t, a in acc.items()}
            return {"distances": list(ev["gn_distances"]), "accuracy": acc, "cumulative_accuracy": eq3}
        fixed_qk = ev["fixed_qk"] or _train_bounds(self.cfg.dist_qk)[1]
        kv_vals = list(ev["kv_values"])
        # grid axes always contain the training bounds, so the in-distribution region is never empty
        kv_grid = sorted(set(ev["kv_grid_values"] or kv_vals) | set(_train_bounds(self.cfg.dist_kv)))
        qk_vals = sorted(set(ev["qk_values"]) | set(_train_bounds(self.cfg.dist_qk)))
        sweep = dkv.evaluate_dkv(model, self.cfg, fixed_qk, kv_vals, ev["n_samples"], device, use_amp=use_amp)
        grid = dkv.evaluate_grid(model, self.cfg, kv_grid, qk_vals, ev["n_samples"], device, use_amp=use_amp)
        return {"dkv_sweep": {"d_qk": fixed_qk, "d_kv": kv_vals, "acc": sweep},
                "grid": {"d_kv": kv_grid, "d_qk": qk_vals, "acc": np.asarray(grid).tolist()}}


def make_task(family, gn_tasks="C", preset="joint", overrides=None):
    overrides = overrides or {}
    if family == "gn":
        cfg = qk.TaskConfig(tasks="".join(sorted(set(gn_tasks.upper()))), **overrides)
        return Task("gn", cfg, f"gn_{cfg.tasks}")
    cfg = dkv.make_cfg(preset, **overrides) # validates ranges; warns on incomplete residue coverage
    return Task("kv", cfg, f"kv_{preset}")


# --------------------------------------------------------------------------- #
# 5. Training
# --------------------------------------------------------------------------- #
#  * the loss is next-token CE on target positions only (qk.target_mask == dkv.target_mask).  kv has ONE
#    target per ~45-token block (~2% of positions), gn ~15%: kv needs more windows per useful gradient.
#  * `val` is a fixed set of held-out in-distribution batches (training distance ranges); it drives the
#    plateau scheduler and best-checkpoint selection.  It says nothing about distance generalization.
#  * the best-validation checkpoint is restored before evaluation.
def reset_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr) # no weight decay, as in Stage 1-2
    raise ValueError(f"unknown optimizer {name}")


def autocast(device, use_amp):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)


@torch.no_grad()
def masked_eval(model, batches, min_pos, device, use_amp):
    """Teacher-forced CE and accuracy on target tokens only, for fixed held-out batches."""
    model.eval()
    tot, correct, n = 0.0, 0, 0
    for x, m in batches:
        x, m = torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)
        with autocast(device, use_amp):
            logits = model(x[:, :-1])
        tm = qk.target_mask(m, min_pos)
        tgt, lg = x[:, 1:][tm], logits.float()[tm]
        tot += F.cross_entropy(lg, tgt, reduction="sum").item()
        correct += (lg.argmax(-1) == tgt).sum().item()
        n += tgt.numel()
    model.train()
    return tot / max(n, 1), correct / max(n, 1)


def train(task, model_cfg, tc, device, verbose=True):
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    reset_seed(tc.seed)
    model = build_model(model_cfg, task.vocab_size, task.seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mode = normalize_mode({**MODEL_CONFIG, **model_cfg}["position_mode"])
    tag = f"{task.label}_{mode}_seed{tc.seed}"
    if verbose:
        print(f"{tag}: {n_params / 1e6:.2f}M params on {device} (bf16={use_amp})")

    opt = make_optimizer(tc.optimizer, model.parameters(), tc.lr, tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=tc.lr_factor, patience=tc.lr_patience, min_lr=tc.min_lr)
    loader = DataLoader(task.stream_dataset(tc.batch_size, tc.seed), batch_size=None,
                        num_workers=tc.workers, prefetch_factor=4 if tc.workers else None,
                        persistent_workers=tc.workers > 0)
    val = task.val_batches(tc.val_batches, tc.batch_size, seed=tc.seed + 999_999)

    hist = {"step": [], "train_ce": [], "valid_ce": [], "valid_acc": [], "lr": []}
    best_val, best_step, best_w = float("inf"), 0, None
    run_loss, run_n, t0 = 0.0, 0, time.perf_counter()
    model.train()
    for step, (x, m) in enumerate(loader, start=1):
        if step > tc.steps:
            break
        x, m = x.to(device), m.to(device)
        tm = qk.target_mask(m, task.min_pos)
        if not tm.any():
            continue
        opt.zero_grad(set_to_none=True)
        with autocast(device, use_amp):
            logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.float()[tm], x[:, 1:][tm])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        run_loss += loss.item(); run_n += 1

        if verbose and step % tc.log_every == 0:
            print(f"step {step:6d}  loss {loss.item():.4f}  lr {opt.param_groups[0]['lr']:.1e}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        if step % tc.eval_every == 0 or step == tc.steps:
            vce, vacc = masked_eval(model, val, task.min_pos, device, use_amp)
            sched.step(vce) # plateau scheduler on validation CE
            hist["step"].append(step); hist["train_ce"].append(run_loss / max(run_n, 1))
            hist["valid_ce"].append(vce); hist["valid_acc"].append(vacc)
            hist["lr"].append(opt.param_groups[0]["lr"])
            run_loss, run_n = 0.0, 0
            if verbose:
                print(f"  [eval @ {step}] train CE {hist['train_ce'][-1]:.4f} | val CE {vce:.4f} | "
                      f"val acc {100 * vacc:.1f}% | lr {hist['lr'][-1]:.1e}", flush=True)
            if vce < best_val - 1e-4:
                best_val, best_step = vce, step
                best_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_w is not None:
        model.load_state_dict(best_w)
    model.to(device)
    hist.update(best_step=best_step, best_valid_ce=best_val, seconds=time.perf_counter() - t0,
                n_params=n_params)
    if verbose:
        print(f"  training done: best val CE {best_val:.4f} @ step {best_step} | "
              f"{hist['seconds'] / 60:.1f} min", flush=True)
    return model, hist, tag, use_amp


# --------------------------------------------------------------------------- #
# 6. Experiment loop
# --------------------------------------------------------------------------- #
#  * run_sweep() skips finished (experiment, seed, PE) runs and rewrites sweep_summary.csv after each run
#  * results are saved as <out_dir>/<experiment>/<tag>.json / .pt / .png ; reload with load_results()
EXPERIMENTS = {
    # isolated d_qk: Gros & Nevermann delay copy (paper Fig. 2: C and S each trained on delays 15-25)
    "gn_C":     dict(family="gn", gn_tasks="C"),
    "gn_S":     dict(family="gn", gn_tasks="S", overrides={"dist_s": (15, 25)}),
    # task switching (C trained on [15,25), S on [25,35)) as in Fig. 4 of paper
    "gn_CS":    dict(family="gn", gn_tasks="CS"),
    # isolated d_kv: d_qk fixed (32), d_kv trained on [1,9), swept up to d_qk-2
    "kv":   dict(family="kv", preset="dkv"),
    # d_kv and d_qk both vary in training; isolated d_kv sweep (d_qk = 24) + (d_kv x d_qk) grid
    "kv_joint": dict(family="kv", preset="joint"),
}
DEFAULT_SWEEP = ("gn_C", "gn_S", "kv", "kv_joint")


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def run_experiment(task, pe, tc, device, out_dir, ev=None, plot=False, verbose=True, show=False):
    ev = merge_eval(ev)
    model_cfg = {**MODEL_CONFIG, "position_mode": pe}
    if verbose:
        print(check_stage2_model())
    model, hist, tag, use_amp = train(task, model_cfg, tc, device, verbose=verbose)
    t_eval = time.perf_counter()
    res = task.evaluate(model, device, use_amp, ev)
    out = {"tag": tag, "pe": pe, "task": task.label, "model_config": model_cfg,
           "train_config": asdict(tc), "task_config": asdict(task.cfg), "eval_config": ev,
           "history": hist, **res}
    out["metrics"] = collect_metrics(out)
    path = None
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{tag}.json", "w") as f:
            json.dump(out, f, indent=1, default=_json_default)
        torch.save({"model_state_dict": model.state_dict(), "model_config": model_cfg,
                    "vocab_size": task.vocab_size, "seq_len": task.seq_len,
                    "task_config": asdict(task.cfg)}, out_dir / f"{tag}.pt")
        path = out_dir / f"{tag}.png"
    if plot:
        plot_run(out, path, show=show)
    if verbose:
        print(f"  evaluation: {time.perf_counter() - t_eval:.0f}s")
        print(format_run_summary(out))
    return out


def _best_idx(h):
    return h["step"].index(h["best_step"]) if h["best_step"] in h["step"] else -1


def _best_val_acc(h):
    return h["valid_acc"][_best_idx(h)] if h["valid_acc"] else float("nan")


def summarize(out, name):
    """One flat row per run, for the comparison table / sweep CSV."""
    h = out["history"]
    row = {"experiment": name, "pe": out["pe"], "seed": out["train_config"]["seed"],
           "val_ce": h["best_valid_ce"], "best_step": h["best_step"],
           "val_acc": _best_val_acc(h), "minutes": h["seconds"] / 60}
    for s in build_sweeps(out):
        m, k = s["metrics"], s["key"]
        row.update({f"{k}_in_range": 100 * m["in_range_acc"], f"{k}_dist_gen": 100 * m["dist_gen_acc"],
                    f"{k}_P": m["P"], f"{k}_reach": m["reach"], f"{k}_S_total": m["S_total"]})
        if np.isfinite(m["eq3"]):
            row[f"{k}_eq3"] = m["eq3"]
    gs = grid_summary(out)
    if gs:
        row["grid_mean"] = 100 * gs["mean_acc"]
        for region, (mean, n) in gs["raw"].items():
            row[f"grid_{region}"] = 100 * mean
    return row


def run_sweep(experiments=DEFAULT_SWEEP, pe_methods=PE_METHODS, seeds=(420,), tc=None, ev=None,
              out_dir="stage4_results", device=None, plot=True, skip_done=True, verbose=True, show=False):
    """Train + evaluate every (experiment, seed, PE). Each run writes <out_dir>/<experiment>/<tag>.json/.pt/.png;
    finished runs are skipped on re-launch (skip_done), and a summary CSV is rewritten after every run."""
    tc = tc or TrainConfig()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in experiments:
        spec = EXPERIMENTS[name]
        task = make_task(spec["family"], gn_tasks=spec.get("gn_tasks", "C"),
                         preset=spec.get("preset", "joint"), overrides=spec.get("overrides"))
        for seed in seeds:
            for pe in pe_methods:
                mode = normalize_mode(pe)
                folder = out_dir / name
                f = folder / f"{task.label}_{mode}_seed{seed}.json"
                if skip_done and f.exists():
                    with open(f) as fh:
                        out = json.load(fh)
                    if verbose:
                        print(f"[skip] {name} {mode} seed {seed}: {f.name} already done")
                else:
                    if verbose:
                        print(f"\n=== {name} | {PE_NAMES[mode]} | seed {seed} ===", flush=True)
                    out = run_experiment(task, mode, replace(tc, seed=seed), device, folder, ev=ev,
                                         plot=plot, verbose=verbose, show=show)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                rows.append(summarize(out, name))
                pd.DataFrame(rows).to_csv(out_dir / "sweep_summary.csv", index=False)
    return pd.DataFrame(rows)


def load_results(folder):
    """Read saved run JSONs (recursively) without retraining -> {tag: out}."""
    res = {}
    for p in sorted(Path(folder).rglob("*.json")):
        with open(p) as f:
            out = json.load(f)
        if isinstance(out, dict) and "history" in out and "task_config" in out:
            res[out["tag"]] = out
    return res


# --------------------------------------------------------------------------- #
# 7. Reporting: printing + plots
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib.pyplot as plt
    return plt


def _as_runs(results):
    """Accept {name: out}, [out, ...] or a single out."""
    if isinstance(results, dict) and "history" in results:
        return {results["tag"]: results}
    if isinstance(results, (list, tuple)):
        return {o["tag"]: o for o in results}
    return results


def _pct(x):
    return "  n/a " if x is None or not np.isfinite(x) else f"{100 * x:5.1f}%"


def _pe_name(pe):
    return PE_NAMES.get(pe, str(pe).upper())


def format_run_summary(out):
    """Lines printed after a run: best validation, then one line per sweep + grid regions."""
    h, name = out["history"], _pe_name(out["pe"])
    lines = [f"{name:10s} | {out['task']} | best val CE {h['best_valid_ce']:.4f} @ step {h['best_step']} | "
             f"val acc {_pct(_best_val_acc(h))} | {h['seconds'] / 60:.1f} min"]
    for s in build_sweeps(out):
        m = s["metrics"]
        extra = f"P {m['P']:.2f} | reach {m['reach']}"
        if np.isfinite(m["eq3"]):
            extra = f"Eq.3 {m['eq3']:.2f}/{EQ3_DMAX}{'' if m['eq3_exact'] else ' (scaled)'} | " + extra
        lines.append(f"{'':10s}   {s['label']:30s} in-range {_pct(m['in_range_acc'])} | "
                     f"dist-gen {_pct(m['dist_gen_acc'])} | chance {_pct(m['chance'])} | {extra}")
    if "cumulative_accuracy" in out:
        lines.append(f"{name:10s} cumulative accuracy (Eq. 3): "
                     f"{ {t: round(v, 2) for t, v in out['cumulative_accuracy'].items()} }")
    gs = grid_summary(out)
    if gs:
        names = {"in_dist": "in-dist", "ood_kv_only": "OOD d_kv", "ood_qk_only": "OOD d_qk", "ood_both": "OOD both"}
        for key, tag in (("raw", "raw acc"), ("corrected", "chance-corr")):
            parts = [f"{names[k]} {_pct(v[0])} (n={v[1]})" for k, v in gs[key].items()]
            lines.append(f"{'':10s}   grid {tag:11s}: " + " | ".join(parts))
        lines.append(f"{name:10s} grid mean acc {gs['mean_acc']:.3f} (chance {gs['chance']:.3f})")
    return "\n".join(lines)


def report_rows(results):
    """One row per (run, sweep): notebook columns first, then the generalization metrics."""
    rows = []
    for out in _as_runs(results).values():
        h = out["history"]
        for s in build_sweeps(out):
            m = s["metrics"]
            lo, hi = s["rng"]
            rows.append({"Model": out["pe"].upper(), "Sweep": s["label"], "Train range": f"[{lo}, {hi})",
                         "In-range acc (%)": 100 * m["in_range_acc"],
                         "DistGen acc (%)": 100 * m["dist_gen_acc"],      # mean outside the training range
                         "Chance (%)": 100 * m["chance"], "Val CE": h["best_valid_ce"],
                         "Val acc (%)": 100 * _best_val_acc(h), "Best step": h["best_step"],
                         "Time (min)": h["seconds"] / 60,
                         "Eq.3 cum.": m["eq3"], "P (Eq.2)": m["P"], "Reach": m["reach"]})
    return pd.DataFrame(rows)


def grid_rows(results):
    """Region means of every kv grid -> DataFrame (raw and chance-corrected, %)."""
    names = {"in_dist": "in-dist", "ood_kv_only": "OOD d_kv only", "ood_qk_only": "OOD d_qk only",
             "ood_both": "OOD both"}
    rows = []
    for out in _as_runs(results).values():
        gs = grid_summary(out)
        if not gs:
            continue
        for k, (raw, n) in gs["raw"].items():
            rows.append({"Model": out["pe"].upper(), "Run": out["task"], "Region": names[k],
                         "Raw acc (%)": 100 * raw, "Chance-corrected (%)": 100 * gs["corrected"][k][0],
                         "Cells": n})
    return pd.DataFrame(rows)


def _collect_sweeps(results):
    """Group sweeps with the same label so PE methods overlay on one panel."""
    groups = {}
    for out in _as_runs(results).values():
        for s in build_sweeps(out):
            s["pe"], s["seed"] = out["pe"], out["train_config"]["seed"]
            groups.setdefault(s["label"], []).append(s)
    return groups


def _draw_sweep(ax, label, lines):
    first = lines[0]
    m0 = first["metrics"]
    multi = len(lines) > 1
    for s in lines:
        m = s["metrics"]
        lab = _pe_name(s["pe"]) + (f" (in {100 * m['in_range_acc']:.0f}% | OOD {100 * m['dist_gen_acc']:.0f}%)"
                                   if multi else "")
        ax.plot(s["x"], 100 * s["acc"], marker="o", ms=3 if len(s["x"]) < 60 else 1.5, label=lab)
    ax.axvspan(m0["train_lo"] - 0.5, m0["train_hi"] + 0.5, alpha=0.15, color="C0", label="Training range")
    ax.axhline(100 * m0["chance"], linestyle="--", color="red", label="Random chance")
    ax.set(xlabel=first["xl"], ylabel="Accuracy (%)", ylim=(0, 100), title=label)
    ax.title.set_fontsize(9)
    if not multi:
        txt = f"in-range {_pct(m0['in_range_acc']).strip()}\ndist-gen {_pct(m0['dist_gen_acc']).strip()}\n"
        txt += (f"Eq.3 {m0['eq3']:.1f}/{EQ3_DMAX}\n" if np.isfinite(m0["eq3"]) else "")
        txt += f"P {m0['P']:.2f} | reach {m0['reach']}"
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    ax.legend(fontsize=7, loc="lower left")


def _draw_grid(fig, ax, out, annotate=True):
    plt = _plt()
    from matplotlib.patches import Rectangle
    g, c = out["grid"], out["task_config"]
    kvv, qkv = list(g["d_kv"]), list(g["d_qk"])
    acc = 100 * np.asarray(g["acc"], dtype=float)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.88")                                             # infeasible cells (d_kv > d_qk - 2)
    im = ax.imshow(np.ma.masked_invalid(acc), origin="lower", aspect="auto", vmin=0, vmax=100, cmap=cmap)
    ax.set_xticks(range(len(qkv)), qkv); ax.set_yticks(range(len(kvv)), kvv)
    (klo, khi), (qlo, qhi) = _train_bounds(c["dist_kv"]), _train_bounds(c["dist_qk"])
    ix = [i for i, v in enumerate(qkv) if qlo <= v <= qhi]
    iy = [i for i, v in enumerate(kvv) if klo <= v <= khi]
    if ix and iy:                                                    # training box (cells inside the range)
        ax.add_patch(Rectangle((min(ix) - 0.5, min(iy) - 0.5), len(ix), len(iy), fill=False, ec="w", lw=2))
    if annotate and acc.size <= 150:
        for (i, j), v in np.ndenumerate(acc):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                        color="k" if v > 60 else "w")
    ax.set(xlabel="d_qk", ylabel="d_kv",
           title=f"{_pe_name(out['pe'])} | {out['task']} | grid (white box = training range)")
    ax.title.set_fontsize(9)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")


def _finish(fig, folder, filename, show=True):
    fig.tight_layout()
    if folder is not None:
        fig.savefig(Path(folder) / filename, dpi=180, bbox_inches="tight")
    if show:
        _plt().show()
    _plt().close(fig)


def plot_run(out, path=None, show=False):
    """Per-run figure: the 1-D sweep(s) and, for kv runs, the d_kv x d_qk grid.  Does not touch the
    matplotlib backend (the Stage 3 plot_results() force 'Agg', which silences notebook figures)."""
    plt = _plt()
    sweeps = build_sweeps(out)
    n = len(sweeps) + (1 if "grid" in out else 0)
    fig, axs = plt.subplots(1, n, figsize=(5.4 * n, 4.0), squeeze=False)
    for ax, s in zip(axs.flat, sweeps):
        s["pe"] = out["pe"]
        _draw_sweep(ax, s["label"], [s])
    if "grid" in out:
        _draw_grid(fig, axs.flat[len(sweeps)], out)
    fig.suptitle(out["tag"], fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print("saved", path)
    if show:
        plt.show()
    plt.close(fig)


def plot_distance_curves(results, folder=None, show=True):
    groups = _collect_sweeps(results)
    if not groups:
        return
    plt = _plt()
    ncol = min(len(groups), 3); nrow = -(-len(groups) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax, (label, lines) in zip(axs.flat, groups.items()):
        _draw_sweep(ax, label, lines)
    for ax in axs.flat[len(groups):]:
        ax.axis("off")
    _finish(fig, folder, "accuracy_by_distance.png", show)


def plot_grids(results, folder=None, show=True):
    plt = _plt()
    for out in _as_runs(results).values():
        if "grid" not in out:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        _draw_grid(fig, ax, out)
        _finish(fig, folder, f"{out['tag']}_grid.png", show)


def plot_accuracy_bars(df, folder=None, show=True):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(7, 2.4 * len(df)), 4)); pos = np.arange(len(df))
    ax.bar(pos - 0.18, df["In-range acc (%)"], 0.36, label="Inside training range")
    ax.bar(pos + 0.18, df["DistGen acc (%)"], 0.36, label="Distance generalization (outside range)")
    ax.set_xticks(pos, [f"{m} | {s}" for m, s in zip(df["Model"], df["Sweep"])], rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend()
    _finish(fig, folder, "distgen_accuracy.png", show)


def plot_histories(results, folder=None, show=True):
    plt = _plt()
    for out in _as_runs(results).values():
        h, c = out["history"], out["task_config"]
        M = c["n_base"] if "accuracy" in out else c["M"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(h["step"], h["train_ce"], label="Train CE")
        ax.plot(h["step"], h["valid_ce"], label="Validation CE")
        ax.axhline(np.log(M), ls="--", color="red", label="Chance CE")
        ax.axvline(h["best_step"], ls=":", color="gray", label="Best checkpoint")
        ax.set(xlabel="Step", ylabel="Cross entropy", title=out["tag"]); ax.legend()
        _finish(fig, folder, f"{out['tag']}_loss.png", show)


def report(results, folder=None, show=True):
    """Print one line per sweep (Stage 2 style), the summary tables, and draw all plots."""
    results = _as_runs(results)
    folder = Path(folder) if folder else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    seed = next(iter(results.values()))["train_config"]["seed"]
    df = report_rows(results)
    for _, r in df.iterrows():
        extra = (f"Eq.3 {r['Eq.3 cum.']:6.2f}/{EQ3_DMAX}" if np.isfinite(r["Eq.3 cum."])
                 else f"P {r['P (Eq.2)']:.2f} | reach {r['Reach']}")
        print(f"{r['Model']:8s} | {r['Sweep']:30s} | val {r['Val acc (%)']:5.1f}% | "
              f"in-range {r['In-range acc (%)']:5.1f}% | dist-gen {r['DistGen acc (%)']:5.1f}% | "
              f"{extra} | {r['Time (min)']:.1f} min")
    display(df.round(2))
    gdf = grid_rows(results)
    if len(gdf):
        display(gdf.round(2))
    if folder:
        df.to_csv(folder / f"distgen_summary_seed{seed}.csv", index=False)
        if len(gdf):
            gdf.to_csv(folder / f"grid_regions_seed{seed}.csv", index=False)
    plot_distance_curves(results, folder, show); plot_grids(results, folder, show)
    plot_accuracy_bars(df, folder, show); plot_histories(results, folder, show)
    return df


# --------------------------------------------------------------------------- #
# 8. Smoke tests
# --------------------------------------------------------------------------- #
def _synthetic_output(task, pe="nope", seed=0):
    """Fake run result with the real schema (no model needed): exercises metrics/printing/plots."""
    rng = np.random.default_rng(seed)
    c = asdict(task.cfg)
    hist = dict(step=[100, 200, 300], train_ce=[3.0, 2.0, 1.0], valid_ce=[3.1, 2.1, 1.1],
                valid_acc=[0.1, 0.5, 0.9], lr=[3e-4] * 3, best_step=300, best_valid_ce=1.1,
                seconds=120.0, n_params=560000)

    def curve(x, lo, hi, floor):
        x = np.asarray(x, float)
        a = np.where(x < lo, 0.6, np.where(x <= hi, 1.0, np.clip(1 - (x - hi) / 40.0, 0, 1)))
        return list(np.clip(a * (1 - floor) + floor + rng.normal(0, 0.01, len(x)), 0, 1))

    out = {"tag": f"{task.label}_{pe}_seed0", "pe": pe, "task": task.label, "history": hist,
           "train_config": asdict(TrainConfig()), "task_config": c, "model_config": MODEL_CONFIG}
    if task.family == "gn":
        d = list(range(1, EQ3_DMAX + 1))
        out["distances"] = d
        out["accuracy"] = {t: curve(d, *_train_bounds(c["dist_c"] if t == "C" else c["dist_s"]), 1 / c["n_base"])
                           for t in c["tasks"]}
    else:
        kv = list(range(1, 31)); fixed = _train_bounds(c["dist_qk"])[1]
        sweep = [a if d <= fixed - 2 else float("nan") for d, a in zip(kv, curve(kv, *_train_bounds(c["dist_kv"]), 1 / c["M"]))]
        kvg = [1, 2, 4, 8, 12, 16, 24]
        qkg = sorted({5, 10, 15, 20, 24, 30, 40} | set(_train_bounds(c["dist_qk"])))
        grid = [[(curve([a], *_train_bounds(c["dist_kv"]), 1 / c["M"])[0] if a <= b - 2 else float("nan"))
                 for b in qkg] for a in kvg]
        out["dkv_sweep"] = {"d_qk": fixed, "d_kv": kv, "acc": sweep}
        out["grid"] = {"d_kv": kvg, "d_qk": qkg, "acc": grid}
    out["metrics"] = collect_metrics(out)
    if task.family == "gn":
        out["cumulative_accuracy"] = {t: out["metrics"]["sweeps"][f"d_qk_{t}"]["eq3"] for t in c["tasks"]}
    return out


def smoke_test_reporting(show=False):
    """No training: build synthetic results for every task family and run all printing / table / plot code."""
    runs = {}
    for family, task in (("gn", make_task("gn", gn_tasks="CS")), ("kv", make_task("kv", preset="joint")),
                         ("kv", make_task("kv", preset="dkv"))):
        for pe in ("nope", "rope"):
            o = _synthetic_output(task, pe)
            runs[o["tag"]] = o
            assert "d_qk" in format_run_summary(o) or "d_kv" in format_run_summary(o)
    with tempfile.TemporaryDirectory() as d:
        df = report(runs, d, show=show)
        assert len(df) > 0 and (Path(d) / "accuracy_by_distance.png").exists()
        for o in runs.values():
            plot_run(o, Path(d) / f"{o['tag']}.png", show=False)
            summarize(o, "smoke")
    print("reporting smoke test passed")


def smoke_test(device="cpu"):
    device = torch.device(device)
    print(check_stage2_model())
    tiny = dict(d_model=32, ff_dim=64, num_layers=2, num_heads=4, dropout=0.0)
    tc = TrainConfig(batch_size=8, steps=6, eval_every=3, val_batches=1, log_every=3)
    ev = dict(n_samples=16, gn_distances=[1, 20, 60], kv_values=[1, 8], kv_grid_values=[1, 8],
              qk_values=[10, 20], fixed_qk=20)
    for family, task in (("gn", make_task("gn", gn_tasks="CS")), ("kv", make_task("kv", preset="joint"))):
        x, m = task.generator(0).batch(4)
        assert x.shape == (4, task.seq_len + 1) and m.shape == x.shape
        for pe in PE_METHODS:
            net = build_model({**tiny, "position_mode": pe}, task.vocab_size, task.seq_len)
            assert net.word_embedding.padding_idx is None
            xt = torch.from_numpy(x)
            logits = net(xt[:, :-1])
            assert logits.shape == (4, task.seq_len, task.vocab_size) and torch.isfinite(logits).all()
            # causality: changing a future token must not change earlier logits
            x2 = xt.clone(); x2[:, -2] = (x2[:, -2] + 1) % task.vocab_size
            net.eval()
            with torch.no_grad():
                a, b = net(xt[:, :-1]), net(x2[:, :-1])
            assert torch.allclose(a[:, :-2], b[:, :-2], atol=1e-5), f"{pe}: model is not causal"
            out = run_experiment(task, pe, tc, device, out_dir=None, ev={**ev}, verbose=False)
            assert np.isfinite(out["history"]["valid_ce"][-1])
            assert format_run_summary(out) and len(report_rows(out)) > 0
        print(f"{family}: {len(PE_METHODS)} PE methods OK (shapes, causality, train step, evaluation, metrics)")
    smoke_test_reporting(show=False)
    print("smoke test passed")

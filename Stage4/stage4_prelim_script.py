#!/usr/bin/env python3
"""
Stage 4 harness: train / evaluate the from-scratch Transformer (Stage 1 best config, Stage 2 PE
methods) on the synthetic distance-generalization tasks:

    gn : Gros & Nevermann delay-copy tasks   (dist_gen_vq.py) - isolated d_qk
    kv : key-value tasks with variable gap   (dist_gen_kv.py) - isolated d_kv, and the d_kv x d_qk grid

Using Stage 2 model (all PE methods, causal mask, attention code) & only change the readout (TransformerLM)
Changes needed for these tasks:
  * padding_idx=None. Stage 2 uses padding_idx=0, which freezes token id 0 at a zero vector.
    In these tasks id 0 is a real data token, and there is no padding (fixed-length windows).
  * the output layer has vocab_size outputs (it is the old `classifier`, now a LM head).

Usage
    python stage4_synthetic.py --smoke-test
    python stage4_synthetic.py --task kv --preset joint --pe nope --steps 20000
    python stage4_synthetic.py --task gn --gn-tasks CS --pe all --steps 20000
"""
import ast
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import stage3_dist_gen_vq as gn
import stage3_dist_gen_kv as kv
from stage2 import TransformerQAModel, PE_METHODS, PE_NAMES, normalize_mode

# --------------------------------------------------------------------------- #
# 1. Configuration
# --------------------------------------------------------------------------- #
# Best model settings from Stage 1.  ff_dim=256 and the plateau-scheduler constants below are
# carried over from the Stage 1-2 (*score_budget = eval_token_budget; optimizer=AdamW)
MODEL_CONFIG = dict(d_model=128, ff_dim=256, num_layers=4, num_heads=4, dropout=0.1,
                    causal=True, position_mode="nope",
                    query_chunk_size=512, score_budget=8_388_608)


@dataclass
class TrainConfig:
    optimizer: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    scheduler: str = "plateau"   # ReduceLROnPlateau on validation CE, stepped every eval_every steps
    lr_factor: float = 0.5       # same as Stage 1
    lr_patience: int = 3         # in units of evaluations (Stage 1: epochs)
    min_lr: float = 1e-5
    batch_size: int = 64
    steps: int = 20000
    eval_every: int = 500
    val_batches: int = 8 # fixed held-out batches for validation / plateau signal
    log_every: int = 100
    grad_clip: float = 1.0
    workers: int = 0
    seed: int = 420 # same SEED as Stage 1-2


DEFAULT_EVAL = dict(
    n_samples=128,                                          # windows per distance / grid cell
    gn_distances=[1] + list(range(5, 101, 5)),
    kv_values=[1, 2, 4, 8, 12, 16, 24, 32, 40],             # d_kv
    vq_values=[2, 5, 10, 20, 30, 40, 60, 80, 100],          # d_vq
)

DEFAULT_SWEEP = ("gn_C", "gn_S", "kv_dqk", "kv_joint")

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


# --------------------------------------------------------------------------- #
# 3. Task adapter: one interface over the two task generator modules - need to adjust
# --------------------------------------------------------------------------- #
class Task:
    """Wraps (generator module, config)."""
    def __init__(self, family, cfg, label):
        assert family in ("gn", "kv")
        self.family, self.cfg, self.label = family, cfg, label
        self.mod = gn if family == "gn" else kv
        self.vocab_size, self.seq_len, self.min_pos = cfg.vocab_size, cfg.seq_len, cfg.min_pos

    def generator(self, seed):
        return (gn.TaskSwitchGenerator if self.family == "gn" else kv.KVTaskGenerator)(self.cfg, seed=seed)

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
        """Distance-generalization evaluation -> JSON-able dict."""
        if self.family == "gn":
            acc = {t: gn.evaluate_distances(model, self.cfg, t, ev["gn_distances"], ev["n_samples"],
                                            device, use_amp=use_amp) for t in self.cfg.tasks}
            return {"distances": ev["gn_distances"], "accuracy": acc,
                    "cumulative_accuracy": {t: float(np.nansum(a)) for t, a in acc.items()}}
        return kv.run_eval(model, self.cfg, device, use_amp, ev["kv_values"], ev["vq_values"],
                           ev["n_samples"])

    def plot(self, out, path):
        if self.family == "gn":
            gn.plot_results({"task_config": asdict(self.cfg), "distances": out["distances"],
                             "accuracy": out["accuracy"]}, path)
        else:
            kv.plot_results(out, path, asdict(self.cfg))


def make_task(family, gn_tasks="C", preset="joint", overrides=None):
    overrides = overrides or {}
    if family == "gn":
        cfg = gn.TaskConfig(tasks="".join(sorted(set(gn_tasks.upper()))), **overrides)
        return Task("gn", cfg, f"gn_{cfg.tasks}")
    cfg = kv.KVTaskConfig(**{**kv.PRESETS[preset], **overrides})
    return Task("kv", cfg, f"kv_{preset}")


# --------------------------------------------------------------------------- #
# 4. Training
# --------------------------------------------------------------------------- #
def reset_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)         # no weight decay, as in Stage 1
    raise ValueError(f"unknown optimizer {name}")


def autocast(device, use_amp):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)


@torch.no_grad()
def masked_eval(model, batches, min_pos, device, use_amp):
    """Teacher-forced CE and accuracy on recall tokens only, for fixed held-out batches."""
    model.eval()
    tot, correct, n = 0.0, 0, 0
    for x, m in batches:
        x, m = torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)
        with autocast(device, use_amp):
            logits = model(x[:, :-1])
        tm = gn.target_mask(m, min_pos)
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
        tm = gn.target_mask(m, task.min_pos)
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
    hist.update(best_step=best_step, best_valid_ce=best_val, seconds=time.perf_counter() - t0)
    return model, hist, tag, use_amp


# --------------------------------------------------------------------------- #
# 5. Experiment loop
# --------------------------------------------------------------------------- #
def run_experiment(task, pe, tc, device, out_dir, ev=None, plot=False, verbose=True):
    ev = {**DEFAULT_EVAL, **(ev or {})}
    model_cfg = {**MODEL_CONFIG, "position_mode": pe}
    model, hist, tag, use_amp = train(task, model_cfg, tc, device, verbose=verbose)
    res = task.evaluate(model, device, use_amp, ev)
    out = {"tag": tag, "pe": pe, "task": task.label, "model_config": model_cfg,
           "train_config": asdict(tc), "task_config": asdict(task.cfg), "history": hist, **res}
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{tag}.json", "w") as f:
            json.dump(out, f, indent=1)
        torch.save({"model_state_dict": model.state_dict(), "model_config": model_cfg,
                    "vocab_size": task.vocab_size, "seq_len": task.seq_len,
                    "task_config": asdict(task.cfg)}, out_dir / f"{tag}.pt")
        if plot:
            task.plot(out, str(out_dir / f"{tag}.png"))
    if verbose:
        if task.family == "gn":
            print(f"{PE_NAMES[pe]:10s} cumulative accuracy:", out["cumulative_accuracy"])
        else:
            g = np.array(out["grid"]["acc"], dtype=float)
            print(f"{PE_NAMES[pe]:10s} grid mean acc {np.nanmean(g):.3f} "
                  f"(chance {1 / task.cfg.num_classes:.3f})")
    return out


def summarize(out, name):
    """One flat row per run, for the comparison table."""
    h = out["history"]
    row = {"experiment": name, "pe": out["pe"], "seed": out["train_config"]["seed"],
           "val_ce": h["best_valid_ce"], "best_step": h["best_step"],
           "val_acc": h["valid_acc"][-1] if h["valid_acc"] else float("nan"),
           "minutes": h["seconds"] / 60}
    if "cumulative_accuracy" in out:                              # gn: paper Eq. 3 (sum over d = 1..120)
        for t, v in out["cumulative_accuracy"].items():
            row[f"cum_acc_{t}"] = v
    else:                                                         # kv
        row["vq_sweep_mean"] = float(np.nanmean(out["vq_sweep"]["acc"]))
        row["kv_sweep_mean"] = float(np.nanmean(out["kv_sweep"]["acc"]))
        row["grid_mean"] = float(np.nanmean(np.array(out["grid"]["acc"], dtype=float)))
    return row



def run_sweep(experiments=DEFAULT_SWEEP, pe_methods=PE_METHODS, seeds=(420,), tc=None, ev=None,
              out_dir="stage4_results", device=None, plot=True, skip_done=True, verbose=True):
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
                    out = json.load(open(f))
                    if verbose:
                        print(f"[skip] {name} {mode} seed {seed}: {f.name} already done")
                else:
                    if verbose:
                        print(f"\n=== {name} | {PE_NAMES[mode]} | seed {seed} ===", flush=True)
                    out = run_experiment(task, mode, replace(tc, seed=seed), device, folder, ev=ev,
                                         plot=plot, verbose=verbose)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                rows.append(summarize(out, name))
                pd.DataFrame(rows).to_csv(out_dir / "sweep_summary.csv", index=False)
    return pd.DataFrame(rows)



# --------------------------------------------------------------------------- #
# 6. Smoke test (CPU, a few seconds): every PE method x both task families
# --------------------------------------------------------------------------- #
def smoke_test(device="cpu"):
    device = torch.device(device)
    tiny = dict(d_model=32, ff_dim=64, num_layers=2, num_heads=4, dropout=0.0)
    tc = TrainConfig(batch_size=8, steps=6, eval_every=3, val_batches=1, log_every=3)
    ev = dict(n_samples=16, gn_distances=[1, 20, 60], kv_values=[1, 8], vq_values=[2, 20])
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
        print(f"{family}: {len(PE_METHODS)} PE methods OK (shapes, causality, train step, evaluation)")
    print("smoke test passed")



### Plotting code ###

import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

def _sweeps(out):
    """Distance sweeps of one run -> list of dicts (accuracy in %, chance in %)."""
    c, t, s = out["task_config"], out["task"], []
    if "cumulative_accuracy" in out: # gn: d_vq (delay-copy)
        for k, acc in out["accuracy"].items():
            s.append(dict(label=f"{t} | d_vq ({k})", x=out["distances"], acc=acc, xl="d_vq (delay)",
                          rng=c["dist_c"] if k == "C" else c["dist_s"], chance=1 / c["n_base"]))
    else:                                                               
        v, k = out["vq_sweep"], out["kv_sweep"]
        s.append(dict(label=f"{t} | d_vq @ d_kv={v['d_kv']}", x=v["d_vq"], acc=v["acc"],
                      xl="d_vq", rng=c["dist_vq"], chance=1 / c["n_val"]))
        s.append(dict(label=f"{t} | d_kv @ d_vq={k['d_vq']}", x=k["d_kv"], acc=k["acc"],
                      xl="d_kv", rng=c["dist_kv"], chance=1 / c["n_val"]))
    for d in s:
        d.update(pe=out["pe"], x=np.array(d["x"]), acc=100 * np.array(d["acc"], float),
                 chance=100 * d["chance"])
    return s

def _mean(a):
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")

def report_rows(results):
    rows = []
    for out in results.values():
        h = out["history"]
        i = h["step"].index(h["best_step"]) if h["best_step"] in h["step"] else -1 # best checkpoint
        for d in _sweeps(out):
            lo, hi = d["rng"]; inr = (d["x"] >= lo) & (d["x"] < hi)
            rows.append({"Model": out["pe"].upper(), "Sweep": d["label"], "Train range": f"[{lo}, {hi})",
                         "In-range acc (%)": _mean(d["acc"][inr]),
                         "DistGen acc (%)": _mean(d["acc"][~inr]), # mean outside training range
                         "Chance (%)": d["chance"], "Val CE": h["best_valid_ce"],
                         "Val acc (%)": 100 * h["valid_acc"][i], "Best step": h["best_step"],
                         "Time (min)": h["seconds"] / 60})
    return pd.DataFrame(rows)

def _finish(fig, folder, filename):
    fig.tight_layout()
    if folder is not None:
        fig.savefig(folder / filename, dpi=180, bbox_inches="tight")
    plt.show(); plt.close(fig)

def plot_distance_curves(results, folder=None):
    sw = [d for out in results.values() for d in _sweeps(out)]
    ncol = min(len(sw), 3); nrow = -(-len(sw) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax, d in zip(axs.flat, sw):
        ax.plot(d["x"], d["acc"], marker="o", label=d["pe"].upper())
        ax.axvspan(*d["rng"], alpha=0.15, color="C0", label="Training range")
        ax.axhline(d["chance"], linestyle="--", color="red", label="Random Chance")
        ax.set(xlabel=d["xl"], ylabel="Accuracy (%)", ylim=(0, 100), title=d["label"])
        ax.legend(fontsize=8)
    for ax in axs.flat[len(sw):]:
        ax.axis("off")
    _finish(fig, folder, "accuracy_by_distance.png")

def plot_accuracy_bars(df, folder=None):
    fig, ax = plt.subplots(figsize=(max(7, 2.4 * len(df)), 4)); pos = np.arange(len(df))
    ax.bar(pos - 0.18, df["In-range acc (%)"], 0.36, label="Inside training range")
    ax.bar(pos + 0.18, df["DistGen acc (%)"], 0.36, label="Distance generalization (outside range)")
    ax.set_xticks(pos, df["Sweep"], rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100); ax.legend()
    _finish(fig, folder, "distgen_accuracy.png")
    plt.show()

def plot_histories(results, folder=None):
    for out in results.values():
        h, c = out["history"], out["task_config"]
        chance_ce = np.log(c["n_base"] if "cumulative_accuracy" in out else c["n_val"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(h["step"], h["train_ce"], label="Train CE")
        ax.plot(h["step"], h["valid_ce"], label="Validation CE")
        ax.axhline(chance_ce, ls="--", color="red", label="Chance CE")
        ax.axvline(h["best_step"], ls=":", color="gray", label="Best checkpoint")
        ax.set(xlabel="Step", ylabel="Cross entropy", title=out["tag"]); ax.legend()
        _finish(fig, folder, f"{out['tag']}_loss.png")

def report(results, folder=None):
    folder = Path(folder) if folder else None
    if folder: folder.mkdir(parents=True, exist_ok=True)
    seed = next(iter(results.values()))["train_config"]["seed"]
    df = report_rows(results)
    for _, r in df.iterrows(): # one line per sweep, Stage 2 style
        print(f"{r['Model']:8s} | {r['Sweep']:26s} | val {r['Val acc (%)']:5.1f}% | "
              f"in-range {r['In-range acc (%)']:5.1f}% | dist-gen {r['DistGen acc (%)']:5.1f}% | "
              f"{r['Time (min)']:.1f} min")
    display(df.round(2))
    if folder: df.to_csv(folder / f"distgen_summary_seed{seed}.csv", index=False)
    plot_distance_curves(results, folder); plot_accuracy_bars(df, folder); plot_histories(results, folder)
    return df

# summary = report(results, OUT / "report")


## Experiments:
'''
EXPERIMENTS = {
    # isolated d_vq: Gros & Nevermann delay copy (paper Fig. 2 trains C and S each on delays 15-25)
    "gn_C":    dict(family="gn", gn_tasks="C"),
    "gn_S":    dict(family="gn", gn_tasks="S", overrides={"dist_s": (15, 25)}),
    # isolated d_vq inside the key-value framework (d_kv = 1 as in the paper, d_vq varies)
    "kv_dqk":  dict(family="kv", preset="dqk_only"),

    # both dimensions: train with d_kv AND d_vq varying; the isolated d_kv sweep (d_vq in range)
    # and the d_kv x d_vq grid are both read from this one run
    "kv_joint": dict(family="kv", preset="joint"),
    
    # CONTROL ONLY: d_vq is fixed in training, so "look back exactly d_vq tokens" solves it without
    # using the key (100% on every d_kv). Do not report as an isolated d_kv result.
    "kv_dkv_control": dict(family="kv", preset="dkv_only"),
}
'''

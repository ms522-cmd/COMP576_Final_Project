# %pip -q install datasets transformers tokenizers ipywidgets

# Load all libraries & training data
import copy
import html
import math
import random
import re
import time
from contextlib import nullcontext
from itertools import islice

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader, Sampler
from IPython.display import display

SEED = 420
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
print("Device:", device, "| BF16 training:", USE_BF16)

# Use RUN_MODE = "quick" to debug the entire assignment with a small subset
# Use "full" for the larger experiment
run_mode = "quick"

# Loading dataset
task = 'qa1'
train_dataset_repo = "RMT-team/babilong-train-5k-samples"
test_dataset_repo = "RMT-team/babilong-1k-samples"
tokenizer_repo = 'gpt2' # chose fastest tokenizer (only ids used)

# Using length generalization for baseline - train short, test longer
train_lengths = ["0k", '2k']
test_lengths = ["0k", '2k', '4k', '8k', '16k']

epochs = 10 if run_mode == "quick" else 30
# early_stopping_patience = 6 if run_mode == "quick" else 8
early_stopping_patience = 999 # to allow scheduler to take effect
n_train_per_length = 1500 if run_mode == 'quick' else 5000
n_test_per_length = 200 if run_mode == 'quick' else 1000
valid_fraction = 0.10
vocab_min_freq = 3 # where more rare tokens will be <unk> to keep embedding small

train_token_budget = 32_768
eval_token_budget = 8_192
max_batch_size = 32
pad_idx, unk_id = 0, 1
lr_factor, lr_patience, min_lr, min_improvement = 0.5, 3, 1e-5, 1e-4


# 1) Load BABILong
tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo, use_fast=True)
tokenizer.model_max_length = int(1e9)
vocab_size = len(tokenizer)


def load_records(repo, length_cfg, task, n, seed):
    "Load n random samples of one BABILong (len, task) split"
    ds = load_dataset(repo, length_cfg, split=task)
    n = min(n, len(ds))
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    ds = ds.select(idx.tolist())
    return [{"text": f"{r['input']}\n{r['question']}",
             "answer": r["target"].strip().lower()} for r in ds]

def tokenize(records, chunk=256):
    ids = []
    for i in range(0, len(records), chunk):
        enc = tokenizer([r["text"] for r in records[i:i + chunk]],
                        add_special_tokens=False)["input_ids"]
        ids.extend(np.asarray(e, dtype=np.int32) for e in enc)
    return ids

print(f"Loading BABILong {task}: train lengths {train_lengths}, test lengths {test_lengths}")
train_records, train_bucket = [], []
for b, L in enumerate(train_lengths):
    recs = load_records(train_dataset_repo, L, task, n_train_per_length, SEED + b)
    train_records += recs
    train_bucket += [b] * len(recs)
train_ids = tokenize(train_records)
train_bucket = np.asarray(train_bucket)

# Compact vocabulary built from training tokens only
all_train = np.concatenate(train_ids)
uniq, cnt = np.unique(all_train, return_counts=True)
kept = uniq[cnt >= vocab_min_freq]
token_lut = np.full(vocab_size + 1, unk_id, dtype=np.int32)
token_lut[kept] = np.arange(2, 2 + len(kept), dtype=np.int32)
compact_vocab_size = 2 + len(kept)

def remap(ids):
    return [token_lut[np.minimum(x, vocab_size)] for x in ids]

train_ids = remap(train_ids)


# Answer classes from training answers
answer_list = sorted({r["answer"] for r in train_records})
answer2idx = {a: i for i, a in enumerate(answer_list)}
num_classes = len(answer_list)
train_labels = np.asarray([answer2idx[r["answer"]] for r in train_records], dtype=np.int64)
print(f"Vocab: {compact_vocab_size:,} tokens, {num_classes} answer classes: {answer_list[:10]}")

class QADataset(Dataset):
    def __init__(self, ids, labels):
        self.ids, self.labels = ids, labels

    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, i):
        return self.ids[i], self.labels[i]
    
def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    out = torch.full((len(xs), int(lengths.max())), pad_idx, dtype=torch.long)
    for i, x in enumerate(xs):
        out[i, :len(x)] = torch.from_numpy(x.astype(np.int64))
    return out, lengths, torch.tensor(ys, dtype=torch.long)

class BucketBatchSampler(Sampler):
    """Ensure batches don't mix buckets"""

    def __init__(self, bucket_ids, lengths, token_budget, shuffle, seed=SEED):
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.groups = []
        for b in np.unique(bucket_ids):
            idx = np.where(bucket_ids == b)[0]
            bs = int(np.clip(token_budget // max(int(lengths[idx].max()), 1), 1, max_batch_size))
            self.groups.append((idx, bs))

    def _batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batches = []
        for idx, bs in self.groups:
            idx = rng.permutation(idx) if self.shuffle else idx
            batches += [idx[i:i + bs].tolist() for i in range(0, len(idx), bs)]
        if self.shuffle:
            order = rng.permutation(len(batches))
            batches = [batches[i] for i in order]
        return batches

    def __iter__(self):
        batches = self._batches()
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        return sum(math.ceil(len(idx) / bs) for idx, bs in self.groups)
    

def make_loader(ids, labels, bucket_ids, token_budget, shuffle):
    lengths = np.asarray([len(x) for x in ids])
    return DataLoader(QADataset(ids, labels), collate_fn=collate, num_workers=0,
                      pin_memory=(device.type == "cuda"),
                      batch_sampler=BucketBatchSampler(bucket_ids, lengths, token_budget, shuffle))


# Train & validation split (validation comes from the same lengths as training).
perm = np.random.default_rng(SEED).permutation(len(train_ids))
n_valid = int(len(perm) * valid_fraction)
valid_idx, fit_idx = perm[:n_valid], perm[n_valid:]

def subset(idx):
    return [train_ids[i] for i in idx], train_labels[idx], train_bucket[idx]

fit_loader = make_loader(*subset(fit_idx), train_token_budget, shuffle=True)
valid_loader = make_loader(*subset(valid_idx), eval_token_budget, shuffle=False)
MAX_TRAIN_LEN = max(len(x) for x in train_ids)
print(f"Train {len(fit_idx):,} | valid {len(valid_idx):,}, longest training sample {MAX_TRAIN_LEN:,} tokens")


# Test loaders: one per length, from the separate evaluation datasets.
test_loaders = {}
for L in test_lengths:
    recs = load_records(test_dataset_repo, L, task, n_test_per_length, SEED)
    keep = [r for r in recs if r["answer"] in answer2idx]
    if len(keep) < len(recs):
        print(f"  {L}: dropped {len(recs) - len(keep)} samples with unseen answers")
    ids = remap(tokenize(keep))
    labels = np.asarray([answer2idx[r["answer"]] for r in keep], dtype=np.int64)
    test_loaders[L] = make_loader(ids, labels, np.zeros(len(ids), dtype=int),
                                  eval_token_budget, shuffle=False)
    print(f"  test {L:>4s}: {len(ids)} samples, mean length {np.mean([len(x) for x in ids]):,.0f} tokens")


# Define model
class MultiHeadSA(nn.Module):
    """Multi-head self-attention with an optional causal mask and padding mask.
    x: (B, T, D); key_valid: (B, T) bool, True for real tokens.
    No positional information is added here (NoPE).
    """

    def __init__(self, d_model, num_heads, dropout=0.2, causal=True):
        super().__init__()
        self.num_heads, self.head_dim, self.causal = num_heads, d_model // num_heads, causal
        self.dropout = dropout
        self.w_q, self.w_k = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.w_v, self.w_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.output_dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        B, T, _ = x.shape
        return x.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def build_mask(self, T, key_valid, dev):
        mask = None # True = may attend
        if self.causal:
            mask = torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None]
        if key_valid is not None:
            kv = key_valid[:, None, None, :]
            mask = kv if mask is None else (mask & kv)
        return mask

    def forward(self, x, key_valid=None, inspect=False):
        B, T, _ = x.shape
        q, k, v = (self.split_heads(f(x)) for f in (self.w_q, self.w_k, self.w_v))
        mask = self.build_mask(T, key_valid, x.device)
        weights = None
        if inspect: # explicit softmax so the attention map can be checked
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            context = F.dropout(weights, self.dropout, self.training) @ v
        else:
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0)
        context = context.transpose(1, 2).contiguous().reshape(B, T, -1)
        out = self.output_dropout(self.w_o(context))
        return (out, {"weights": weights.detach()}) if inspect else out


class TransformerQAModel(nn.Module):
    """Pre-LN Transformer encoder/decoder stack with a last-token classification readout.
    position_mode: "nope" (no positional information at all).
    causal: whether attention is restricted to the past.
    E.g., nope + causal=False means no order information is maintained
    """

    def __init__(self, vocab_size, num_classes, d_model, num_heads, num_layers, ff_dim,
                 dropout=0.2, position_mode="nope", causal=True, max_length=None):
        super().__init__()
        self.num_heads, self.num_layers = num_heads, num_layers
        self.position_mode, self.causal, self.max_length = position_mode, causal, max_length

        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if position_mode == "ape":
            self.position_embedding = nn.Embedding(max_length, d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([nn.ModuleDict({
            "norm1": nn.LayerNorm(d_model),
            "attention": MultiHeadSA(d_model, num_heads, dropout, causal),
            "norm2": nn.LayerNorm(d_model),
            "ffn": nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ff_dim, d_model), nn.Dropout(dropout)),
        }) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def hidden_states(self, ids, lengths, inspect=False, layer=0):
        B, T = ids.shape
        key_valid = torch.arange(T, device=ids.device)[None, :] < lengths[:, None]
        x = self.word_embedding(ids)
        if self.position_mode == "ape":
            x = x + self.position_embedding(torch.arange(T, device=ids.device))[None]
        x = self.embedding_dropout(x)
        detail = None
        for i, blk in enumerate(self.blocks):
            if inspect and i == layer:
                y, detail = blk["attention"](blk["norm1"](x), key_valid, inspect=True)
            else:
                y = blk["attention"](blk["norm1"](x), key_valid)
            x = x + y
            x = x + blk["ffn"](blk["norm2"](x))
        h = self.final_norm(x)
        return (h, detail) if inspect else h

    def forward(self, ids, lengths):
        h = self.hidden_states(ids, lengths)
        last = h[torch.arange(ids.size(0), device=ids.device), lengths - 1]
        return self.classifier(last)


# Training & Evaluation
def autocast_context():
    return (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if USE_BF16 else nullcontext())

def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

default_lr = {"adamw": 1e-3, "adam": 1e-3, "rmsprop": 1e-3, "sgd": 5e-2}   # untuned starting points


def make_optimizer(name, params, lr, weight_decay):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)

def evaluate_model(net, loader):
    net.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.inference_mode():
        for ids, lengths, y in loader:
            ids, lengths, y = ids.to(device), lengths.to(device), y.to(device)
            with autocast_context():
                logits = net(ids, lengths)
            total_loss += float(F.cross_entropy(logits.float(), y, reduction="sum"))
            correct += int((logits.argmax(-1) == y).sum())
            count += len(y)
    return {"ce": total_loss / count, "acc": 100 * correct / count, "n": count}


def train_one_model(name, net, cfg, verbose=True, epochs=epochs):
    lr = cfg["lr"] if cfg.get("lr") else default_lr[cfg["optimizer"]]
    optimizer = make_optimizer(cfg["optimizer"], net.parameters(), lr, cfg["weight_decay"])
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #    optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr)
    
    # To implement scheduler
    total_steps = epochs * len(fit_loader)
    scheduler, sched_mode = make_scheduler(optimizer, cfg, total_steps)

    best_valid, best_epoch, best_weights, stalls = float("inf"), 0, None, 0
    hist = {"train_ce": [], "valid_ce": [], "valid_acc": []}
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        total, seen = 0.0, 0
        for ids, lengths, y in fit_loader:
            ids, lengths, y = ids.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                loss = F.cross_entropy(net(ids, lengths).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

            # For scheduler implementation
            if sched_mode == "step":
                scheduler.step()

            total += float(loss.detach()) * len(y)
            seen += len(y)
        valid = evaluate_model(net, valid_loader)
        # scheduler.step(valid["ce"])
        if sched_mode == "epoch":
            scheduler.step(valid["ce"])

        hist["train_ce"].append(total / seen)
        hist["valid_ce"].append(valid["ce"])
        hist["valid_acc"].append(valid["acc"])
        if verbose:
            print(f"{name:40s} ep {epoch:2d}/{epochs} | train CE {total / seen:.4f} | "
                  f"val CE {valid['ce']:.4f} | val acc {valid['acc']:.1f}% | "
                  f"LR {optimizer.param_groups[0]['lr']:.1e}")
        if valid["ce"] < best_valid - min_improvement:
            best_valid, best_epoch, stalls = valid["ce"], epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stalls += 1
            if stalls >= early_stopping_patience:
                if verbose:
                    print(f"  early stop; best epoch {best_epoch}")
                break
    net.load_state_dict(best_weights)
    net.to(device)
    hist.update(best_epoch=best_epoch, seconds=time.perf_counter() - start,
                epochs_run=len(hist["train_ce"]))
    return hist


# Evaluating different configurations set up 
'''
start_config = dict(d_model=128, ff_dim=256, num_layers=2, num_heads=4, dropout=0.2,
                optimizer="adam", lr=1e-3, weight_decay=1e-4,
                causal=True, position_mode="nope")
# Change above to incorporate a scheduler settings...
'''
start_config = dict(d_model=128, ff_dim=256, num_layers=2, num_heads=4, dropout=0.2,
                    optimizer="adam", lr=1e-3, weight_decay=1e-4,
                    causal=True, position_mode="nope",
                    scheduler="plateau", warmup_frac=0.05)

# Add scheduler helper for train_one_model function
import math

def make_scheduler(optimizer, cfg, total_steps):
    kind = cfg.get("scheduler", "plateau")
    if kind == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr)
        return sched, "epoch"
    warm = max(1, int(cfg.get("warmup_frac", 0.05) * total_steps))
    final_ratio = 0.01 # cosine decays to 1% of the peak LR

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        if kind == "warmup":
            return 1.0
        progress = (step - warm) / max(1, total_steps - warm)
        return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), "step"

models, histories, results = {}, {}, {}


def config_name(cfg, base=start_config):
    diff = {k: v for k, v in cfg.items() if base.get(k) != v}
    return "base" if not diff else ",".join(f"{k}={v}" for k, v in diff.items())


def run_config(cfg, verbose=False, epochs=epochs):
    cfg = {**start_config, **cfg}
    name = config_name(cfg)

    # sampler reset
    sm = fit_loader.batch_sampler
    sm.seed, sm.epoch = SEED, 0

    torch.manual_seed(SEED)
    net = TransformerQAModel(
        compact_vocab_size, num_classes, cfg["d_model"], cfg["num_heads"], cfg["num_layers"],
        cfg["ff_dim"], cfg["dropout"], cfg["position_mode"], cfg["causal"],
        max_length=MAX_TRAIN_LEN if cfg["position_mode"] == "ape" else None).to(device)
    hist = train_one_model(name, net, cfg, verbose=verbose, epochs=epochs)
    valid = evaluate_model(net, valid_loader)

    row = {"Model": name, **{k: cfg[k] for k in ("num_layers", "num_heads", "optimizer", "causal", "lr", "scheduler")},
           "Params": count_parameters(net), "Best epoch": hist["best_epoch"],
           "Epochs run": hist["epochs_run"], "Time (min)": hist["seconds"] / 60,
           "Val CE": valid["ce"], "Val acc (%)": valid["acc"]}
    for L, loader in test_loaders.items():
        if cfg["position_mode"] == "ape" and any(len(x) > MAX_TRAIN_LEN for x in loader.dataset.ids):
            row[f"Acc {L}"] = float("nan")
            continue
        row[f"Acc {L}"] = evaluate_model(net, loader)["acc"]
    longer = [f"Acc {L}" for L in test_loaders
              if np.mean([len(x) for x in test_loaders[L].dataset.ids]) > MAX_TRAIN_LEN]
    row["LenGen acc (%)"] = float(np.nanmean([row[c] for c in longer])) if longer else float("nan")

    models[name], histories[name], results[name] = net, hist, row
    print(f"{name:40s} val acc {row['Val acc (%)']:5.1f}% | len-gen {row['LenGen acc (%)']:5.1f}% | "
          f"{row['Time (min)']:.1f} min | {row['Params']:,} params")
    return row


# For running the sweep/experiment
def sweep(axes, base=None):
    """Base config; then vary each axis while holding the rest at base."""
    base = {**start_config, **(base or {})}
    runs, seen = [base], {config_name(base)}
    for key, values in axes.items():
        for v in values:
            cfg = {**base, key: v}
            if config_name(cfg) not in seen:
                runs.append(cfg); seen.add(config_name(cfg))
    print(f"{len(runs)} runs")
    return pd.DataFrame([run_config(c) for c in runs])


def pick_best(df, metric="Val acc (%)", tolerance=1.0):
    """Fastest config whose metric is within `tolerance` points of best one."""
    best = df[metric].max()
    return df[df[metric] >= best - tolerance].sort_values("Time (min)").iloc[0]


def plot_sweep(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    order = df.sort_values("Val acc (%)", ascending=False)
    ax[0].barh(order["Model"], order["Val acc (%)"]); ax[0].invert_yaxis()
    ax[0].set_xlabel("Validation accuracy (%)"); ax[0].set_title("Sweep: accuracy")
    ax[1].scatter(df["Time (min)"], df["LenGen acc (%)"])
    for _, r in df.iterrows():
        ax[1].annotate(r["Model"], (r["Time (min)"], r["LenGen acc (%)"]), fontsize=6)
    ax[1].set_xlabel("Training time (min)"); ax[1].set_ylabel("Length-generalization acc (%)")
    ax[1].set_title("Accuracy vs. time"); plt.tight_layout(); plt.show()

    cols = [c for c in df.columns if c.startswith("Acc ")]
    plt.figure(figsize=(7, 4))
    for _, r in df.iterrows():
        plt.plot(cols, [r[c] for c in cols], marker="o", label=r["Model"], alpha=0.7)
    plt.axhline(100 / num_classes, ls=":", c="gray")
    plt.ylabel("Accuracy (%)"); plt.title("Accuracy by test length (dotted = chance)")
    plt.legend(fontsize=6); plt.show()


# Running the sweep
'''
sweep_axes = {
    "num_layers": [1, 2, 4],
    "num_heads": [1, 2, 4, 8],
    "optimizer": ["adamw", "adam", "sgd"],
    "causal": [True, False],
    "d_model": [64, 128, 256], "dropout": [0.0, 0.1, 0.2],
    "lr": [3e-4, 1e-3, 3e-3]
}


sweep_df = sweep(sweep_axes)
display(sweep_df.round(2))
plot_sweep(sweep_df)
print("Best (fastest within 1 point of top validation accuracy):")
print(pick_best(sweep_df))
'''

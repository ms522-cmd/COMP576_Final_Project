# Stage 2: positional encoding comparison for BABILong QA1

import gc

# import agrs
# import device
# import plt
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, RandomSampler
import importlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Experiment settings
SEED = 420
pad_idx = 0
PE_METHODS = ("nope", "sinusoidal", "ape", "rope", "alibi")
PE_NAMES= {"nope": "NoPE", "sinusoidal": "Sinusoidal","ape": "APE", "rope": "ROPE", "alibi": "Alibi"}
start_config = dict(d_model = 128, ff_dim = 256, num_layers = 4, num_heads = 4, dropout = 0.1, optimizer = "adam", lr = 3e-4, weight_decay = 0.0, causal = True, position_mode = "nope", scheduler = "plateau", warm_frac = 0.05, query_chunk_size = 512, score_budget = 8_388_608)

# Use the effective value (0) explicitly to reproduce its training behavior
models, histories, results = {}, {}, {}

def normalize_mode(mode):
    mode = str(mode).lower()
    if mode == "learnable":
        mode = "ape"

    if mode not in PE_METHODS:
        raise ValueError(f"Unkown mode: {mode}, choose from {PE_METHODS}")
    return mode

# Positional encoding methods
class SinusoidalPE(nn.Module):
    """Fixed absolute encoding, generate at the actual sequence length"""

    def __init__(self, d_model, base = 10000):
        super().__init__()
        self.d_model = d_model
        self.base = base

    def forward(self, x):
        T = x.size(1)
        pos = torch.arange(T, device = x.device,dtype = torch.float32)
        freq = self.base **(-torch.arange(0, self.d_model, 2, device = x.device, dtype = torch.float32) / self.d_model)

        angles = pos[:, None] * freq[None, :]
        pe = torch.empty(T, self.d_model, device = x.device, dtype = torch.float32)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles[:, :self.d_model // 2].cos()

        return x + pe.to(x.dtype)[None, :, :]

class RotaryPE(nn.Module):
    """RoPE: rotate adjacent feature pairs in each attention head's Q and K"""

    def __init__(self, head_dim, base = 10000):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        self.head_dim = head_dim
        self.base = base

    @staticmethod
    def rotate(x, cos, sin):
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd *cos), dim=-1).flatten(-2)

    def forward(self, q, k):
        pos = torch.arange(q.size(-2), device=q.device, dtype=torch.float32)
        freq = self.base ** (-torch.arange(0, self.head_dim, 2, device=q.device, dtype=torch.float32) / self.head_dim)
        angles = pos[:, None] * freq[None, :]
        cos = angles.cos().to(q.dtype)[None, None, :, :]
        sin = angles.sin().to(q.dtype)[None, None, :, :]
        return self.rotate(q, cos, sin), self.rotate(k, cos, sin)

def get_alibi_slopes(num_heads):
    if num_heads < 1:
        raise ValueError("num_head must be greater than 0")

    def power_of_two(n):
        start = 2 ** (-1 * (2 ** -(math.log2(n) - 3)))
        return [start ** (i + 1) for i in range(n)]

    n = 2 ** int(math.floor(math.log2(num_heads)))
    slopes = power_of_two(n)

    if n != num_heads:
        slopes += power_of_two(2 * n)[0::2][:num_heads - n]

    return torch.tensor(slopes, dtype = torch.float32)

# Multi-head self-attention
class MultiHeadSA(nn.Module):
    """Standard attention, RoPE or AliBi with causal and padding masks"""

    def __init__(self, d_model, num_heads, dropout = 0.2, causal = True, position_mode = "nope", query_chunk_size = 512, score_budget = 8_388_608):
        super().__init__()

        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if query_chunk_size < 1 or score_budget < 1:
            raise ValueError("Attention chunk settings must be positive")

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.causal = causal
        self.dropout = dropout
        self.position_mode = normalize_mode(position_mode)
        self.query_chunk_size = query_chunk_size
        self.score_budget = score_budget

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.output_dropout = nn.Dropout(dropout)

        if self.position_mode == "rope":
            self.rotary = RotaryPE(self.head_dim)
        if self.position_mode == "alibi":
            self.register_buffer("alibi_slopes", get_alibi_slopes(num_heads), persistent=False)

    def split_heads(self, x):
        B, T, _ = x.shape
        return x.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def build_mask(self, T, key_valid, dev, start = 0, end = None, key_end = None):
        """"Boolean mas: True means allowed, use absolute query positions"""
        end = T if end is None else end
        key_end = T if key_end is None else key_end
        mask = None

        if self.causal:
            qi = torch.arange(start, end, device = dev)[:, None]
            kj = torch.arange(key_end, device = dev)[None, :]
            mask = (kj <= qi)[None, None]
        if key_valid is not None:
            kv = key_valid[:, None, None, :key_end]
            mask = kv if mask is None else mask & kv

        return mask

    def attention_mask(self, T, key_valid, dev, start, end, key_end):
        mask = self.build_mask(T, key_valid, dev, start, end, key_end)
        if self.position_mode != "alibi":
            return mask

        qi = torch.arange(start, end, device = dev, dtype = torch.float32)[:, None]
        kj = torch.arange(key_end, device=dev, dtype=torch.float32)[None, :]
        dist = qi - kj
        if not self.causal:
            dist = dist.abs()
        bias = -self.alibi_slopes.float()[None, :, None, None] * dist[None, None]
        return bias if mask is None else bias.masked_fill(~mask, float("-inf"))

    def _chunk_attention(self, q, k, v, key_valid):
        B, H, T, _ = q.shape
        chunk = max(1, min(self.query_chunk_size, self.score_budget // (B * H *T)))
        p = self.dropout if self.training else 0.0
        outputs = []

        def make_block(start, end):
            # checkpoint recomputes in backward
            key_end = end if self.causal else T

            def block(q_part, all_k, all_v):
                mask = self.attention_mask(T, key_valid, q_part.device, start, end, key_end)

                return F.scaled_dot_product_attention(
                    q_part, all_k[:, :, :key_end], all_v[:, :, :key_end],
                    attn_mask=mask, dropout_p=p)
            return block

        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            q_part = q[:, :, start:end]
            block = make_block(start, end)
            if self.training and torch.is_grad_enabled():
                out = checkpoint(block, q_part, k, v, use_reentrant = False, preserve_rng_state = True)
            else:
                out = block(q_part, k, v)
            outputs.append(out)
        return torch.cat(outputs, dim = 2)

    def forward(self, x, key_valid = None, inspect = False):
        B, T, _ = x.shape
        q, k, v = (self.split_heads(f(x)) for f in (self.w_q, self.w_k, self.w_v))

        if self.position_mode == "rope":
            q, k = self.rotary(q, k)

        weights = None
        if inspect:
            if B * self.num_heads * T * T > self.score_budget:
                raise ValueError("Attention inspection is limited to small inputs")
            mask = self.attention_mask(T, key_valid, x.device, 0, T, T)

            with torch.autocast(device_type = x.device.type, enabled = False):
                scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
                if mask is not None:
                    if mask.dtype == torch.bool:
                        scores = scores.masked_fill(~mask, float("-inf"))
                    else:
                        scores = scores + mask.float()
                weights = F.softmax(scores, dim = -1).nan_to_num(nan = 0.0)
                context = (F.dropout(weights, self.dropout, self.training) @ v.float()).to(v.dtype)
        elif self.position_mode == "alibi" or T > 2048:
            context = self._chunk_attention(q, k, v, key_valid)
        else:
            mask = self.build_mask(T, key_valid, x.device)
            context = F.scaled_dot_product_attention(q, k, v, attn_mask = mask, dropout_p=self.dropout if self.training else 0.0)

        context = context.transpose(1, 2).contiguous().reshape(B, T, -1)
        out = self.output_dropout(self.w_o(context))
        return (out, {"weights": weights.detach()}) if inspect else out

# Transformer QA model (same Pre-LN blocks and last-token readout)
class TransformerQAModel(nn.Module):
    def __init__(self, vocab_size, num_classes, d_model = 128, num_heads = 4, num_layers = 4, ff_dim = 256, dropout = 0.1, position_mode = "nope", causal = True, max_length = None, query_chunk_size = 512, score_budget = 8_388_608, padding_idx = pad_idx):
        super().__init__()
        self.num_heads, self.num_layers = num_heads, num_layers
        self.position_mode = normalize_mode(position_mode)
        self.causal, self.max_length = causal, max_length
        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx = padding_idx)

        if self.position_mode == "ape":
            if max_length is None or max_length <= 0:
                raise ValueError("Length of input tensor must be greater than 0")
        elif self.position_mode == "sinusoidal":
            self.sinusoidal = SinusoidalPE(d_model)

        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "norm1": nn.LayerNorm(d_model),
            "attention": MultiHeadSA(d_model, num_heads, dropout,causal, self.position_mode, query_chunk_size, score_budget),
            "norm2": nn.LayerNorm(d_model),
            "ffn": nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model), nn.Dropout(dropout)),
        }) for _ in range(num_layers)])

        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

        # Initialize the extra APE table last so shared parameters start from; all 5 modes for a fixed seed
        if self.position_mode == "ape":
            self.position_embedding = nn.Embedding(max_length, d_model)

    def hidden_states(self, ids, lengths, inspect = False, layer = 0):
        B, T = ids.shape
        if inspect and not 0 <= layer < self.num_layers:
            raise ValueError("(Invalid) Layer index out of range")
        positions = torch.arange(T, device = ids.device)
        key_valid = positions[None, :] < lengths[:, None]
        x = self.word_embedding(ids)

        if self.position_mode == "ape":
            if T > self.max_length:
                raise ValueError("Length of input tensor must be greater than 0")
            x = x + self.position_embedding(positions)[None]

        elif self.position_mode == "sinusoidal":
            x = self.sinusoidal(x)
        x = self.embedding_dropout(x)
        detail = None

        for i, blk in enumerate(self.blocks):
            if inspect and i == layer:
                y, detail = blk["attention"](blk["norm1"](x), key_valid, inspect = True)
            else:
                y = blk["attention"](blk["norm1"](x), key_valid)

            x = x + y
            x = x + blk["ffn"](blk["norm2"](x))
        h = self.final_norm(x)
        return (h, detail) if inspect else h

    def forward(self, ids, lengths):
        h = self.hidden_states(ids, lengths)
        last = h[torch.arange(ids.size(0), device = ids.device), lengths - 1]
        return self.classifier(last)

# Use Stage 1's data, optimizer, shceduler, training and evaluation
def load_stage1():
    return importlib.import_module("stage1")


def reset_seed(seed: int= SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def make_model(cfg, vocab_size, num_classes, max_length = None):
    cfg = {**start_config, **cfg}
    return TransformerQAModel(
        vocab_size, num_classes, cfg["d_model"], cfg["num_heads"],
        cfg["num_layers"], cfg["ff_dim"], cfg["dropout"],
        cfg["position_mode"], cfg["causal"], max_length,
        cfg["query_chunk_size"], cfg["score_budget"])

def model_kwargs(cfg, vocab_size, num_classes, max_length = None):
    return dict(vocab_size = vocab_size, num_classes = num_classes, d_model = cfg["d_model"], num_heads = cfg["num_heads"],
                num_layers = cfg["num_layers"], ff_dim = cfg["ff_dim"],
                dropout = cfg["dropout"], position_mode = cfg["position_mode"],
                causal = cfg["causal"], max_length = max_length,
                query_chunk_size = cfg["query_chunk_size"], score_budget = cfg["score_budget"])

def _save_run(folder, name, net, cfg, row, hist, kwargs, data):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok = True)
    # Preserve each completed experiment independently of notebook staet
    pd.DataFrame([row]).to_csv(folder / f"{name}.csv", index = False)
    with (folder / f"{name}_history.json").open("w", encoding = "utf-8") as f:
        json.dump(hist, f, indent = 2)
    torch.save(
        {"model_state_dict": net.state_dict(), "model_kwargs": kwargs,
        "config": cfg, "seed": row["Seed"], "epochs": row["Epochs requested"],
        "answer_list": list(data.answer_list),
        "token_lut": torch.as_tensor(data.token_lut.copy()),
        "tokenizer_repo": data.tokenizer_repo,
        "max_train_length": data.MAX_TRAIN_LEN}, folder / f"{name}.pt"
    )

def run_config(cfg = None, verbose = True, epochs = None, seed = SEED, output_dir = "stage2_results", keep_model = False, data = None):
    data = load_stage1() if data is None else data
    cfg = {**start_config, **cfg}
    cfg["position_mode"] = normalize_mode(cfg["position_mode"])
    mode = cfg["position_mode"]

    if cfg["position_mode"] == "adam" and cfg["weight_decay"] != 0:
        raise ValueError("Adam does not support weight_decay option")
    epochs = data.epochs if epochs is None else int(epochs)
    if epochs < 1:
        raise ValueError("Epoch number must be greater than 0")
    name = f"{mode} seed{seed}"

    # reset batch ordering and initialization independently for each PE
    sampler = data.fit_loader.batch_sampler
    sampler.seed, sampler.epoch = seed, 0
    reset_seed(seed)

    max_length = max([data.MAX_TRAIN_LEN] + [len(x) for loader in data.test_loaders.values() for x in loader.dataset.ids])

    kwargs = model_kwargs(cfg, data.compact_vocab_size, data.num_classes, max_length = max_length if mode =="ape" else None)

    net = TransformerQAModel(**kwargs).to(data.device)

    # Restart training
    reset_seed(seed)
    hist = data.train_one_model(name, net, cfg, verbose = verbose, epochs = epochs)
    valid = data.evaluate_model(net, data.valid_loader)
    row = {
        "Model": PE_NAMES[mode], "position_mode": mode, "Seed": seed,
        **{k: cfg[k] for k in ("d_model", "ff_dim", "num_layers", "num_heads", "dropout", "optimizer", "lr", "scheduler", "causal", "weight_decay")},
        "Params": data.count_parameters(net),
        "Best epoch": hist["best_epoch"],
        "Epochs requested": epochs,
        "Epochs run": hist["epochs_run"],
        "Time (min)": hist["seconds"] / 60,
        "Val CE": valid["ce"],
        "Val acc (%)": valid["acc"],
        "Max train length": data.MAX_TRAIN_LEN,
        "APE capacity": max_length if mode == "ape" else None
    }
    errors, longer = {}, []
    eval_start = time.perf_counter()
    for L, loader in data.test_loaders.items():
        if np.mean([len(x) for x in loader.dataset.ids]) > data.MAX_TRAIN_LEN:
            longer.append(f"Acc {L}")
        try:
            metrics = data.evaluate_model(net, loader)
        except torch.cuda.OutOfMemoryError as e:
            errors[L] = str(e)
            metrics = {"acc": float("nan"), "ce": float("nan"), "n": 0}
        if L in errors:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"{L}: CUDA OOM, evaluation marked unavailable")

        row[f"Acc {L}"] = metrics["acc"]
        row[f"CE {L}"] = metrics["ce"]
        row[f"N {L}"] = metrics["n"]

    row["LenGen acc (%)"] = (float(np.mean([row[c] for c in longer]))
        if longer and all(np.isfinite(row[c]) for c in longer)
        else float("nan")
    )
    row["LenGen buckets"] = ", ".join(c[4:] for c in longer)
    row["Eval time (min)"] = (time.perf_counter() - eval_start) / 60
    row["Evaluation errors"] = json.dumps(errors)
    row["Status"] = "incomplete" if errors else "complete"
    net = net.cpu()
    if output_dir is not None:
        _save_run(output_dir, name, net, cfg, row, hist, kwargs, data)
    if keep_model:
        models[name] = net
    else:
        models.pop(name, None)
    histories[name], results[name] = hist, row
    del net
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"{PE_NAMES[mode]:16s} | val {row['Val acc (%)']:.1f}% | "
        f"len-gen {row['LenGen acc (%)']:.1f}% | {row['Time (min)']:.1f} min | "
        f"{row['Params']:,} params | {row['Status']}"
    )
    return row

def sweep(methods = PE_NAMES, base = None, epochs = None, seed = SEED, verbose = True, output_dir = "stage2_results", keep_model = False, data = None):
    """Run the PE sweep"""
    data = load_stage1() if data is None else data
    rows = []
    for method in methods:
        rows.append(run_config({**(base or {}), "position_mode": method}, verbose=verbose, epochs=epochs, seed=seed, output_dir=output_dir, keep_model=keep_model, data=data))

    if output_dir is not None:
        pd.DataFrame(rows).to_csv(Path(output_dir) / f"pe_comparison_seed{seed}.csv", index = False)

    return pd.DataFrame(rows)

def load_model(path, device = "cpu"):
    """Restore a checkpoint created by this module"""
    saved = torch.load(path, map_location = "cpu", weights_only = True)
    net = TransformerQAModel(**saved["model_kwargs"])
    net.load_state_dict(saved["model_state_dict"])
    return net.to(device).eval()


# Plot experiment results
def plot_sweep(df, output_dir, num_classes = 6):
    if df.empty:
        raise ValueError("No data")
    df = df.rename(columns={
        "Val acc (%)": "Val accuracy (%)",
        "LenGen acc (%)": "LenGen accuracy (%)"
    })
    folder = Path(output_dir) if output_dir is not None else None
    if folder is not None:
        folder.mkdir(parents = True, exist_ok = True)

    def finish(fig, filename):
        fig.tight_layout()
        if folder is not None:
            fig.savefig(folder / filename, dpi = 180, bbox_inches = "tight")
        plt.show()
        plt.close(fig)

    fig, ax = plt.subplots(figsize = (8, 4))
    pos = np.arange(len(df))
    ax.bar(pos - 0.18, df["Val accuracy (%)"], 0.36, label = "Validation")
    ax.bar(pos + 0.18, df["LenGen accuracy (%)"], 0.36, label="Length generalization")
    ax.set_xticks(pos, df["Model"], rotation=15)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    finish(fig, "pe_accuracy.png")

    fig, ax = plt.subplots(figsize = (8,4))
    cols = [c for c in df.columns if c.startswith("Acc ")]
    for _, r in df.iterrows():
        ax.plot([c[4:] for c in cols], [r[c] for c in cols], marker="o", label=r["Model"])

    ax.axhline(100 / num_classes, linestyle = "--", color = "red", label = "Random Chance")
    ax.set(xlabel="Test length", ylabel="Accuracy (%)", ylim=(0, 100))
    ax.legend()
    finish(fig, "accuracy_by_length.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for _, r in df.iterrows():
        if np.isfinite(r["LenGen accuracy (%)"]):
            ax.scatter(r["Time (min)"], r["LenGen accuracy (%)"], label=r["Model"])
    ax.set(xlabel="Training time (min)", ylabel="Length generalization accuracy (%)")
    if ax.has_data():
        ax.legend()
    finish(fig, "accuracy_vs_time.png")

def plot_histories(selected=None, output_dir=None):
    folder = Path(output_dir) if output_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    selected = list(histories) if selected is None else selected
    if not selected:
        raise ValueError("No training histories to plot")
    for name in selected:
        hist = histories[name]
        fig, ax = plt.subplots(figsize=(7, 4))
        ep = np.arange(1, len(hist["train_ce"]) + 1)
        ax.plot(ep, hist["train_ce"], label="Train CE")
        ax.plot(ep, hist["valid_ce"], label="Validation CE")
        ax.axvline(hist["best_epoch"], ls=":", color="gray", label="Best checkpoint")
        ax.set(xlabel="Epoch", ylabel="Cross entropy", title=name)
        ax.legend()
        fig.tight_layout()
        if folder is not None:
            fig.savefig(folder / f"{name}_loss.png", dpi=180, bbox_inches="tight")
        plt.show()
        plt.close(fig)

# Offline sanity checks
def smoke_test(device = "cpu"):
    """Check all PE modes, masking, reference attention, gradients and APE OOD"""
    device = torch.device(device)
    reset_seed()
    ids = torch.randint(2, 54, (2, 12), device = device)
    lengths = torch.tensor([12, 7], device = device)
    ids[1, 7:] = 0
    labels = torch.tensor([1, 4], device = device)
    rows = []

    for mode in PE_METHODS:
        net = TransformerQAModel(64, 6, d_model = 32, num_heads = 4, num_layers = 2, ff_dim = 64, dropout = 0.0, position_mode = mode, max_length = 32, query_chunk_size = 4).to(device)
        net.train()
        logits = net(ids, lengths)
        assert logits.shape == (2, 6) and torch.isfinite(logits).all()
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        net.eval()
        with torch.no_grad():
            h, detail = net.hidden_states(ids, lengths, inspect = True)
            w = detail["weights"]
            assert torch.isfinite(w).all()
            assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol = 1e-5)
            assert (w.triu(1) == 0).all() and (w[1, :, :, 7:] == 0).all()
            assert torch.allclose(h, net.hidden_states(ids, lengths), atol = 2e-5, rtol = 2e-5)

            long_ids = torch.randint(2, 64, (1, 24), device = device)
            assert torch.isfinite(net(long_ids, torch.tensor([24], device = device))).all()

        rows.append({
            "PE": PE_NAMES[mode],
            "Forward": "PASS",
            "Backward": "PASS",
            "Causal/padding mask": "PASS",
            "Inspection parity": "PASS",
            "Longer input": "PASS"
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--smoke-test", action = "store_true", help = "Offline functional tests")
    parser.add_argument("--run", action = "store_true", help = "Run the BABILong PE comparison")
    parser.add_argument("--epochs", type = int, default = None)
    parser.add_argument("--output-dir", type = str, default = "stage2_results")
    args = parser.parse_args()
    if args.smoke_test:
        print(smoke_test().to_string(index = False))
    elif args.run:
        df = sweep(epochs = args.epochs, output_dir = args.output_dir)
        print(df.to_string(index = False))
        plot_sweep(df, args.output_dir)
        plot_histories(output_dir=args.output_dir)
    else:
        parser.print_help()
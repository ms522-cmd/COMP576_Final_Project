"""
Stage 4 (Idea 1: forwared delayed copy, full experiment harness)
R ... C [six binary offset tokens] ... [source] ... C [recall] ...
"""

from dataclasses import dataclass, asdict, replace
import numpy as np

@dataclass(frozen = True)
class Method1Config:
    seq_len: int = 256 # model input length; raw sequence is T+1
    n_values: int = 128
    m: int = 3 # number of source/recall tokens
    offset_bits: int = 6
    dist_ks: tuple = (7, 17)  # half-open training range
    dist_sq: tuple = (15, 25)
    query_min: int = 180

    def __post_init__(self):
        if min(self.seq_len, self.m, self.offset_bits) < 1 or self.n_values < 2:
            raise ValueError("Invalid sequence, source, or vocabulary size")
        if not 1 <= self.query_min <= self.seq_len - self.m:
            raise ValueError("Invalid query, source, or vocabulary size")
        for bounds in (self.dist_ks, self.dist_sq):
            if len(bounds) != 2 or not 1 <= bounds[0] < bounds[1]:
                raise ValueError("Expected positive half-open distance ranges")
        self.check_distance(self.dist_ks[0], self.dist_sq[0])
        self.check_distance(self.dist_ks[1] - 1, self.dist_sq[1] - 1)

    @property
    def r_id(self):
        return self.n_values

    @property
    def c_id(self):
        return self.n_values + 1

    @property
    def bit0_id(self):
        return self.n_values + 2

    @property
    def bit1_id(self):
        return self.n_values + 3

    @property
    def vocab_size(self):
        return self.n_values + 4

    def check_distance(self, d_ks, d_sq):
        if not self.offset_bits < d_ks < 2 ** self.offset_bits:
            raise ValueError("d_ks must leave room for the cue and fit in its bits")
        if d_sq < 1:
            raise ValueError("d_sq must be positive")
        if self.query_min - d_sq - (self.m - 1) - d_ks < 1:
            raise ValueError("Query is too small")

class Method1Generator:
    def __init__(self, cfg = None, seed = 420):
        self.cfg = cfg if cfg is not None else Method1Config()
        self.rng = np.random.default_rng(seed)

    def sample(self, d_ks = None, d_sq = None):
        c, r = self.cfg, self.rng
        d_ks = int(r.integers(*c.dist_ks)) if d_ks is None else int(d_ks)
        d_sq = int(r.integers(*c.dist_sq)) if d_sq is None else int(d_sq)
        c.check_distance(d_ks, d_sq)

        # Same query-position support for all feasible distance pairs
        q = int(r.integers(c.query_min, c.seq_len - c.m + 1))
        s = q - d_sq - (c.m - 1)
        k = s -d_ks

        tokens = r.integers(0, c.n_values, size = c.seq_len + 1, dtype = np.int64)
        source = tokens[s : s + c.m].copy()
        tokens[0] = c.r_id
        tokens[k] = tokens[q] = c.c_id
        bits = [(d_ks >> b) & 1 for b in range(c.offset_bits - 1, -1, -1)]
        tokens[k + 1 : k + 1 + c.offset_bits] = np.where(bits, c.bit1_id, c.bit0_id)
        tokens[q + 1 : q + 1 +c.m] = source

        # Mask marks target token positions (not input / logit positions
        recall_mask = np.zeros(c.seq_len + 1, dtype = bool)
        recall_mask[q + 1 : q + 1 + c.m] = True
        meta = dict(key_pos = k, source_pos = s, query_pos = q, d_ks = d_ks, d_sq = d_sq, source = source)

        return tokens, recall_mask, meta

    def batch(self, batch_size, d_ks = None, d_sq = None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows = [self.sample(d_ks, d_sq) for _ in range(batch_size)]
        return np.stack([row[0] for row in rows]), np.stack([row[1] for row in rows])

def decode_offset(tokens, cfg, key_pos):
    bits = tokens[key_pos + 1 : key_pos + 1 + cfg.offset_bits]
    if len(bits) != cfg.offset_bits or not np.isin(bits, [cfg.bit0_id, cfg.bit1_id]).all():
        raise ValueError("Invalid offset cue")
    result = 0

    for bit in bits:
        result = (result << 1) | int(bit == cfg.bit1_id)

    return result

def oracle(tokens, cfg):
    """Recover the source using only the prefix through the query C"""
    keys = np.flatnonzero(tokens == cfg.c_id)
    if len(keys) != 2:
        raise ValueError("Expected exactly two C markers")
    k, q = map(int, keys)
    s = k + decode_offset(tokens, cfg, k)

    if not k + cfg.offset_bits < s or s + cfg.m > q:
        raise ValueError("Source is outside the valid prefix")

    return tokens[s : s + cfg.m].copy()

def check_generator():
    c = Method1Config()
    g = Method1Generator(c, seed = 420)
    pairs = [(None, None)] * 200 + [(7, 15), (16, 24), (25, 40), (40, 100), (63, 100)]

    for d_ks, d_sq in pairs:
        x, mask, info = g.sample(d_ks, d_sq)
        k, s, q = (info[z] for z in ("key_pos", "source_pos", "query_pos"))

        assert x.shape == mask.shape == (c.seq_len + 1,)
        assert 0 <= x.min() <= x.max() < c.vocab_size
        assert 0 < k < s < q
        assert s - k == info["d_ks"]
        assert q - (s + c.m - 1) == info["d_sq"]
        assert x[0] == c.r_id and np.count_nonzero(x == c.r_id) == 1
        assert np.array_equal(np.flatnonzero(x == c.c_id), [k, q])
        assert np.array_equal(np.flatnonzero(mask), np.arange(q + 1, q + 1 + c.m))
        assert np.array_equal(np.flatnonzero(mask[1:]), np.arange(q, q + c.m))
        assert decode_offset(x, c, k) == info["d_ks"]
        assert np.array_equal(oracle(x[:q + 1], c), x[mask])
        assert np.all(x[s:s + c.m] < c.n_values)

        # No other special tokens in filler
        reserved = np.zeros_like(mask)
        reserved[0] = reserved[q] = True
        reserved[k : k + 1 + c.offset_bits] = True
        assert np.all(x[~reserved] < c.n_values)

    a, am = Method1Generator(c, 1).batch(4)
    b, bm = Method1Generator(c, 1).batch(4)
    assert a.shape == am.shape == (4, c.seq_len + 1)
    assert np.array_equal(a, b) and np.array_equal(am, bm)
    assert np.all(am.sum(axis = 1) == c.m)

    for distances in [(6, 15), (64, 15), (7, 0), (63, 200)]:
        try:
            g.sample(*distances)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid distances accepted: {distances}")
    print(f"Method 1 generator checks passed ({len(pairs)} samples, batch, seed, invalid distances)")


# Model and training settings
import argparse
import json
import random
import time
from itertools import product
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from stage2 import TransformerQAModel, PE_METHODS, PE_NAMES, normalize_mode

MODEL_CONFIG = dict(d_model = 128, ff_dim = 256, num_layers = 4, num_heads = 4, dropout = 0.1, causal = True, position_mode = 'nope', query_chunk_size = 512, score_budget = 8_388_608)

@dataclass
class TrainConfig:
    optimizer: str = 'adamw'
    lr: float = 3e-4
    weight_decay: float = 1e-4
    scheduler: str = 'plateau'
    lr_factor: float = 0.5
    lr_patience: int = 3
    min_lr: float = 1e-5
    batch_size: int = 64
    steps: int = 20000
    eval_every: int = 500
    val_batches: int = 8
    log_every: int = 100
    grad_clip: float = 1.0
    seed: int = 420

DEFAULT_EVAL = dict(
    n_samples = 128, batch_size = 32, seed = 2027,
    ks_values = (7, 8, 12, 16, 20, 24, 32, 40, 63),
    sq_values = (2, 5, 10, 15, 20, 24, 30, 40, 60, 80, 100),
    fixed_ks = 12, fixed_sq = 20, fixed_qk = None, rollout = True
)
PILOT_EVAL = dict(
    n_samples = 128, batch_size = 16,
    ks_values = (7, 12, 16, 24, 40),
    sq_values = (15, 20, 24, 40, 80),
    rollout = True
)

class TransformerLM(TransformerQAModel):
    """Same per-position LM head as Stage 4, zero is a real data token"""
    def __init__(self, vocab_size, **kw):
        kw.setdefault('padding_idx', None)
        super().__init__(vocab_size, num_classes = vocab_size, **kw)

    def forward(self, ids, lengths = None):
        if lengths is None:
            lengths = torch.full((ids.size(0), ), ids.size(1), device = ids.device, dtype = torch.long)
        return self.classifier(self.hidden_states(ids, lengths))

def build_model(model_cfg, vocab_size, seq_len):
    cfg = {**MODEL_CONFIG, **model_cfg}
    if not cfg['causal']:
        raise ValueError(f"causal mode not supported: {cfg['causal']}")
    mode = normalize_mode(cfg['position_mode'])
    return TransformerLM(
        vocab_size, d_model = cfg['d_model'], num_heads = cfg['num_heads'],
        num_layers = cfg['num_layers'], ff_dim = cfg['ff_dim'], dropout = cfg['dropout'],
        position_mode = mode, causal = True, max_length = seq_len if mode == 'ape' else None,
        query_chunk_size = cfg['query_chunk_size'], score_budget = cfg['score_budget']
    )

def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_optimizer(tc, params):
    if tc.optimizer == 'adamw':
        return torch.optim.AdamW(params, lr = tc.lr, weight_decay = tc.weight_decay)
    if tc.optimizer == 'adam':
        return torch.optim.Adam(params, lr = tc.lr)
    raise ValueError("Unknown optimizer: ", tc.optimizer)


def amp_enabled(device):
    return device.type == 'cuda' and torch.cuda.is_bf16_supported()

def autocast(device, use_amp):
    return torch.autocast(device_type = device.type, dtype = torch.bfloat16, enabled = use_amp)

def logits_targets(model, x, mask, device, use_amp = False):
    """Shift the target-position mask by one to align with next-token logits"""
    x = torch.as_tensor(x, dtype = torch.long, device = device)
    mask = torch.as_tensor(mask[:, 1:], dtype = torch.bool, device = device)

    with autocast(device, use_amp):
        logits = model(x[:, :-1])

    return logits[mask].float(), x[:, 1:][mask]

@torch.no_grad()
def eval_batches(model, batches, cfg, device, use_amp = False, rollout = False):
    """
    Teacher-forced CE/token/exact-match, and optional free-running recall
    Free-running prediction overwrites earlier recalled tokens before the next forward pass. All tokens after the query are initially cleared. In this evaluation mode, the model never sees the correct earlier recalled tokens.
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()
    ce = token_ok = exact_ok = first_ok = rollout_ok = rollout_exact = n = 0
    fixed_ks_ok = fixed_sq_ok = 0

    try:
        for x, mask in batches:
            lg, targets = logits_targets(model, x, mask, device, use_amp)
            b = x.shape[0]
            matches = (lg.argmax(-1) == targets).reshape(b, cfg.m)
            ce += F.cross_entropy(lg, targets,reduction = 'sum').item()
            token_ok += matches.sum().item()
            exact_ok += matches.all(1).sum().item()
            first_ok += matches[:, 0].sum().item()

            # Two cue-blind baselines guess a fixed training-range distance
            for row, m in zip(x, mask):
                k, q = np.flatnonzero(row == cfg.c_id)
                target = row[m]
                a = k + (cfg.dist_ks[0] + cfg.dist_ks[1] - 1) // 2
                z = q - (cfg.dist_sq[0] + cfg.dist_sq[1] - 1) // 2 - (cfg.m - 1)

                if k + cfg.offset_bits < a and a + cfg.m <= q:
                    fixed_ks_ok += int((row[a : a + cfg.m] == target).sum())
                if k + cfg.offset_bits < z and z + cfg.m <= q:
                    fixed_sq_ok += int((row[z : z + cfg.m] == target).sum())

            if rollout:
                ids = torch.as_tensor(x[:, :-1].copy(), device = device, dtype = torch.long)
                q = torch.as_tensor(mask.argmax(axis = 1) - 1, device = device)
                idx = torch.arange(b, device = device)
                positions = torch.arange(ids.shape[1], device = device)[None, :]
                ids.masked_fill_(positions > q[:, None], 0)
                preds = []

                for j in range(cfg.m):
                    # No future token can affect the selected logit (causal mask)
                    with autocast(device, use_amp):
                        pred = model(ids)[idx, q + j].argmax(-1)
                    preds.append(pred)
                    if j + 1 < cfg.m:
                        ids[idx, q + j + 1] = pred

                correct = torch.stack(preds, dim = 1) == targets.reshape(b, cfg.m)
                rollout_ok += correct.sum().item()
                rollout_exact += correct.all(1).sum().item()
            n += b
    finally:
        model.train(was_training)

    if not n:
        raise ValueError("No evaluation samples")
    return dict(
        ce = ce / (n * cfg.m), accuracy_pct = 100 * token_ok / (n *cfg.m),
        exact_match_pct = 100 * exact_ok / n, first_token_pct = 100 * first_ok / n,
        rollout_accuracy_pct = 100 * rollout_ok / (n * cfg.m) if rollout else None,
        rollout_exact_match_pct = 100 * rollout_exact / n if rollout else None,
        fixed_ks_baseline_pct = 100 * fixed_ks_ok / (n * cfg.m),
        fixed_sq_baseline_pct = 100 * fixed_sq_ok / (n * cfg.m),
        chance_pct = 100 / cfg.n_values, exact_chance_pct = 100 / (cfg.n_values ** cfg.m),
        n_samples = n, n_tokens = n * cfg.m
    )

def train_method1(cfg, pe, tc, device, model_overrides = None, verbose = True):
    device = torch.device(device)
    if min(tc.steps, tc.batch_size, tc.eval_every, tc.val_batches, tc.log_every) < 1:
        raise ValueError("Training counts must be positive")
    if tc.scheduler != "plateau":
        raise ValueError("Scheduler must be 'plateau'")
    reset_seed(tc.seed)
    model_cfg = {**MODEL_CONFIG, **(model_overrides or {}), 'position_mode': normalize_mode(pe)}
    model = build_model(model_cfg, cfg.vocab_size, cfg.seq_len).to(device)
    amp = amp_enabled(device)
    opt = make_optimizer(tc, model.parameters())
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor = tc.lr_factor, patience = tc.lr_patience, min_lr = tc.min_lr)
    gen = Method1Generator(cfg, tc.seed)
    vg = Method1Generator(cfg, tc.seed + 999999)
    val = [vg.batch(tc.batch_size) for _ in range(tc.val_batches)]
    hist = {k: [] for k in ('step', 'train_ce', 'valid_ce', 'valid_acc', 'valid_exact_match', 'lr')}
    best_ce, best_step, best_w = float('inf'), None, None
    total = count = 0
    t0 = time.perf_counter()
    model.train()

    for step in range(1, tc.steps + 1):
        x, mask = gen.batch(tc.batch_size)
        opt.zero_grad(set_to_none = True)
        lg, target = logits_targets(model, x, mask, device, amp)
        loss = F.cross_entropy(lg, target)

        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        total += loss.item(); count += 1

        if verbose and (step % tc.log_every == 0 or step == 1):
            print(f'{pe} step {step}/{tc.steps}: loss {loss.item():.4f}', flush=True)
        if step % tc.eval_every == 0 or step == tc.steps:
            a = eval_batches(model, val, cfg, device, amp)
            sched.step(a['ce'])
            values = (step, total/count, a['ce'], a['accuracy_pct']/100, a['exact_match_pct']/100, opt.param_groups[0]['lr'])

            for key, v in zip(hist, values):
                hist[key].append(v)
            total = count = 0
            if a['ce'] < best_ce:
                best_ce, best_step = a['ce'], step
                best_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose:
                print(
                    f"  val CE {a['ce']:.4f} | token acc {a['accuracy_pct']:.2f}% | exact {a['exact_match_pct']:.2f}%", flush=True)

    if best_w is None:
        raise RuntimeError("No finite validation checkpoint")

    model.load_state_dict(best_w)
    model.eval()
    hist.update(best_step = best_step,best_valid_ce = best_ce, seconds = time.perf_counter() - t0)

    return model, model_cfg, hist, amp


# Distance sweep and results persistence

def evaluation_specs(cfg, ev):
    ks = tuple(sorted(set(ev['ks_values'])))
    sq = tuple(sorted(set(ev['sq_values'])))
    if not ks or not sq or min(ev['n_samples'], ev['batch_size']) < 1:
        raise ValueError('Nonempty distance grids and positive sample counts required')

    specs = [('iso_ks', a, ev['fixed_sq']) for a in ks]
    specs += [('iso_sq', ev['fixed_ks'], b) for b in sq]
    specs += [('joint', a, b) for a, b in product(ks, sq)]

    if ev['fixed_qk'] is not None:
        extra = [('fixed_qk', a, ev['fixed_qk'] - a - (cfg.m - 1)) for a in ks
                 if ev['fixed_qk'] - a - (cfg.m - 1) >= 1]
        if not extra:
            raise ValueError("No feasible fixed_qk pairs")
        specs += extra

    for _, a, b in specs:
        cfg.check_distance(a, b)

    return specs

def evaluate_forward_copy(model, cfg, device, use_amp = False, **overrides):
    ev = {**DEFAULT_EVAL, **overrides}
    specs = evaluation_specs(cfg, ev)
    cache, rows = {}, []
    for sweep, a, b in specs:
        if (a, b) not in cache:
            # Independent fixed test set per distance, matched across PE and training seeds
            seed = int(np.random.SeedSequence([ev['seed'], a, b]).generate_state(1)[0])
            gen = Method1Generator(cfg, seed)
            batches = (gen.batch(min(ev['batch_size'], ev['n_samples'] - i), a, b)
                        for i in range(0, ev['n_samples'], ev['batch_size']))
            cache[a, b] = eval_batches(model, batches, cfg, device, use_amp, ev['rollout'])
        rows.append(dict(
            sweep = sweep, d_ks = a, d_sq = b, d_qk = a + cfg.m - 1 + b,
            ks_in_range = cfg.dist_ks[0] <= a < cfg.dist_ks[1],
            sq_in_range = cfg.dist_sq[0] <= b < cfg.dist_sq[1],
            **cache[a, b]
        ))

    return pd.DataFrame(rows)

def _jsonable(obj):
    return json.loads(json.dumps(obj))

def _write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent = 2), encoding = 'utf-8')
    tmp.replace(path)

def _write_csv(path, df):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index = False)
    tmp.replace(path)


def load_model(path, device = 'cpu'):
    # Load only our own checkpoint files from trusted sources
    saved = torch.load(path, map_location = 'cpu', weights_only = True)
    model = build_model(saved["model_config"], saved["vocab_size"], saved["seq_len"])
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval()


def run_forward_copy(pe_methods = ('nope',), cfg = None, tc = None, out_dir = 'runs/methodq_formal_20000', device = None, ev = None, model_overrides = None, verbose = True):
    """
    Train independently, save before evaluation, resume completed training safely
    Existing runs with mismatched configurations will be rejected and will never be overwritten silently.
    """
    cfg, tc == cfg or Method1Config, tc or TrainConfig()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    ev = {**DEFAULT_EVAL, **(ev or {})}
    evaluation_specs(cfg, ev)
    if isinstance(pe_methods, str):
        pe_methods = PE_METHODS if pe_methods == 'all' else (pe_methods,)
    modes = tuple(dict.fromkeys(normalize_mode(p) for p in pe_methods))
    if not modes:
        raise ValueError('Select at least one PE')
    folder = Path(out_dir);
    folder.mkdir(parents = True, exist_ok =True)
    # Shared manifest prevents mixing incompatible runs in the same output directory
    train_common = asdict(tc);
    train_common.pop('seed')
    common_model = {**MODEL_CONFIG, **(model_overrides or {})};
    common_model.pop('position_mode')
    manifest = _jsonable(dict(
        version = 1, task_config = asdict(cfg),
        train_config = train_common,
        model_config = common_model, evaluation = ev
    ))
    manifest_path = folder / 'settings.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f'Different experiment settings in {folder}; choose a new directory')
    else:
        if any(folder.glob('method1_*')):
            raise FileExistsError('Existing outputs without settings manifest')
        _write_json(manifest_path, manifest)
    for pe in modes:
        tag = f'method1_{pe}_seed{tc.seed}'
        cp = folder / f'{tag}.pt';
        hp = folder / f'{tag}_history.json';
        csv = folder / f'{tag}.csv'
        settings = _jsonable(dict(**manifest, seed = tc.seed, pe = pe))
        if cp.exists():
            saved = torch.load(cp, map_location = 'cpu', weights_only = True)
            if saved.get('settings') != settings:
                raise ValueError(f'Mismatched checkpoint: {cp}')
            if not hp.exists():
                _write_json(hp, dict(history = saved['history'], settings = settings))
            if csv.exists():
                print(f'{tag}: already complete');
                continue
            del saved
            model = load_model(cp, device);
            amp = amp_enabled(device)
            print(f'{tag}: resume evaluation (no retraining)', flush=True)
        else:
            if hp.exists() or csv.exists():
                raise FileExistsError(f'Output without checkpoint: {tag}')
            model, mc, hist, amp = train_method1(cfg, pe, tc, device, model_overrides, verbose)
            tmp = cp.with_suffix('.tmp')
            torch.save(dict(model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                            model_config = mc, vocab_size = cfg.vocab_size, seq_len = cfg.seq_len, task_config = asdict(cfg), history = hist, settings = settings), tmp)
            tmp.replace(cp)
            _write_json(hp, dict(history = hist, settings = settings))
        table = evaluate_forward_copy(model, cfg, device, amp, **ev)
        table.insert(0, 'pe', pe);
        table.insert(1, 'seed', tc.seed)
        _write_csv(csv, table)
        del model
        if device.type == 'cuda': torch.cuda.empty_cache()
    result = load_results(folder)
    _write_csv(folder / 'summary.csv', summarize_results(result))
    return result

def load_results(out_dir = 'runs/methods1_formal_20000'):
    paths = sorted(Path(out_dir).glob('method1_*_seed*.csv'))
    if not paths:
        raise FileNotFoundError(f'No results in {out_dir}')
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index = True)

    if df.duplicated(['pe', 'seed', 'sweep','d_ks', 'd_sq']).any():
        raise ValueError('Duplicate pe, seed, sweep (Method 1 result rows)')
    return df

def summarize_results(df):
    metrics = [
        'accuracy_pct', 'exact_match_pct', 'first_token_pct', 'rollout_accuracy_pct',
        'rollout_exact_match_pct', 'fixed_ks_baseline_pct', 'fixed_sq_baseline_pct', 'ce'
    ]
    keys = ['pe', 'seed', 'sweep', 'ks_in_range', 'sq_in_range']
    return df.groupby(keys, as_index = False).agg(**{f'mean_{m}':(m,'mean') for m in metrics}, evaluated_distances=('d_ks','size'))


# Plots
def plot_forward_copy(df, out_dir = "runs/methods1_formal_20000", show = True):
    folder = Path(out_dir); folder.mkdir(parents = True, exist_ok = True)
    metrics = [('accuracy_pct', 'Teacher-forced token accuracy'), ('exact_match_pct', 'Teacher-forced exact match')]

    if df['rollout_accuracy_pct'].notna().any():
        metrics += [
            ('rollout_accuracy_pct', 'Autoregressive token accuracy'),
            ('rollout_exact_match_pct', 'Autoregressive exact match'),
        ]
    for seed, sub in df.groupby('seed'):
        for metric, label in metrics:
            fig, axes = plt.subplots(1, 2, figsize = (12, 4))
            for ax, sweep, axis in zip(axes, ('iso_ks', 'iso_sq'), ('d_ks', 'd_sq')):
                part = sub[sub.sweep == sweep]
                for pe, g in part.groupby('pe'):
                    g = g.sort_values(axis)
                    ax.plot(g[axis], g[metric], marker = 'o', label = PE_NAMES[pe])

                if not part.empty:
                    inside = part[part['ks_in_range' if axis == 'd_ks' else 'sq_in_range']][axis]
                    if len(inside):
                        ax.axvspan(inside.min(), inside.max(), alpha = 0.12, label = "In-range tested distances")

                    chance = 'exact_chance_pct' if 'exact_match' in metric else 'chance_pct'
                    ax.axhline(part[chance].iloc[0], color = 'gray', linestyle = '--', label = 'Uniform chance')

                    if metric == 'accuracy_pct':
                        for col, lab in [('fixed_ks_baseline_pct', 'Fixed KS baseline'), ('fixed_sq_baseline_pct', 'Fixed SQ baseline')]:
                            g = part.groupby(axis, as_index = False)[col].mean().sort_values(axis)
                            ax.plot(g[axis], g[col], linestyle = ':', label = lab)

                ax.set(xlabel = axis, ylabel = 'Accuracy (%)', ylim = (0, 100), title = sweep)
                ax.legend(fontsize = 7)

            fig.suptitle(f'{label} | seed {seed}'); fig.tight_layout()
            fig.savefig(folder/f'curves_{metric}_seed{seed}.png',dpi=160,bbox_inches='tight')
            if show: plt.show()
            plt.close(fig)

            for pe, g in sub[sub.sweep == 'joint'].groupby('pe'):
                grid = g.pivot(index = 'd_ks', columns = 'd_sq', values = metric).sort_index().sort_index(axis = 1)
                fig, ax = plt.subplots(figsize=(8, 5))
                im = ax.imshow(grid.values, origin = 'lower', aspect = 'auto', vmin = 0, vmax = 100)
                ax.set(
                    xticks = range(len(grid.columns)), xticklabels = grid.columns,
                    yticks = range(len(grid.index)), yticklabels = grid.index,
                    xlabel = 'd_sq', ylabel = 'd_ks',
                    title = f'{PE_NAMES[pe]} | {label} | seed {seed}'
                )
                fig.colorbar(im, ax = ax, label = 'Accuracy (%)');
                fig.tight_layout()
                fig.savefig(folder / f'grid_{pe}_{metric}_seed{seed}.png', dpi = 160, bbox_inches  ='tight')
                if show:
                    plt.show()
                plt.close(fig)


# Smoke tests and CLI
import tempfile

def smoke_test_forward_copy(device = 'cpu'):
    check_generator()
    device = torch.device(device)
    c = Method1Config(seq_len = 64, query_min =45, dist_ks = (7, 10), dist_sq = (5, 9))
    tiny = dict(d_model = 16, ff_dim = 32, num_heads = 2, num_layers = 1, dropout = 0.0)
    tc = TrainConfig(steps = 2, batch_size = 2, eval_every = 1, val_batches = 1, log_every = 1)
    ev = dict(
        ks_values = (7, 10), sq_values = (5, 10),
        fixed_ks = 8, fixed_sq = 6, n_samples = 3, batch_size = 2, rollout = True
    )
    x, m = Method1Generator(c, 420).batch(2)
    for pe in PE_METHODS:
        net = build_model({**tiny, 'position_mode': pe}, c.vocab_size, c.seq_len).to(device).eval()
        ids = torch.as_tensor(x[:, :-1].copy(), device = device)
        with torch.no_grad():
            orig = net(ids)
            changed = ids.clone();
            changed[:, -2] = (changed[:, -2] + 1) % c.n_values
            assert torch.allclose(orig[:, :-2], net(changed)[:, :-2], atol = 1e-5, rtol = 1e-5), pe
        assert net.word_embedding.padding_idx is None
        lg, t = logits_targets(net, x, m, device)
        assert lg.shape == (2 * c.m, c.vocab_size) and t.shape == (2 * c.m,)
        F.cross_entropy(lg, t).backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print(f'{pe}: shape, causal mask, backward passed')
    with tempfile.TemporaryDirectory() as td:
        df = run_forward_copy(PE_METHODS, c, tc, td, device, ev, tiny, verbose = False)
        assert len(df) == 5 * 8 and (df.n_tokens == 3 * c.m).all()
        assert df.rollout_accuracy_pct.notna().all()
        assert ((df.accuracy_pct >= 0) & (df.accuracy_pct <= 100)).all()
        df2 = run_forward_copy(PE_METHODS, c, tc, td, device, ev, tiny, verbose = False)
        pd.testing.assert_frame_equal(df, df2)
        # Remove one CSV to verify checkpoint-only evaluation recovery.
        Path(td, 'method1_nope_seed420.csv').unlink()
        df3 = run_forward_copy(('nope',), c, tc, td, device, ev, tiny, verbose = False)
        pd.testing.assert_frame_equal(df, df3)
        plot_forward_copy(df, td, show = False)
        assert Path(td, 'summary.csv').exists() and list(Path(td).glob('grid_*.png'))
    print('Method 1 smoke tests passed: all five PE, training, evaluation, save/reload, resume and plots.')

def main():
    p=argparse.ArgumentParser(description = __doc__)
    p.add_argument('--smoke-test',action = 'store_true')
    p.add_argument('--check-generator',action = 'store_true')
    p.add_argument('--pilot',action = 'store_true')
    p.add_argument('--plot-only',action = 'store_true')
    p.add_argument('--pe',nargs = '+',default = ['nope'])
    p.add_argument('--steps',type = int)
    p.add_argument('--seed',type = int,default = 420)
    p.add_argument('--device',default = None)
    p.add_argument('--out-dir',default = None)
    p.add_argument('--no-rollout',action = 'store_true')
    args = p.parse_args()
    if args.check_generator:
        check_generator();
        return
    if args.smoke_test:
        smoke_test_forward_copy(args.device or 'cpu');
        return
    steps = args.steps or (300 if args.pilot else 20000)
    out = args.out_dir or (f'runs/method1_pilot_{steps}steps' if args.pilot else f'runs/method1_formal_{steps}steps')
    if args.plot_only:
        plot_forward_copy(load_results(out),out,show = False);
        return
    tc = TrainConfig(steps = steps, seed = args.seed,
                   eval_every = 100 if args.pilot else 500,
                   log_every = 50 if args.pilot else 100)
    ev = {**(PILOT_EVAL if args.pilot else {}),'rollout':not args.no_rollout}
    pe = PE_METHODS if args.pe == ['all'] else args.pe
    df = run_forward_copy(pe, tc = tc, out_dir = out, device = args.device, ev = ev)
    plot_forward_copy(df, out, show = False)
    print(summarize_results(df).to_string(index = False))

if __name__=='__main__':
    main()
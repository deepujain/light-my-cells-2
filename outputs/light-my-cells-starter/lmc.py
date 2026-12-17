"""Small, inspectable image-to-image training project. Not an official submission adapter."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

# Our manifest order, NOT a claim about the challenge's Docker output order.
CHANNELS = ['nucleus', 'mitochondria', 'tubulin', 'actin']


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for(name):
    if name == 'auto':
        name = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable in this process; use --device cpu.')
    return torch.device(name)


def normalize(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f'Expected a 2D TIFF plane, got {a.shape}. Inspect axes before selecting planes.')
    if not np.isfinite(a).all():
        raise ValueError('Image contains NaN or infinity.')
    lo, hi = np.percentile(a, [1, 99.5])
    return np.clip((a - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def read_image(path):
    return normalize(tifffile.imread(path))


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        required = {'sample_id', 'group_id', 'split', 'input', *CHANNELS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Manifest needs columns: {sorted(required)}')
        rows = list(reader)
    if not rows:
        raise ValueError('Empty manifest.')
    seen, group_splits, file_splits = set(), {}, {}
    for row in rows:
        if not row['sample_id'] or row['sample_id'] in seen:
            raise ValueError('sample_id must be nonempty and unique.')
        seen.add(row['sample_id'])
        if row['split'] not in ('train', 'val') or not row['group_id']:
            raise ValueError('Use split=train or val, with a nonempty biological/acquisition group_id.')
        previous = group_splits.setdefault(row['group_id'], row['split'])
        if previous != row['split']:
            raise ValueError('Data leakage: one group_id appears in both train and val.')
        for key in ['input', *CHANNELS]:
            if row[key]:
                p = (path.parent / row[key]).resolve()
                if not p.is_file():
                    raise ValueError(f'Missing file: {p}')
                previous = file_splits.setdefault(str(p), row['split'])
                if previous != row['split']:
                    raise ValueError(f'Data leakage: image appears in both splits: {p}')
                row[key] = str(p)
        if not row['input'] or not any(row[c] for c in CHANNELS):
            raise ValueError('Each row needs an input and at least one target channel.')
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        if not selected:
            raise ValueError(f'No {split} rows.')
        if not all(any(r[c] for r in selected) for c in CHANNELS):
            raise ValueError(f'All four channels need at least one labeled example in {split}.')
    return rows


class Patches(Dataset):
    def __init__(self, rows, patch, training):
        self.rows, self.patch, self.training = rows, patch, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = read_image(row['input'])
        y = np.zeros((4, *x.shape), np.float32)
        mask = np.zeros((4, 1, 1), np.float32)
        for i, channel in enumerate(CHANNELS):
            if row[channel]:
                target = read_image(row[channel])
                if target.shape != x.shape:
                    raise ValueError(f'Input/target size mismatch: {row["sample_id"]}')
                y[i], mask[i] = target, 1
        h, w = x.shape
        if min(h, w) < self.patch:
            raise ValueError(f'{row["sample_id"]} is smaller than patch size {self.patch}.')
        top = random.randint(0, h - self.patch) if self.training else (h - self.patch) // 2
        left = random.randint(0, w - self.patch) if self.training else (w - self.patch) // 2
        x = x[None, top:top+self.patch, left:left+self.patch]
        y = y[:, top:top+self.patch, left:left+self.patch]
        if self.training:
            for axis in (1, 2):
                if random.random() < .5:
                    x, y = np.flip(x, axis), np.flip(y, axis)
        return (torch.from_numpy(x.copy()), torch.from_numpy(y.copy()),
                torch.from_numpy(mask.copy()))


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.e1, self.e2 = block(1, width), block(width, width*2)
        self.mid = block(width*2, width*4)
        self.d2, self.d1 = block(width*6, width*2), block(width*3, width)
        self.head = nn.Conv2d(width, 4, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.mid(F.avg_pool2d(b, 2))
        c = self.d2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='nearest'), b], 1))
        c = self.d1(torch.cat([F.interpolate(c, size=a.shape[-2:], mode='nearest'), a], 1))
        return torch.sigmoid(self.head(c))


def masked_mae(pred, target, mask):
    pixels = target.shape[-2] * target.shape[-1]
    return ((pred - target).abs() * mask).sum() / (mask.sum() * pixels).clamp_min(1)


def predict_tiled(model, image, device, tile=128):
    """Overlapping tiles bound memory; normalize once before calling."""
    h, w = image.shape
    padded = np.pad(image, ((0, max(0, tile-h)), (0, max(0, tile-w))), mode='edge')
    ph, pw = padded.shape
    def starts(length):
        return sorted(set([*range(0, length-tile+1, tile//2), length-tile]))
    output = np.zeros((4, ph, pw), np.float32)
    counts = np.zeros((ph, pw), np.float32)
    model.eval()
    with torch.no_grad():
        for top in starts(ph):
            for left in starts(pw):
                x = torch.from_numpy(padded[None, None, top:top+tile, left:left+tile].copy()).to(device)
                pred = model(x)[0].cpu().numpy()
                output[:, top:top+tile, left:left+tile] += pred
                counts[top:top+tile, left:left+tile] += 1
    return (output / counts[None])[:, :h, :w]


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if ckpt['channels'] != CHANNELS:
        raise ValueError('Checkpoint channel order differs from this project.')
    model = TinyUNet(ckpt['width']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt


def train(args):
    seed_all(args.seed)
    if args.patch < 16 or args.patch % 4:
        raise ValueError('--patch must be >=16 and divisible by four.')
    if args.epochs < 1 or args.batch_size < 1 or args.width < 1:
        raise ValueError('epochs, batch size and width must be positive.')
    rows = read_manifest(args.manifest)
    out = Path(args.out)
    if (out / 'best.pt').exists():
        raise ValueError('Output already contains best.pt; choose a fresh --out directory.')
    out.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    model = TinyUNet(args.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    datasets = {s: Patches([r for r in rows if r['split'] == s], args.patch, s == 'train')
                for s in ('train', 'val')}
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s == 'train', num_workers=0)
               for s, ds in datasets.items()}
    config = {**vars(args), 'device_used': str(device), 'channels': CHANNELS,
              'parameters': sum(p.numel() for p in model.parameters()),
              'normalization': 'per-image 1st/99.5th percentile, clipped to [0,1]',
              'validation': 'fixed center crops; learning diagnostic, not official challenge scoring'}
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'Device: {device}; parameters: {config["parameters"]:,}', flush=True)
    best, history = float('inf'), []
    start = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        scores = {}
        for split, loader in loaders.items():
            model.train(split == 'train')
            error, weight = 0., 0.
            with torch.set_grad_enabled(split == 'train'):
                for x, y, mask in loader:
                    x, y, mask = x.to(device), y.to(device), mask.to(device)
                    pred = model(x)
                    loss = masked_mae(pred, y, mask)
                    if split == 'train':
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    labeled = float(mask.sum().item())
                    error += loss.item() * labeled
                    weight += labeled
            scores[split] = error / weight
        history.append({'epoch': epoch, **scores, 'elapsed_seconds': time.perf_counter()-start})
        print(f'Epoch {epoch}: train MAE={scores["train"]:.4f}; val MAE={scores["val"]:.4f}', flush=True)
        if scores['val'] < best:
            best = scores['val']
            torch.save({'state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'width': args.width, 'channels': CHANNELS, 'epoch': epoch,
                        'val_mae': best, 'demo': args.demo}, out / 'best.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=2))
    evaluate(args.manifest, out / 'best.pt', out, device)


def evaluate(manifest, checkpoint, out, device):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.metrics import structural_similarity
    rows = [r for r in read_manifest(manifest) if r['split'] == 'val']
    model, ckpt = load_model(checkpoint, device)
    results = []
    shown = None
    for row in rows:
        x = read_image(row['input'])
        pred = predict_tiled(model, x, device)
        for i, channel in enumerate(CHANNELS):
            if not row[channel]:
                continue
            target = read_image(row[channel])
            p = pred[i]
            std_ok = float(p.std()) > 1e-8 and float(target.std()) > 1e-8
            results.append({'sample_id': row['sample_id'], 'channel': channel,
                            'mae': float(np.abs(p-target).mean()),
                            'zero_baseline_mae': float(np.abs(target).mean()),
                            'ssim': float(structural_similarity(target, p, data_range=1.0)),
                            'pcc': float(np.corrcoef(p.ravel(), target.ravel())[0, 1]) if std_ok else None})
        if shown is None:
            shown = row, x, pred
    out = Path(out)
    (out / 'validation_metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    row, x, pred = shown
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    for i, channel in enumerate(CHANNELS):
        axes[0, i].imshow(x, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title('Input' if i == 0 else '')
        if row[channel]:
            axes[1, i].imshow(read_image(row[channel]), cmap='magma', vmin=0, vmax=1)
        axes[1, i].set_title(f'Target: {channel}')
        axes[2, i].imshow(pred[i], cmap='magma', vmin=0, vmax=1)
        axes[2, i].set_title('Prediction')
    for ax in axes.flat:
        ax.axis('off')
    label = 'SYNTHETIC PRACTICE DATA — not challenge data' if ckpt['demo'] else 'Local validation — not official challenge scoring'
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out / 'prediction.png', dpi=130)
    plt.close(fig)
    history_path = out / 'history.json'
    if history_path.exists():
        history = json.loads(history_path.read_text())
        fig, ax = plt.subplots(figsize=(7, 4))
        for s in ('train', 'val'):
            ax.plot([r['epoch'] for r in history], [r[s] for r in history], marker='o', label=s)
        ax.set(xlabel='Epoch (one pass through training images)', ylabel='Normalized mean absolute error', title=label)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'learning-curve.png', dpi=130)
        plt.close(fig)
    print(f'Saved prediction.png and validation_metrics.json in {out}', flush=True)


def make_demo(args):
    """Simple artificial shapes; these do not model microscopy biology."""
    out = Path(args.out)
    if (out / 'manifest.csv').exists():
        raise ValueError('Demo manifest already exists; choose a fresh directory.')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:128, :128]
    fields = ['sample_id', 'group_id', 'split', 'input', *CHANNELS]
    rows = []
    for i in range(40):
        base = np.zeros((128, 128), np.float32)
        for _ in range(int(rng.integers(4, 9))):
            cy, cx = rng.uniform(12, 116, 2)
            radius = rng.uniform(4, 10)
            base += np.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*radius**2)).astype(np.float32)
        base = np.clip(base, 0, 1)
        targets = [base**2, base, np.sqrt(base), np.clip(base*1.5, 0, 1)]
        image = np.clip(base + rng.normal(0, .05, base.shape), 0, 1).astype(np.float32)
        row = {'sample_id': f'demo-{i:03}', 'group_id': f'demo-{i:03}',
               'split': 'train' if i < 32 else 'val'}
        for key, arr in zip(['input', *CHANNELS], [image, *targets]):
            name = f'{i:03}-{key}.tif'
            tifffile.imwrite(out / name, arr.astype(np.float32))
            row[key] = name
        rows.append(row)
    with (out / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / 'SYNTHETIC_DATA.txt').write_text('Artificial shapes for software and learning only. Not challenge data. Channel names are placeholders.\n')
    print(f'Created 32 train and 8 held-out synthetic images: {out / "manifest.csv"}')


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('make-demo')
    demo.add_argument('--out', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('--manifest', required=True)
    tr.add_argument('--out', required=True)
    tr.add_argument('--epochs', type=int, default=10)
    tr.add_argument('--patch', type=int, default=128)
    tr.add_argument('--batch-size', type=int, default=2)
    tr.add_argument('--width', type=int, default=16)
    tr.add_argument('--seed', type=int, default=2026)
    tr.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    tr.add_argument('--demo', action='store_true', help='Label all artifacts as synthetic practice.')
    pred = sub.add_parser('predict')
    pred.add_argument('--checkpoint', required=True)
    pred.add_argument('--input', required=True)
    pred.add_argument('--out', required=True)
    pred.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    inspect = sub.add_parser('inspect')
    inspect.add_argument('paths', nargs='+')
    args = parser.parse_args()
    if args.command == 'make-demo':
        make_demo(args)
    elif args.command == 'train':
        train(args)
    elif args.command == 'inspect':
        for path in args.paths:
            with tifffile.TiffFile(path) as f:
                print(json.dumps({'file':path, 'series':[{'shape':s.shape, 'axes':s.axes, 'dtype':str(s.dtype)} for s in f.series]}))
    else:
        device = device_for(args.device)
        model, _ = load_model(args.checkpoint, device)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        image = predict_tiled(model, read_image(args.input), device)
        tifffile.imwrite(output, image, ome=True, photometric='minisblack',
                         metadata={'axes':'CYX', 'Channel':{'Name':CHANNELS}})
        print(f'Saved {image.shape} float32 OME-TIFF to {output}. Local format; official adapter pending.')


if __name__ == '__main__':
    main()

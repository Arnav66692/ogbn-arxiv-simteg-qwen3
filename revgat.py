"""Plain PyTorch port of the SimTeG "RevGAT" head for ogbn-arxiv, with no DGL dependency.

Ported from github.com/vermouthdky/SimTeG src/misc/revgat (main.py, model_rev.py) at the settings in
scripts/ogbn-arxiv-tape/revgat/main.sh. With n_layers=2 that model has no reversible block: it is a
two-layer GAT with source-only attention, symmetric normalisation, edge drop, linear residuals and
label reuse. Only that two-layer case is ported.

Usage: revgat.py DATA_DIR OUT_DIR --view simteg/ogbn-arxiv/e5-large | gpt | FILE.pt [--seeds 0 1 ...]
"""
import argparse
import csv
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from ogb.nodeproppred import Evaluator, NodePropPredDataset
from torch import Tensor, nn

GPT_PREDS_URL = "https://raw.githubusercontent.com/vermouthdky/SimTeG/641dc260bd069678c76049534db71b0f3f5ac111/src/misc/gpt_preds/ogbn-arxiv.csv"
SIMTEG_REVISION = "8a82f0b45528a824972bce838577abf1f0175e2b"
EPSILON = 1 - math.log(2)
WARMUP_EPOCHS = 50


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def read_csv(path: Path) -> Tensor:
    return torch.from_numpy(pd.read_csv(path, header=None).to_numpy().copy())


class Graph:
    """Bidirected simple graph with one self loop per node, as SimTeG's preprocess builds it."""

    def __init__(self, root: Path, device: torch.device) -> None:
        if not (root / "raw/edge.csv.gz").exists():
            NodePropPredDataset("ogbn-arxiv", root=str(root.parent))
        self.y = read_csv(root / "raw/node-label.csv.gz").long().squeeze(1)
        self.n = self.y.shape[0]
        edges = read_csv(root / "raw/edge.csv.gz").long()
        src = torch.cat([edges[:, 0], edges[:, 1]])
        dst = torch.cat([edges[:, 1], edges[:, 0]])
        pairs = torch.unique(src[src != dst] * self.n + dst[src != dst])
        loops = torch.arange(self.n)
        dst = torch.cat([pairs % self.n, loops])
        self.src = torch.cat([pairs // self.n, loops]).to(device)
        self.dst = dst.to(device)
        self.deg_sqrt = torch.bincount(dst, minlength=self.n).float().sqrt().view(-1, 1, 1).to(device)
        self.split = {k: read_csv(root / f"split/time/{k}.csv.gz").long().squeeze(1) for k in ("train", "valid", "test")}


def load_view(spec: str, data_dir: Path) -> Tensor:
    if spec == "gpt":
        path = data_dir / "gpt_preds/ogbn-arxiv.csv"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GPT_PREDS_URL, path)
        with open(path) as handle:
            rows = [[int(v) for v in row] for row in csv.reader(handle)]
        ranked = torch.zeros(len(rows), 5)
        for i, row in enumerate(rows):
            ranked[i, : len(row[:5])] = torch.tensor(row[:5]).float() + 1
        return ranked
    path = Path(spec)
    if spec.startswith("simteg/"):
        name = f"{spec.removeprefix('simteg/')}/main/cached_embs/x_embs.pt"
        path = data_dir / "simteg" / name
        if not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download("vermouthdky/SimTeG", name, repo_type="dataset", revision=SIMTEG_REVISION, local_dir=str(data_dir / "simteg"), token=False)
    return torch.load(path, map_location="cpu", weights_only=True).float()


class WeightedSum(torch.autograd.Function):
    """Sum of weight * h[src] into dst, keeping no edge-by-feature tensor for the backward pass."""

    @staticmethod
    def forward(ctx, h: Tensor, weight: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        ctx.save_for_backward(h, weight, src, dst)
        return torch.zeros_like(h).index_add_(0, dst, h[src].mul_(weight.unsqueeze(-1)))

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None, None]:
        h, weight, src, dst = ctx.saved_tensors
        edge_grad = grad[dst]
        grad_weight = (edge_grad * h[src]).sum(-1)
        return torch.zeros_like(h).index_add_(0, src, edge_grad.mul_(weight.unsqueeze(-1))), grad_weight, None, None


class GATConv(nn.Module):
    def __init__(self, in_feats: int, out_feats: int, heads: int, edge_drop: float) -> None:
        super().__init__()
        self.heads, self.out_feats, self.edge_drop = heads, out_feats, edge_drop
        self.fc = nn.Linear(in_feats, out_feats * heads, bias=False)
        self.attn_l = nn.Parameter(torch.empty(1, heads, out_feats))
        self.res_fc = nn.Linear(in_feats, out_feats * heads, bias=False)
        gain = nn.init.calculate_gain("relu")
        for weight in (self.fc.weight, self.attn_l, self.res_fc.weight):
            nn.init.xavier_normal_(weight, gain=gain)

    def forward(self, graph: Graph, feat: Tensor) -> Tensor:
        h = self.fc(feat).view(-1, self.heads, self.out_feats) / graph.deg_sqrt
        logits = F.leaky_relu((h * self.attn_l).sum(-1), 0.2)
        src, dst = graph.src, graph.dst
        if self.training and self.edge_drop > 0:
            keep = torch.randperm(src.shape[0], device=src.device)[int(src.shape[0] * self.edge_drop):]
            src, dst = src[keep], dst[keep]
        edge_logits = logits[src]
        index = dst.unsqueeze(-1).expand_as(edge_logits)
        top = torch.zeros_like(logits).scatter_reduce_(0, index, edge_logits.detach(), "amax", include_self=False)
        weight = torch.exp(edge_logits - top[dst])
        # At least 1 for any node with an edge. A clamp at 1 itself would zero the gradient of single-edge nodes.
        denom = torch.zeros_like(logits).index_add_(0, dst, weight).clamp(min=0.5).unsqueeze(-1)
        return WeightedSum.apply(h, weight, src, dst) / denom * graph.deg_sqrt + self.res_fc(feat).view(-1, self.heads, self.out_feats)


class RevGAT(nn.Module):
    def __init__(self, in_feats: int, n_classes: int, args: argparse.Namespace, ranked_input: bool) -> None:
        super().__init__()
        if ranked_input:
            self.encoder = nn.Embedding(n_classes + 1, args.hidden)
        self.input_norm = nn.BatchNorm1d(in_feats)
        self.input_drop = nn.Dropout(args.input_drop)
        self.conv_in = GATConv(in_feats, args.hidden, args.heads, args.edge_drop)
        self.norm = nn.BatchNorm1d(args.heads * args.hidden)
        self.dropout = nn.Dropout(args.dropout)
        self.conv_out = GATConv(args.heads * args.hidden, n_classes, 1, args.edge_drop)
        self.bias_last = nn.Parameter(torch.zeros(n_classes))

    def forward(self, graph: Graph, feat: Tensor) -> Tensor:
        if hasattr(self, "encoder"):
            feat = torch.cat([self.encoder(feat[:, :5].long()).flatten(1), feat[:, 5:]], dim=1)
        x = self.conv_in(graph, self.input_drop(self.input_norm(feat))).flatten(1)
        x = self.conv_out(graph, self.dropout(F.relu(self.norm(x))))
        return x.mean(1) + self.bias_last


def loss_fn(logits: Tensor, labels: Tensor, label_smoothing: float) -> Tensor:
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=label_smoothing)
    return (torch.log(EPSILON + ce) - math.log(EPSILON)).mean()


def with_labels(feat: Tensor, labels: Tensor, idx: Tensor, n_classes: int) -> Tensor:
    onehot = torch.zeros(feat.shape[0], n_classes, device=feat.device)
    onehot[idx, labels[idx]] = 1
    return torch.cat([feat, onehot], dim=-1)


def reuse_labels(model: RevGAT, graph: Graph, feat: Tensor, unlabeled: Tensor, iters: int, n_classes: int) -> Tensor:
    """Label reuse: feed predictions for unlabeled nodes back in. Only the last pass keeps gradients."""
    with torch.no_grad():
        pred = model(graph, feat)
        for _ in range(iters - 1):
            feat[unlabeled, -n_classes:] = pred[unlabeled].softmax(-1)
            pred = model(graph, feat)
        feat[unlabeled, -n_classes:] = pred[unlabeled].softmax(-1)
    return model(graph, feat)


def run_seed(seed: int, x: Tensor, graph: Graph, args: argparse.Namespace, device: torch.device) -> tuple[dict, Tensor]:
    torch.manual_seed(seed)
    evaluator = Evaluator("ogbn-arxiv")
    n_classes = int(graph.y.max()) + 1
    ranked_input = args.view == "gpt"
    in_feats = (args.hidden * 5 if ranked_input else x.shape[1]) + n_classes
    model = RevGAT(in_feats, n_classes, args, ranked_input).to(device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    y = graph.y.to(device)
    train, valid, test = (graph.split[k].to(device) for k in ("train", "valid", "test"))
    held_out = torch.cat([valid, test])

    def score(pred: Tensor, idx: Tensor) -> float:
        return evaluator.eval({"y_true": y[idx].unsqueeze(1).cpu(), "y_pred": pred[idx].argmax(-1, keepdim=True).cpu()})["acc"]

    best = {"valid": -1.0}
    best_logits = torch.empty(0)
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, epoch / WARMUP_EPOCHS)
        model.train()
        shown = torch.rand(train.shape[0], device="cpu") < args.mask_rate
        shown = shown.to(device)
        target = train[~shown]
        feat = with_labels(x, y, train[shown], n_classes)
        optimizer.zero_grad()
        pred = reuse_labels(model, graph, feat, torch.cat([target, held_out]), args.label_iters, n_classes)
        loss_fn(pred[target], y[target], args.label_smoothing).backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = reuse_labels(model, graph, with_labels(x, y, train, n_classes), held_out, args.label_iters, n_classes)
        valid_acc = score(pred, valid)
        if valid_acc > best["valid"]:
            best = {"valid": valid_acc, "test": score(pred, test), "epoch": epoch}
            best_logits = pred.float().cpu()
    row = {"seed": seed, **best, "seconds": time.time() - started,
           "params": sum(p.numel() for p in model.parameters())}
    if device.type == "cuda":
        row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return row, best_logits


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--view", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.58)
    p.add_argument("--input-drop", type=float, default=0.37)
    p.add_argument("--edge-drop", type=float, default=0.46)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--label-iters", type=int, default=2)
    p.add_argument("--mask-rate", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.002)
    args = p.parse_args(argv)

    device = pick_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    graph = Graph(args.data_dir / "ogb/ogbn_arxiv", device)
    x = load_view(args.view, args.data_dir)
    config = {k: str(v) for k, v in vars(args).items() if k not in ("data_dir", "out_dir", "seeds")}
    config["device"] = str(device)
    config["view_sha256"] = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    config["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    x = x.to(device)
    for seed in args.seeds:
        row_path = args.out_dir / f"seed{seed}.json"
        if row_path.exists():
            found = json.loads(row_path.read_text())["config"]
            if found != config:
                changed = sorted(k for k in config if found.get(k) != config[k])
                raise SystemExit(f"{row_path} was made with different {changed}. Use a new OUT_DIR for this configuration.")
            continue
        row, logits = run_seed(seed, x, graph, args, device)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        torch.save(logits, args.out_dir / f"logits_seed{seed}.pt")
        row_path.write_text(json.dumps({**row, "config": config}))

    rows = [json.loads((args.out_dir / f"seed{seed}.json").read_text()) for seed in args.seeds]
    summary = {"view": args.view, "config": config, "runs": [{k: v for k, v in r.items() if k != "config"} for r in rows]}
    for key in ("valid", "test"):
        values = torch.tensor([r[key] for r in rows])
        summary[f"{key}_mean"] = values.mean().item()
        summary[f"{key}_std"] = values.std().item() if len(rows) > 1 else 0.0
    (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"{args.view}: valid {summary['valid_mean']:.4f} ± {summary['valid_std']:.4f}, "
          f"test {summary['test_mean']:.4f} ± {summary['test_std']:.4f}, {len(rows)} seeds")


if __name__ == "__main__":
    main()

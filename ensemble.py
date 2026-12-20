"""Seed-paired softmax ensemble over revgat.py output folders, with an integrity check of every run.

Usage: ensemble.py DATA_DIR OUT_JSON --seeds 0 1 ... --runs DIR[:WEIGHT] DIR[:WEIGHT] ...
For each seed, class probabilities from every DIR are averaged with the given weights (default 1) and
scored with the OGB evaluator. Before that, each run's saved logits are rescored and must reproduce the
valid and test accuracy stored beside them, and all seeds of one DIR must share one configuration.
With --code FILE, every run must also have been made by exactly that file.
A DIR may also be a finetune.py logits.pt. It has no graph seeds, so the same probabilities join every seed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from ogb.nodeproppred import Evaluator


def read_ids(path: Path) -> torch.Tensor:
    return torch.from_numpy(pd.read_csv(path, header=None).to_numpy().copy()).long()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", type=Path)
    p.add_argument("out_json", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--code", type=Path, help="refuse runs whose recorded code hash is not this file's")
    args = p.parse_args()

    root = args.data_dir / "ogb/ogbn_arxiv"
    y = read_ids(root / "raw/node-label.csv.gz")
    split = {k: read_ids(root / f"split/time/{k}.csv.gz").squeeze(1) for k in ("valid", "test")}
    evaluator = Evaluator("ogbn-arxiv")

    def score(scores: torch.Tensor, part: str) -> float:
        idx = split[part]
        return evaluator.eval({"y_true": y[idx], "y_pred": scores[idx].argmax(-1, keepdim=True)})["acc"]

    members = [(Path(d), float(w or 1)) for d, _, w in (spec.partition(":") for spec in args.runs)]
    code = hashlib.sha256(args.code.read_bytes()).hexdigest() if args.code else None
    configs = {}
    fixed = {}
    for path in (d for d, _ in members if d.suffix == ".pt"):
        made = json.loads((path.parent / "results.json").read_text())
        logits = torch.load(path, map_location="cpu", weights_only=True)
        for part in ("valid", "test"):
            if abs(score(logits, part) - made["accuracy"][part]) > 1e-6:
                raise SystemExit(f"{path} scores {score(logits, part)} on {part}, results.json says {made['accuracy'][part]}")
        configs[str(path)] = made["config"]
        fixed[path] = logits.double().softmax(-1)
    rows = []
    for seed in args.seeds:
        mixed = torch.zeros(y.shape[0], int(y.max()) + 1, dtype=torch.float64)
        for folder, weight in members:
            if folder.suffix == ".pt":
                mixed += weight * fixed[folder]
                continue
            run = json.loads((folder / f"seed{seed}.json").read_text())
            if configs.setdefault(str(folder), run["config"]) != run["config"]:
                raise SystemExit(f"{folder}: seed {seed} was made with a different configuration than the first seed")
            if code and run["config"]["code_sha256"] != code:
                raise SystemExit(f"{folder}: seed {seed} was made by a different version of {args.code}, rerun that view")
            logits = torch.load(folder / f"logits_seed{seed}.pt", map_location="cpu", weights_only=True)
            for part in ("valid", "test"):
                if abs(score(logits, part) - run[part]) > 1e-9:
                    raise SystemExit(f"{folder}: seed {seed} saved logits score {score(logits, part)} on {part}, file says {run[part]}")
            mixed += weight * logits.double().softmax(-1)
        rows.append({"seed": seed, "valid": score(mixed, "valid"), "test": score(mixed, "test")})

    result = {"members": [{"dir": str(d), "weight": w, "config": configs[str(d)]} for d, w in members], "runs": rows}
    for part in ("valid", "test"):
        values = torch.tensor([r[part] for r in rows], dtype=torch.float64)
        result[f"{part}_mean"] = values.mean().item()
        result[f"{part}_std"] = values.std().item() if len(rows) > 1 else None
    args.out_json.write_text(json.dumps(result, indent=2))
    print(f"valid {result['valid_mean']:.4f} test {result['test_mean']:.4f} over {len(rows)} seeds, {len(members)} members")
    print(f"ensemble verified: {len(rows) * (len(members) - len(fixed)) + len(fixed)} runs rescored")


if __name__ == "__main__":
    main()

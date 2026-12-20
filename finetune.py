"""LoRA-tune a Qwen3 embedder to classify ogbn-arxiv papers on train labels, then embed every node.

Usage: finetune.py DATA_DIR MODEL_ID OUT_DIR [--epochs 2 --lr 2e-4 --rank 16 --batch 32 --seed 0] [--limit N]
Writes x_embs.pt (unit-norm features), logits.pt (the classifier's own outputs) and results.json.
The last step is always used, so validation labels only score the result. Reruns resume.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import model_info
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parent))
from embed import CHUNK, INSTRUCTION, load_texts, pick_devices

N_CLASSES = 40
MPS_MEMORY_FRACTION = 0.5
WARMUP = 0.05
LENGTH_POOL = 50
PAD_MULTIPLE = 64


def make_batches(train: np.ndarray, lengths: np.ndarray, batch: int, epochs: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(epochs):
        order = rng.permutation(train)
        epoch = []
        for i in range(0, len(order), batch * LENGTH_POOL):
            pool = order[i : i + batch * LENGTH_POOL]
            pool = pool[np.argsort(lengths[pool], kind="stable")]
            epoch += [pool[j : j + batch] for j in range(0, len(pool), batch)]
        batches += [epoch[k] for k in rng.permutation(len(epoch))]
    return batches


class Tuned(nn.Module):
    def __init__(self, model_id: str, revision: str, rank: int) -> None:
        super().__init__()
        base = AutoModel.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, token=False)
        config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.encoder = get_peft_model(base, config)
        self.head = nn.Linear(base.config.hidden_size, N_CLASSES)

    def forward(self, enc: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        with torch.autocast(enc["input_ids"].device.type, dtype=torch.bfloat16):
            hidden = self.encoder(**enc).last_hidden_state[:, -1]
        hidden = hidden.float()
        return hidden, self.head(hidden)

    def tuned_state(self) -> dict:
        return {"lora": get_peft_model_state_dict(self.encoder), "head": self.head.state_dict()}

    def load_tuned(self, state: dict) -> None:
        set_peft_model_state_dict(self.encoder, state["lora"])
        self.head.load_state_dict(state["head"])


def train_model(model: Tuned, encode, y: Tensor, batches: list[np.ndarray], args: argparse.Namespace, device: torch.device) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(WARMUP * len(batches)))
    path, first = args.out_dir / "train_state.pt", 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_tuned(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["step"]
        print(f"resuming after step {first}", flush=True)
    model.train()
    started, recent = time.time(), []
    for step in range(first, len(batches)):
        progress = (step - warmup) / max(1, len(batches) - warmup)
        scale = (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        idx = batches[step]
        total = torch.zeros((), device=device)
        for i in range(0, len(idx), args.micro):
            part = idx[i : i + args.micro]
            loss = F.cross_entropy(model(encode(part))[1], y[part].to(device)) * len(part) / len(idx)
            loss.backward()
            total += loss.detach()
        norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad()
        recent.append(total)
        done = step + 1
        if done % args.save_every == 0 or done == len(batches):
            tmp = path.with_suffix(".tmp")
            torch.save({"model": model.tuned_state(), "optimizer": optimizer.state_dict(), "step": done}, tmp)
            tmp.rename(path)
            print(f"step {done}/{len(batches)} loss {torch.stack(recent).mean():.4f} grad {norm:.2f} "
                  f"{(time.time() - started) / (done - first):.3f} s/step", flush=True)
            recent = []


@torch.no_grad()
def embed_all(model: Tuned, encode, lengths: np.ndarray, out_dir: Path, batch: int) -> tuple[Tensor, Tensor]:
    model.eval()
    parts = []
    for start in range(0, len(lengths), CHUNK):
        path = out_dir / f"part_{start:07d}.pt"
        if not path.exists():
            rows = np.arange(start, min(start + CHUNK, len(lengths)))
            rows = rows[np.argsort(lengths[rows], kind="stable")]
            out = [model(encode(rows[i : i + batch])) for i in range(0, len(rows), batch)]
            back = torch.from_numpy(np.argsort(rows))
            x = F.normalize(torch.cat([h for h, _ in out]), dim=-1).cpu()[back]
            logits = torch.cat([z for _, z in out]).cpu()[back]
            tmp = path.with_suffix(".tmp")
            torch.save({"x": x, "logits": logits}, tmp)
            tmp.rename(path)
            print(f"embedded through {start + len(rows)}", flush=True)
        parts.append(torch.load(path, weights_only=True))
    return torch.cat([p["x"] for p in parts]), torch.cat([p["logits"] for p in parts])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", type=Path)
    p.add_argument("model_id")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=8, help="papers per backward pass, gradients are summed over --batch")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="use only the first N papers, for tests")
    p.add_argument("--device", default="")
    args = p.parse_args(argv)

    texts = load_texts(args.data_dir)
    raw = args.data_dir / "ogb/ogbn_arxiv"
    y = torch.from_numpy(pd.read_csv(raw / "raw/node-label.csv.gz", header=None).to_numpy().copy()).view(-1)
    split = {k: pd.read_csv(raw / f"split/time/{k}.csv.gz", header=None).to_numpy().ravel() for k in ("train", "valid", "test")}
    if args.limit:
        texts = texts[: args.limit]
        split = {k: v[v < args.limit] for k, v in split.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    revision = model_info(args.model_id, token=False).sha
    device = torch.device(args.device) if args.device else pick_devices()[0]
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)
    here = Path(__file__).resolve()
    config = {**{k: str(v) for k, v in vars(args).items() if k not in ("data_dir", "out_dir")}, "device": str(device),
              "revision": revision, "instruction": INSTRUCTION,
              "texts_sha256": hashlib.sha256("\x00".join(texts).encode()).hexdigest(),
              "code_sha256": hashlib.sha256(here.read_bytes() + here.with_name("embed.py").read_bytes()).hexdigest()}
    config_path = args.out_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit(f"{config_path} describes a different run. Use a new OUT_DIR.")
    config_path.write_text(json.dumps(config, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision, padding_side="left", token=False)
    ids = tokenizer(texts, truncation=True, max_length=args.max_length)["input_ids"]
    lengths = np.array([len(i) for i in ids])

    def encode(rows: np.ndarray) -> dict[str, Tensor]:
        return tokenizer.pad({"input_ids": [ids[i] for i in rows]}, pad_to_multiple_of=PAD_MULTIPLE, return_tensors="pt").to(device)

    torch.manual_seed(args.seed)
    model = Tuned(args.model_id, revision, args.rank).to(device)
    trainable = sum(q.numel() for q in model.parameters() if q.requires_grad)
    print(json.dumps(config), f"{trainable} trainable parameters", flush=True)
    batches = make_batches(split["train"], lengths, args.batch, args.epochs, args.seed)
    train_model(model, encode, y, batches, args, device)
    x, logits = embed_all(model, encode, lengths, args.out_dir, args.batch * 2)

    if x.shape[0] != len(texts) or not x.isfinite().all() or not logits.isfinite().all():
        raise SystemExit(f"bad output: {tuple(x.shape)} for {len(texts)} texts, or non-finite values")
    acc = {k: (logits[v].argmax(-1) == y[v]).float().mean().item() for k, v in split.items() if len(v)}
    torch.save(x, args.out_dir / "x_embs.pt")
    torch.save(logits, args.out_dir / "logits.pt")
    result = {"accuracy": acc, "trainable": trainable, "total_params": sum(q.numel() for q in model.parameters()), "config": config}
    (args.out_dir / "results.json").write_text(json.dumps(result, indent=2))
    print("accuracy", json.dumps(acc), "shape", tuple(x.shape), flush=True)


if __name__ == "__main__":
    main()

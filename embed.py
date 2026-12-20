"""Frozen text embeddings for every ogbn-arxiv node, saved in resumable chunks.

Usage: embed.py DATA_DIR MODEL_ID OUT_DIR [--batch 32] [--max-length 512] [--limit N] [--half]
Uses every CUDA GPU it finds (one model copy each), else MPS, else CPU.
"""
import argparse
import gzip
import hashlib
import json
import queue
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import model_info
from transformers import AutoModel, AutoTokenizer

TEXT_URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"
INSTRUCTION = "Identify the main and secondary category of Arxiv papers based on the titles and abstracts"
CHUNK = 4096


def load_texts(data_dir: Path) -> list[str]:
    path = data_dir / "text/titleabs.tsv.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TEXT_URL, path)
    mapping = data_dir / "ogb/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz"
    if not mapping.exists():
        from ogb.nodeproppred import NodePropPredDataset

        NodePropPredDataset("ogbn-arxiv", root=str(data_dir / "ogb"))
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle]
    text = {int(r[0]): (r[1], r[2]) for r in rows if len(r) == 3 and r[0].isdigit()}
    paper_ids = pd.read_csv(mapping)["paper id"]
    return [f"Instruct: {INSTRUCTION}\nQuery:Title: {text[i][0]}\nAbstract: {text[i][1]}" for i in paper_ids]


def pick_devices() -> list[torch.device]:
    if torch.cuda.is_available():
        return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    return [torch.device("mps" if torch.backends.mps.is_available() else "cpu")]


def embed_chunk(chunk: list[str], model: AutoModel, tokenizer: AutoTokenizer, batch: int, max_length: int) -> np.ndarray:
    order = sorted(range(len(chunk)), key=lambda i: len(chunk[i]))
    out = np.zeros((len(chunk), model.config.hidden_size), dtype=np.float32)
    for b in range(0, len(order), batch):
        idx = order[b : b + batch]
        enc = tokenizer([chunk[i] for i in idx], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(model.device)
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state[:, -1].float()
        out[idx] = F.normalize(hidden, dim=-1).cpu().numpy()
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", type=Path)
    p.add_argument("model_id")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--half", action="store_true", help="store x_embs.pt as float16")
    args = p.parse_args(argv)

    texts = load_texts(args.data_dir)
    if args.limit:
        texts = texts[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    revision = model_info(args.model_id, token=False).sha
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision, padding_side="left", token=False)
    models = [AutoModel.from_pretrained(args.model_id, revision=revision, dtype=torch.float16, token=False).to(d).eval()
              for d in pick_devices()]

    meta = {"model_id": args.model_id, "revision": revision, "max_length": args.max_length,
            "instruction": INSTRUCTION, "texts": len(texts),
            "texts_sha256": hashlib.sha256("\x00".join(texts).encode()).hexdigest()}
    meta_path = args.out_dir / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"{meta_path} describes a different model, revision, text set or length. Use a new OUT_DIR.")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), [str(m.device) for m in models], models[0].dtype, flush=True)

    todo: queue.Queue[int] = queue.Queue()
    for start in range(0, len(texts), CHUNK):
        if not (args.out_dir / f"part_{start:07d}.npy").exists():
            todo.put(start)
    started = time.time()
    pending = todo.qsize()

    def work(model: AutoModel) -> None:
        while True:
            try:
                start = todo.get_nowait()
            except queue.Empty:
                return
            part = args.out_dir / f"part_{start:07d}.npy"
            tmp = part.with_suffix(".tmp.npy")
            np.save(tmp, embed_chunk(texts[start : start + CHUNK], model, tokenizer, args.batch, args.max_length))
            tmp.rename(part)
            print(f"chunk {start} done on {model.device}, {todo.qsize()} of {pending} not started, {time.time() - started:.0f} s", flush=True)

    with ThreadPoolExecutor(len(models)) as pool:
        for job in [pool.submit(work, m) for m in models]:
            job.result()
    if pending:
        print(f"embedded {pending} chunks in {time.time() - started:.0f} s on {len(models)} device(s)", flush=True)
    for i in range(torch.cuda.device_count()):
        print(f"cuda:{i} peak {torch.cuda.max_memory_allocated(i) / 2**30:.2f} GB", flush=True)

    parts = sorted(args.out_dir.glob("part_*.npy"))
    x = torch.from_numpy(np.concatenate([np.load(f) for f in parts]))
    if x.shape[0] != len(texts):
        raise SystemExit(f"{x.shape[0]} rows embedded, {len(texts)} texts expected")
    norms = x.norm(dim=-1)
    print(f"shape {tuple(x.shape)}, NaN {int(x.isnan().sum())}, norm min {norms.min():.4f} max {norms.max():.4f}", flush=True)
    if not args.limit:
        torch.save(x.half() if args.half else x, args.out_dir / "x_embs.pt")
        print("saved", args.out_dir / "x_embs.pt")


if __name__ == "__main__":
    main()

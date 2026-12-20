"""Build the final entry: try each new member in a fixed order, keep it only if it clears its validation bar."""
import hashlib
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

SEEDS = [str(s) for s in range(10)]
members = ["runs/final/e5:2", "runs/final/roberta:2", "runs/final/tape-e5", "runs/final/tape-roberta", "runs/final/gpt"]
CANDIDATES = [("runs/final/qwen3-4b", 0.15), ("runs/final/qwen3-0.6b-lora", 0.10), ("data/qwen3-0.6b-lora/logits.pt", 0.10)]


def score(runs: list[str], out: str) -> dict:
    subprocess.run([sys.executable, "-I", "ensemble.py", "data", out, "--seeds", *SEEDS, "--code", "revgat.py", "--runs", *runs],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


decisions = []
best = score(members, "runs/final/base.json")
print(f"five SimTeG views: validation {best['valid_mean']:.4f}")
for step, (candidate, bar) in enumerate(CANDIDATES, 1):
    tried = score(members + [candidate], f"runs/final/try{step}.json")
    gains = [100 * (b["valid"] - a["valid"]) for a, b in zip(best["runs"], tried["runs"])]
    keep = st.mean(gains) >= bar
    print(f"{candidate}: validation gain {st.mean(gains):+.4f} ± {st.stdev(gains):.4f}, bar +{bar:.2f}, {'KEEP' if keep else 'DROP'}")
    decisions.append({"dir": candidate, "view": tried["members"][-1]["config"].get("view"),
                      "gain_mean": st.mean(gains), "gain_std": st.stdev(gains), "bar": bar, "kept": keep})
    if keep:
        members.append(candidate)
        best = tried
final = score(members, "runs/final/ensemble.json")
digest = hashlib.sha256(Path("runs/final/ensemble.json").read_bytes()).hexdigest()
Path("runs/final/decide.json").write_text(json.dumps({"ensemble": "runs/final/ensemble.json", "ensemble_sha256": digest, "decisions": decisions}, indent=2))
print(f"FINAL {len(members)} members: validation {final['valid_mean']:.4f} ± {final['valid_std']:.4f}, "
      f"test {final['test_mean']:.4f} ± {final['test_std']:.4f}")

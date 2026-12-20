# SimTeG+TAPE+Qwen3+RevGAT on ogbn-arxiv

Code for an entry on the OGB `ogbn-arxiv` leaderboard. The method, results, limits and credits are in [REPORT.md](REPORT.md).

## Reproduce

Python 3.12, on Linux with an NVIDIA GPU or on an Apple silicon Mac with macOS 14 or later.

```bash
pip install -r requirements.txt
bash run.sh
```

`run.sh` holds the exact command for every step and picks up where it left off if it is stopped. It tests the gradients, makes the two Qwen3 feature files, trains the seven graph views for seeds 0 to 9, then picks the members and scores the ensemble. The final scores are written to `runs/final/ensemble.json`. The submitted numbers came from running these steps one at a time, on the hardware listed in the report. `run.sh` itself has not been run end to end. The Qwen3-Embedding-4B features were made on Kaggle with its preinstalled torch and transformers, not the versions in `requirements.txt`, so they may differ slightly from a rerun. The feature and output files are too large for this repository and are not published. `results/ensemble.json` holds the per-seed scores of the submitted ensemble, and `results/decide.json` the member decisions.

The dataset, the SimTeG embeddings and the GPT-3.5 predictions download on first use.

## License

MIT, see [LICENSE](LICENSE).

"""Write the Results section of REPORT.md from decide.py's files. Usage: report_results.py DECIDE.json REPORT.md"""
import hashlib
import json
import sys
from pathlib import Path

NAMES = {
    "simteg/ogbn-arxiv/e5-large": "e5-large, title and abstract",
    "simteg/ogbn-arxiv/all-roberta-large-v1": "all-roberta-large-v1, title and abstract",
    "simteg/ogbn-arxiv-tape/e5-large": "e5-large, TAPE explanations",
    "simteg/ogbn-arxiv-tape/all-roberta-large-v1": "all-roberta-large-v1, TAPE explanations",
    "gpt": "GPT-3.5 predictions",
    "data/qwen3-4b/x_embs.pt": "Qwen3-Embedding-4B, frozen",
    "data/qwen3-0.6b-lora/x_embs.pt": "Qwen3-Embedding-0.6B, LoRA-tuned",
}
LOGITS_NAME = "Qwen3-Embedding-0.6B, LoRA-tuned, its own class probabilities, no graph"
BASE = list(zip(NAMES, (2, 2, 1, 1, 1)))
# language model behind each member, counted once per text source, from Hugging Face safetensors metadata
LM_PARAMS = {
    "simteg/ogbn-arxiv/e5-large": ("e5", 335_141_888), "simteg/ogbn-arxiv-tape/e5-large": ("e5 tape", 335_141_888),
    "simteg/ogbn-arxiv/all-roberta-large-v1": ("roberta", 355_359_744),
    "simteg/ogbn-arxiv-tape/all-roberta-large-v1": ("roberta tape", 355_359_744),
    "data/qwen3-4b/x_embs.pt": ("qwen3-4b", 4_021_774_336),
}
START, END = "<!-- results start -->", "<!-- results end -->"

decided, report = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
raw = Path(decided["ensemble"]).read_bytes()
if hashlib.sha256(raw).hexdigest() != decided["ensemble_sha256"]:
    raise SystemExit(f"{decided['ensemble']} is not the file these decisions were made with, rerun decide.py")
ensemble = json.loads(raw)
members = ensemble["members"]
if [(m["config"].get("view"), m["weight"]) for m in members[:5]] != BASE:
    raise SystemExit("the first five members are not the five SimTeG views at weights 2, 2, 1, 1, 1")
if [(m["dir"], m["weight"]) for m in members[5:]] != [(d["dir"], 1) for d in decided["decisions"] if d["kept"]]:
    raise SystemExit("the new members in the ensemble are not the ones that were kept")
seeds = [r["seed"] for r in ensemble["runs"]]


def row(name: str, weight: str, r: dict) -> str:
    return f"| {name} | {weight} | {r['valid_mean']:.4f} ± {r['valid_std']:.4f} | {r['test_mean']:.4f} ± {r['test_std']:.4f} |"


lines = [START, "## Results", "", f"Mean and unbiased standard deviation over {len(seeds)} seeds, {min(seeds)} to {max(seeds)}.", "",
         "| View | Weight | Validation | Test |", "|---|---|---|---|"]
models, heads = {}, 0
for m in members:
    if m["dir"].endswith(".pt"):
        tuned = json.loads((Path(m["dir"]).parent / "results.json").read_text())
        a = tuned["accuracy"]
        models["qwen3-0.6b"] = tuned["total_params"]
        lines.append(f"| {LOGITS_NAME} | {m['weight']:g} | {a['valid']:.4f} | {a['test']:.4f} |")
        continue
    single = json.loads((Path(m["dir"]) / "results.json").read_text())
    if [r["seed"] for r in single["runs"]] != seeds:
        raise SystemExit(f"{m['dir']} does not hold the same seeds as the ensemble")
    if single["config"] != m["config"]:
        raise SystemExit(f"{m['dir']}/results.json was made with a different configuration than the ensemble used")
    view = m["config"]["view"]
    heads += single["runs"][0]["params"]
    if view == "data/qwen3-0.6b-lora/x_embs.pt":
        models["qwen3-0.6b"] = json.loads(Path("data/qwen3-0.6b-lora/results.json").read_text())["total_params"]
    elif view != "gpt":
        name, count = LM_PARAMS[view]
        models[name] = count
    lines.append(row(NAMES[view], f"{m['weight']:g}", single))
lines += [row("**Ensemble**", "", ensemble), "", "New members were tried in this order, each on top of the ones already kept. Gains are validation points over the same seeds.", "",
          "| New member | Gain | Bar | Decision |", "|---|---|---|---|"]
for d in decided["decisions"]:
    name = LOGITS_NAME if d["dir"].endswith(".pt") else NAMES[d["view"]]
    lines.append(f"| {name} | {d['gain_mean']:+.3f} ± {d['gain_std']:.3f} | +{d['bar']:.2f} | {'kept' if d['kept'] else 'left out'} |")
total = sum(models.values()) + heads
lines += ["", f"The kept members add up to {total:,} parameters, {sum(models.values()):,} in language models and {heads:,} in graph models.", "", END]

text = report.read_text()
if START in text:
    text = text[:text.index(START)] + "\n".join(lines) + text[text.index(END) + len(END):]
elif "## Limits\n" in text:
    text = text.replace("## Limits\n", "\n".join(lines) + "\n\n## Limits\n", 1)
else:
    raise SystemExit(f"{report} has no results markers and no Limits heading, nothing written")
report.write_text(text)
print("\n".join(lines))

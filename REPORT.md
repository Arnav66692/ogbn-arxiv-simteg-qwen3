# SimTeG+TAPE+Qwen3+RevGAT on ogbn-arxiv

## Summary

This entry adds two Qwen3 views to the SimTeG+TAPE+RevGAT ensemble, the first-place entry on the board when this work began on December 19, 2026. Each of the seven members is a fixed feature matrix for the 169,343 papers. A two-layer graph attention network is trained on each one for 10 seeds, and their class probabilities are averaged per seed.

The original part is the combination and the two Qwen3 members. The graph model, its settings and the first five views come from earlier work, credited below.

## Members

| Member | Source | Weight |
|---|---|---|
| e5-large on title and abstract | SimTeG, public embeddings | 2 |
| all-roberta-large-v1 on title and abstract | SimTeG, public embeddings | 2 |
| e5-large on TAPE explanations | SimTeG, public embeddings | 1 |
| all-roberta-large-v1 on TAPE explanations | SimTeG, public embeddings | 1 |
| GPT-3.5 ranked predictions | TAPE, through the SimTeG repository | 1 |
| Qwen3-Embedding-4B, frozen, on title and abstract | this work | 1 |
| Qwen3-Embedding-0.6B, LoRA-tuned on train labels, on title and abstract | this work | 1 |

SimTeG fine-tuned its e5 and roberta models on this dataset before making the embeddings, so those four views already carry train labels, and so does the tuned Qwen3 view. We use the published files and did not redo that step.

The first five weights follow SimTeG's README, which passes weights 2, 2, 1, 1, 1 to five files, e5 and roberta on title and abstract, roberta on TAPE, the GPT-3.5 predictions and a fifth file it never defines, and leaves out its e5 on TAPE file. We read the undefined file as e5 on TAPE. New members get weight 1. No weights were searched.

The frozen view is the last-token embedding of "Title, Abstract" behind a one-line arXiv category instruction, 512 tokens at most, scaled to unit length.

The tuned member starts from Qwen3-Embedding-0.6B with LoRA of rank 16 on the attention and feed-forward layers and a linear classifier over 40 classes. It trains on the 90,941 train papers only, for 2 epochs at learning rate 2e-4 with batches of 32. Other settings are alpha 32, dropout 0.05, AdamW with weight decay 0.01, 5 percent warmup then cosine decay, gradient clipping at 1.0 and bfloat16, with each batch summed over passes of 8 papers. The last step is used, so validation labels play no part in choosing it. The learning rate, rank and epoch count are the ones published by github.com/letsolum/ogbn-arxiv-qwen3-gat and were not tuned here. Its features are the last layer at the last token, scaled to unit length, the same pooling as the frozen view. The model is tuned once, with seed 0, so the reported spread covers the graph model and not the language model.

## Graph model

`revgat.py` is a plain PyTorch port of the RevGAT head in SimTeG at the settings of its `ogbn-arxiv-tape` script. With two layers that model has no reversible block. It is a two-layer attention network with source-only attention, symmetric normalization, edge drop, linear residuals, label inputs and two rounds of label reuse. The port removes the DGL dependency, which has no current CUDA build. The attention softmax is computed exactly per node. `test_revgat.py` checks its gradients against finite differences.

Two earlier versions were wrong, and no run in this entry uses them. The first lost precision when attention scores were far apart. The second had zero gradient at nodes left with one edge after edge dropping, which made every view worse. All decisions made on the second version were thrown out and made again on the corrected code, in the same order and against the same bars. Test scores from both versions had been seen by then, so the redo was not blind, but its members, bars and order were fixed before any run on the corrected code. The redo changed two of the three decisions. On the wrong code the tuned graph view was left out, at a gain of 0.074 against its bar of 0.10, and the tuned model's own probabilities were kept, at 0.120. On the corrected code the graph view gained 0.150 and was kept, and the probabilities gained 0.051 and were left out. Both members sit close to their bars.

Training runs for 200 epochs with RMSprop, with the learning rate raised linearly over the first 50. The epoch with the best validation accuracy is kept, and the test score is read at that epoch.

## Protocol

- Official OGB split and evaluator, ogb 1.3.6, seeds 0 to 9 for every view.
- Train labels are the only labels that reach model inputs or gradients. Validation labels pick the best epoch, decided which new views to keep, set the check that the corrected code reproduces the old e5 score on seed 0, and set a minimum of 0.760 for the tuned language model alone.
- Each new member had a validation bar, written down before it was scored. The rule that passing members join at weight 1 was written before the tuned model had a result.
- Four new members were tried. A frozen Qwen3-Embedding-0.6B view missed its bar on a smaller proxy model and was not taken further. The other three are in the decision table under Results.
- `ensemble.py` recomputes the accuracy of every run from its saved outputs before mixing it.

<!-- results start -->
## Results

Mean and unbiased standard deviation over 10 seeds, 0 to 9.

| View | Weight | Validation | Test |
|---|---|---|---|
| e5-large, title and abstract | 2 | 0.7758 ± 0.0011 | 0.7671 ± 0.0037 |
| all-roberta-large-v1, title and abstract | 2 | 0.7732 ± 0.0007 | 0.7699 ± 0.0020 |
| e5-large, TAPE explanations | 1 | 0.7685 ± 0.0007 | 0.7632 ± 0.0023 |
| all-roberta-large-v1, TAPE explanations | 1 | 0.7697 ± 0.0005 | 0.7650 ± 0.0020 |
| GPT-3.5 predictions | 1 | 0.7648 ± 0.0009 | 0.7593 ± 0.0017 |
| Qwen3-Embedding-4B, frozen | 1 | 0.7889 ± 0.0009 | 0.7826 ± 0.0015 |
| Qwen3-Embedding-0.6B, LoRA-tuned | 1 | 0.7778 ± 0.0006 | 0.7718 ± 0.0031 |
| **Ensemble** |  | 0.7882 ± 0.0007 | 0.7845 ± 0.0007 |

New members were tried in this order, each on top of the ones already kept. Gains are validation points over the same seeds.

| New member | Gain | Bar | Decision |
|---|---|---|---|
| Qwen3-Embedding-4B, frozen | +0.317 ± 0.080 | +0.15 | kept |
| Qwen3-Embedding-0.6B, LoRA-tuned | +0.150 ± 0.062 | +0.10 | kept |
| Qwen3-Embedding-0.6B, LoRA-tuned, its own class probabilities, no graph | +0.051 ± 0.022 | +0.10 | left out |

The kept members add up to 6,018,476,424 parameters, 6,008,687,656 in language models and 9,788,768 in graph models.

<!-- results end -->

## Limits

- Each run keeps the epoch with its best validation accuracy, so the validation scores are slightly optimistic. The test scores do not have this problem.
- The test set was not untouched during development. Early pilots on a smaller proxy model, one diagnostic and one smoke test used test accuracy in their pass marks. The plan to try a frozen Qwen3-Embedding-0.6B view was written before the first pilot was scored, after reading the test scores that github.com/letsolum/ogbn-arxiv-qwen3-gat reports. That view missed its validation bar on the proxy model. A later diagnostic on the same proxy model, with longer training, then showed it as the best single view on test, 0.7647, and the five-view ensemble with it at test 0.7763 against 0.7749 without it. Those test numbers were seen before the larger Qwen3-Embedding-4B view was chosen. Keeping or dropping each member of this entry was decided on validation accuracy only.
- The test papers are from 2019 and later. GPT-3.5 and Qwen3 were trained on data that probably includes some of them, and perhaps their arXiv categories. This entry does not measure how much that helps. The earlier first-place entry shares the GPT-3.5 part of this problem.
- Many runs reach their best validation epoch close to epoch 200, the last one, so a longer schedule could score differently. None was used in this entry.

## Credits

- SimTeG, Duan et al., arXiv 2308.02565, github.com/vermouthdky/SimTeG, MIT license. Embeddings, RevGAT settings and ensemble weights.
- TAPE, He et al., arXiv 2305.19523, github.com/XiaoxinHe/TAPE, MIT license. Explanations and GPT-3.5 predictions.
- RevGAT, Li et al., arXiv 2106.07476.
- Qwen3 Embedding, Zhang et al., arXiv 2506.05176. Qwen3-Embedding-4B at revision 5cf2132abc99cad020ac570b19d031efec650f2b, Qwen3-Embedding-0.6B at revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3.
- github.com/letsolum/ogbn-arxiv-qwen3-gat. Learning rate, rank and epoch count for the tuned view.

## Size and hardware

The members add up to 6,018,476,424 parameters. That counts e5-large and all-roberta-large-v1 twice, once per text source, both Qwen3 models, the LoRA weights and classifier, and seven graph models. GPT-3.5 has no public count and is left out, as in the SimTeG entry.

Fine-tuning and all graph training ran on one Apple M5 Max with 64 GB. The Qwen3-Embedding-4B features were computed on two Tesla T4 GPUs.

## Requirements

Python 3.12 and the packages in `requirements.txt`. On a Mac this needs Apple silicon and macOS 14 or later. `run.sh` holds every command.

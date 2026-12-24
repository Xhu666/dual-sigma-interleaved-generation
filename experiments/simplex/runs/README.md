**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Three dual-σ checkpoints

Each size uses the same 100,000 short problems (seed 43). We selected the minimum joint NLL on 5,000 validation cases. Test results use the original review set.

| Parameters | Best / stop epoch | Val NLL | Val answer | Val joint | Test answer | Test joint |
|---|---:|---:|---:|---:|---:|---:|
| [333,968](333k/) | 29 / 34 | −4.096 | 71.38% | 41.66% | 70.80% | 42.48% |
| [1,000,057](1m/) | 41 / 46 | −4.851 | 80.58% | 54.36% | 80.28% | 55.82% |
| [3,162,914](3.16m/) | 38 / 46 | −4.910 | 83.54% | 61.22% | 83.24% | 62.18% |

Each directory contains `best.pt`, `config.json`, `epochs.csv`, `train.jsonl` and separate validation and test folders. Each split contains per-case outputs and scores in `predictions.jsonl` and aggregates in `metrics.json`. Joint success requires both an accurate answer and a valid trace. The `legal` field covers trace validity alone. The 3.16M run includes [five random sampling seeds](3.16m/sampling/) with a JSON summary and JSONL predictions for each.

We renamed `fresh-20261219.jsonl` to `short-test.jsonl` without reordering rows. Historical metadata retains `fresh` and `used_for_selection=false`. These cases were previously used to check and compare selected weights.

The two smaller models used a minimum learning rate of 0.00003 and patience of five epochs at that floor. The 3.16M run reset AdamW after epoch 33, retained scheduler progress and ultimately used a zero floor with patience eight. We include the epoch 33 checkpoint and initial configuration. Different policies confound the effect of parameter count.

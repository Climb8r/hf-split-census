---
license: mit
pretty_name: HF Split Census (entity-level train/test overlap)
language:
- en
tags:
- data-leakage
- evaluation
- dataset-audit
- train-test-split
size_categories:
- n<1K
configs:
- config_name: census
  data_files: census_results.csv
- config_name: inflation
  data_files: phase2_inflation_results.csv
---

# HF Split Census: entity-level train/test overlap on the Hugging Face Hub

This dataset records, for the 2,500 most-downloaded Hugging Face Hub datasets (December 2026), whether the same **entity** appears in both the official training split and an official evaluation split. An entity is a *person* (speaker, user, author, annotator, uploader) or a *source* (passage, article, session, repository).
Dataset page: https://huggingface.co/datasets/Climb8r/hf-split-census

It accompanies the paper *When Train and Test Share People: A Census of Entity-Level Split Overlap on the Hugging Face Hub* and the `splitcensus` tool.

## Files
| File | Rows | Contents |
|---|---|---|
| `census_results.csv` | 236 | One row per (dataset, config, entity column, eval split) job: entity counts, overlapping entities, leaked eval rows, exact-duplicate breakdown, sampling flags, cardinality verdict, manual verdict and notes |
| `phase2_inflation_results.csv` | 10 | Score-inflation experiments: official vs entity-disjoint vs random holdouts, Δ estimates, 95% CIs, plain and corrected (Nadeau-Bengio) resampled t-tests, Holm-adjusted p-values, holdout sizes |
| `paper_split_audit.json` | 7 entries | Split-policy audit for the verified overlaps, with each dataset's paper or card quoted verbatim and a taxonomy label (undocumented / secondary-unit side effect / previously known) |
| `funnel.json` | – | Census funnel counts |

## Key numbers
2,500 datasets → 2,127 not gated → 1,294 with a parquet export → 294 with a train and an eval split → 65 with an entity-like column → 48 passing the cardinality filter → 20 with any overlap → **9 verified genuine overlaps**.

| Dataset | Entity | Eval entities in train | Eval rows affected |
|---|---|---|---|
| OpenAssistant/oasst1 | user_id | 85.0% | 92.2% |
| OpenAssistant/oasst2 | user_id | 82.9% | 91.1% |
| facebook/voxpopuli (cs/de/en) | speaker_id | 37.8–86.6% | 46.2–77.2% |
| CohereLabs/aya_dataset | user_id | 100% | 100% |
| benjamin-paine/freesound-laion-640k | username | 38.8%* | 70.5%* |
| google/boolq, aps/super_glue (boolq) | passage | 24.5% | 29% |
| edinburghcstr/ami (ihm/sdm) | speaker_id | 9.5% | 21.5% |
| cvlab/new-york-smells | session | 100% | 100% |

\* Lower bound: training shards were sampled.

## Usage
```python
from datasets import load_dataset
census = load_dataset("Climb8r/hf-split-census", "census", split="train").to_pandas()
verified = census[census.manual_verdict.fillna("").str.startswith("genuine")]
print(verified[["dataset_id", "config", "entity_col", "eval_split", "pct_test_rows_leaked"]])
```

To check your own dataset:
```bash
pip install "git+https://github.com/Climb8r/hf-split-census.git"
splitcensus check --hf your-org/your-dataset --entity speaker_id   # exit code 1 if eval rows share entities with train
```

## Method (short)
Entity columns are found by name (head-noun vocabulary) and filtered by cardinality on the training split: at least 5 distinct values, and a distinct/rows ratio of at most 0.99. Only the candidate columns are read, with pyarrow HTTP range reads; values are MD5-hashed per shard, and overlap is computed exactly. Splits larger than 24 shards are sampled with evenly spaced shards, so those figures are lower bounds. Every non-zero overlap was reviewed by hand against raw rows.

## Limitations and responsible use
* Detection is name-based, so recall is not measured; a dataset not listed here is not certified clean.
* "Undocumented" means we found no statement in the paper or card, not that the creators were unaware. The VoxPopuli discrepancy concerns the Hub-hosted split and has not yet been confirmed by its maintainers.
* Identifiers in this release are aggregate counts only; no raw speaker, user or annotator IDs are redistributed.

## Citation
```bibtex
@misc{splitcensus2026,
  title        = {When Train and Test Share People: A Census of Entity-Level Split Overlap on the Hugging Face Hub},
  author       = {Agusto, Basil},
  year         = {2026},
  howpublished = {\url{https://github.com/Climb8r/hf-split-census}},
  note         = {Code, census table and split-policy audit}
}
```

# splitcensus

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25206375.svg)](https://doi.org/10.5281/zenodo.25206375)

Checks whether the same people or sources (speakers, users, annotators, passages, sessions) appear in both the training and evaluation splits of a dataset. The repository has a census of the 2,500 most-downloaded Hugging Face Hub datasets, a score-inflation study with linear baselines, and a CLI that can gate CI.

**Hugging Face dataset:** [https://huggingface.co/datasets/Climb8r/hf-split-census](https://huggingface.co/datasets/Climb8r/hf-split-census)

**Paper:** [paper/main.pdf](paper/main.pdf) (double-blind version: [paper/main_anonymous.pdf](paper/main_anonymous.pdf)) · **Figures:** figures/ · **Audit:** data/paper_split_audit.json · **Results:** data/census_results.csv, data/phase2_inflation_results.csv

## Quickstart
```bash
pip install "git+https://github.com/Climb8r/hf-split-census.git"
# A Hub dataset (entity columns auto-detected unless --entity is given)
splitcensus check --hf edinburghcstr/ami --config ihm --entity speaker_id --max-files 0
# Local or remote parquet files
splitcensus check --train train.parquet --eval test.parquet --entity speaker_id --json report.json
```
Exit codes:

* `0`: at most `--max-rows-leaked` (default 0) of eval rows share an entity with train.
* `1`: more eval rows than that share an entity with train.
* `2`: an error. Errors include an unreadable file, an entity column missing from an eval file, no entity column found, and a threshold outside 0 to 1.

Columns passed with `--entity` are always enforced. Auto-detected columns with fewer than 5 distinct train values, or almost one row per value, are reported as `skip` and not enforced. A GitHub Actions template is in `.github/workflows/split-check.yml`.

## Citation
```bibtex
@misc{splitcensus2026,
  title        = {When Train and Test Share People: A Census of Entity-Level Split Overlap on the Hugging Face Hub},
  author       = {Agusto, Basil},
  year         = {2026},
  howpublished = {\url{https://github.com/Climb8r/hf-split-census}},
  doi          = {10.5281/zenodo.25206375},
  note         = {Code, census table and split-policy audit}
}
```

---

## Census details

The Phase 1 census ran on 12 Dec 2026. It measures how often the same person (speaker, user, author, annotator) or source
(passage, session, repo, scene) appears in both the official training split and an official evaluation split of the
most-downloaded public datasets.

## Pipeline (all stages resumable, checkpoints in data/checkpoints/)
| Stage | Script | What it does |
|---|---|---|
| 1 | scripts/01_fetch_hub.py | Top 2,500 datasets by downloads from /api/datasets, following the Link header cursor; one checkpoint per page |
| 2 | scripts/02_fetch_parquet_index.py | dataset-viewer /parquet listing for every non-gated dataset (6 workers, exponential backoff on 429/5xx, no retry on 501) |
| 3 | scripts/03_schema_scan.py | (dataset, config) pairs with a train split and a test/validation split; reads the parquet footer schema; name-based entity detection (src/splitcensus/rules.py) |
| 4 | scripts/04_overlap_scan.py | Reads only the candidate column (+ one content column) from every shard with pyarrow range reads, hashes values per shard (md5 of trimmed string), then computes exact overlap in DuckDB |
| 5 | scripts/05_build_results.py | Merges Hub metadata, viewer /info ClassLabel features and the manual review -> data/census_results.{parquet,csv}, data/funnel.json |
| 6 | scripts/06_spot_check.py | Dumps raw rows sharing an entity across splits for manual review -> data/spot_checks.jsonl |

## Detection rules (exact, unit-tested in tests/test_rules.py)
* Split roles come from the first token of the split name: `train.clean.100` is train, `test_public` is test, `validation_matched`/`dev` is validation. All train-role splits of a config are pooled as "train".
* An entity column is one whose head noun (the last name token before an id/name/key suffix, cut at in/of/per/from/by) is in a fixed vocabulary.
  Tier A covers persons: speaker, client, subject, participant, patient, user, author, reader, worker, singer, reviewer, and so on.
  Tier B covers sources: passage, context, title, doc, article, repo, session, scene, product, video_id, image_id, and so on.
  Only VARCHAR or integer columns qualify. The following are excluded: row indices (id, idx, index, uid, Unnamed: 0, __index_level_0__, utterance_id, ...), labels and categories (label, class, category, intent, language, locale, gender, age, ...), annotator ids, and file paths.
* Cardinality filter on train: a column needs at least 5 distinct non-null values and a distinct/rows ratio of at most 0.99. Above 0.99 it is a row identifier, not a group.
* Values are compared after trim. Empty strings and NULLs count as missing. Exact (entity, content) duplicates are measured separately by md5 of a content column (text/transcription/question/...).
* Caps: at most 24 shards per split, deterministic and evenly spaced. Each job has a 60 s timeout; a second pass reran the 51 timeouts at 300 s, and all 236 jobs then completed.
  When train shards were sampled, the overlap is a lower bound, and a zero result is reported as clean_on_sampled_shards, not as clean.
* The manual review (data/manual_review.json) assigns one of: genuine_person_overlap, genuine_source_overlap, by_design, minor_residual, exact_duplicate_document,
  false_positive_category, false_positive_name_collision, false_positive_id_namespace, or unverified.
  Closed-set tasks (speaker identification and similar) are flagged from Hub task tags and ClassLabel features. Among the overlapping rows, none was closed-set.

## Engineering notes
* DuckDB httpfs took 69 s to read one speaker_id column from a LibriSpeech shard, and pyarrow range reads took 2.6 s. fsspec's default 1 MB read-ahead pulled in about 25 MB of neighbouring audio per shard, so the scanner uses cache_type="none" (0.23 MB per shard).
* Hashing per shard keeps memory flat. The first run was OOM-killed at 13.8 GB when a job held raw passage text in memory.
* Positive controls behaved as expected: LibriSpeech speakers, Common Voice 17 clients, SQuAD titles and contexts, and SWE-bench repos are disjoint; CodeSearchNet is repo-disjoint up to 4 repos.

## Limitations
* The census covers only the top 2,500 datasets by downloads. It excludes 373 gated datasets and 833 without a parquet export (365 returned 501 from the viewer, 7 returned 503, and 461 returned no parquet files).
* Entity detection is name-based, so an entity column with an uninformative name is missed (recall is not measured).
* Sampled shards give lower bounds.
* Whether an overlap is "unintended" still has to be checked against each dataset's paper before it is claimed publicly.

## Reproduce
```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
# DuckDB's httpfs extension is only needed for remote footer reads in stage 3
python scripts/01_fetch_hub.py --n 2500 && python scripts/02_fetch_parquet_index.py
python scripts/03_schema_scan.py && python scripts/04_overlap_scan.py && python scripts/04_overlap_scan.py --retry-timeouts --timeout 300 --workers 4
python scripts/05_build_results.py && python scripts/06_spot_check.py
pytest -q
```


## Phase 2: does the overlap inflate scores?

    .venv/bin/python scripts/phase2_prepare.py          # -> data/phase2/<name>.parquet (+ .meta.json)
    .venv/bin/python scripts/07_run_inflation.py        # -> data/phase2/results.jsonl (resumable)
    .venv/bin/python scripts/08_results_and_figures.py  # -> data/phase2_inflation_results.{csv,json}, figures/fig1_*, fig2_*

Design (src/splitcensus/experiments.py). For each dataset the harness pools the official train and eval rows and scores three conditions:

1. The official split, once, with a 1000x bootstrap CI.
2. An entity-disjoint holdout. A seeded greedy pass adds whole entities until the holdout approaches the official eval size and class mix. Achieved sizes and class-mix L1 distances are in the CSV (`disjoint_eval_size_min/max`, `disjoint_eval_class_l1`, `disjoint_eval_class_l1_max`).
3. A stratified random holdout of exactly the official eval size. It is leaky by construction.

Each condition runs over 5 seeds (20 for VoxPopuli cs/de and AMI). Vectorizers and scalers are fitted on each training part only.
The models are TF-IDF with logistic regression for text and MFCC statistics with logistic regression for audio.

* Delta2 = random - disjoint on the same pooled rows, paired by seed. It is the primary estimate. The paper tests it with the
  Nadeau-Bengio corrected resampled t-test (`corrected_paired_t`, columns `d2c_ci_lo/hi`, `p_d2_corrected`, `p_d2c_holm`) and Holm correction
  across the 8 leaky datasets. The plain paired t-test columns (`d2_ci_lo/hi`, `p_d2_paired_t`, `p_d2_holm`) are kept for comparison. The plain test
  ignores that holdouts share training rows, and it calls VoxPopuli-cs and AMI significant where the corrected test does not.
* Delta1 = official - disjoint. It mixes leakage with any shift between the official splits, so the paper reports it without a test.

sklearn's StratifiedGroupKFold was not used. With label-pure groups (speaker gender) its folds ignore random_state.
An earlier run with it is kept in data/phase2/results_v1_sgkf.jsonl.

Split-policy audit with citations: data/paper_split_audit.json.

## CLI

    pip install -e .
    splitcensus check --train train.parquet --eval test.parquet --entity speaker_id
    splitcensus check --hf edinburghcstr/ami --config ihm --entity speaker_id --max-files 0   # exit 1: FIE038, MIO036 shared

See the Quickstart for exit codes.

## Phase 3 additions
* The audio inflation runs (VoxPopuli cs/de, AMI) use 20 seeds (`scripts/07b_rerun_seeds.py 20 voxpopuli_cs voxpopuli_de ami_ihm`); the 5-seed run is kept in `data/phase2/results_5seed_backup.jsonl`.
* Paper: edit only `paper/main.tex`. Run `python paper/make_anonymous.py` to regenerate the double-blind `paper/main_anonymous.tex`; the script stops if a name or repo URL remains. Build each with `pdflatex X && bibtex X && pdflatex X && pdflatex X` in `paper/` (ICLR 2025 style files are included). `tests/test_paper_numbers.py` checks Table 2 in both files against `data/phase2_inflation_results.csv`. Every BibTeX entry was taken from the ACL Anthology, DOI content negotiation or arXiv metadata, or written by hand from the publisher's page (Holm 1979, JMLR scikit-learn).
* Release: `release/HF_DATASET_CARD.md` is the card of the published dataset at https://huggingface.co/datasets/Climb8r/hf-split-census.

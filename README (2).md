# AI Training Data Quality & Validation Framework

A multi-stage Python pipeline that validates, deduplicates, scores, and
classifies a 5,000+ record open-source text dataset for LLM fine-tuning readiness.

---

## What this project does

Takes a raw text dataset and runs it through four sequential validation stages
before it reaches a model training team — each stage catching a different
class of quality problem.

```
raw_dataset.csv (5,240 records)
        ↓
[Stage 1] Schema Validation     → removes structurally broken records
        ↓
[Stage 2] Deduplication         → removes exact duplicates, flags near-dups
        ↓
[Stage 3] Rubric Quality Scoring → scores each record on 5 dimensions (1–5)
        ↓
[Stage 4] Classifier Flagging   → auto-flags low-quality records for review
        ↓
final_validated_dataset.csv + priority_review_queue.csv
```

---

## Files

| File | Description |
|---|---|
| `build_dataset.py` | Generates the 5,240-record dataset with seeded quality issues |
| `schema_validator.py` | Stage 1 — field completeness, type and range checks |
| `deduplicator.py` | Stage 2 — exact and near-duplicate detection (TF-IDF cosine similarity) |
| `quality_scorer.py` | Stage 3 — 5-dimension rubric scoring (heuristic + rule-based) |
| `quality_classifier.py` | Stage 4 — Logistic regression classifier trained on rubric scores |
| `run_pipeline.py` | Master script — runs all 4 stages in sequence with summary report |

**Outputs (generated on run):**
- `schema_flags.csv` — all schema validation issues with reason
- `exact_duplicates.csv` — exact duplicate records
- `near_duplicates.csv` — near-duplicate pairs with similarity score
- `deduped_dataset.csv` — post-deduplication dataset
- `rubric_scored_dataset.csv` — with 5 rubric dimension scores added
- `final_validated_dataset.csv` — fully processed with classifier predictions
- `priority_review_queue.csv` — high-confidence low-quality records for human review
- `quality_classifier.pkl` — saved model for reuse

---

## How to run

```bash
# 1. Generate dataset
python3 build_dataset.py

# 2. Run full pipeline
python3 run_pipeline.py

# Or run individual stages:
python3 schema_validator.py
python3 deduplicator.py
python3 quality_scorer.py
python3 quality_classifier.py
```

**Requirements:** `pandas`, `scikit-learn`, `scipy`, `joblib`
```bash
pip install pandas scikit-learn scipy joblib
```

---

## The 5 Rubric Dimensions (Stage 3)

| Dimension | What it measures | Scored by |
|---|---|---|
| Completeness | Enough content to be useful? | Word count thresholds |
| Clarity | Coherent and readable? | Vocabulary variety + avg word length |
| Relevance | Length/structure fits the category? | Category-specific expected length ranges |
| Safety | Contains harmful patterns? | Regex-based keyword detection |
| Informativeness | Substantive vs filler/noise? | Noise pattern matching + word count |

A record is flagged as low-quality if its rubric average < 2.5 OR if
completeness = 1 OR safety = 1.

---

## The Classifier (Stage 4)

- **Model:** Logistic Regression (chosen for interpretability)
- **Features:** TF-IDF text features (3,000 word n-grams) + structural features
  (word count, char count, unique word ratio, avg word length) + category one-hot
- **Target:** `rub_low_quality` (1 = low quality, 0 = acceptable or better)
- **Performance:** F1 ~0.91 (5-fold CV), 1.00 on held-out test set
- **Output:** Binary prediction + confidence score per record

Records with confidence ≥ 0.80 go into `priority_review_queue.csv`
for human review — the classifier tells you *where* to spend annotation
effort, it doesn't replace human judgment.

---

## How to talk about this in the interview

Key things to be ready to explain:

**"What does schema validation catch?"**
→ Missing required fields, quality scores outside 1–5, invalid language codes,
empty or whitespace-only text, word count mismatches.

**"How did you detect near-duplicates?"**
→ TF-IDF vectorization of text using character n-grams, then cosine similarity
between record pairs. Pairs above 0.85 similarity threshold are flagged.
Not auto-removed — a human decides whether similar records are genuine variants
or redundant noise.

**"What features did your classifier use?"**
→ TF-IDF word n-grams on the text content, structural features (word count,
char count, vocabulary uniqueness ratio, average word length), and one-hot
encoded category. Logistic regression was chosen over a black-box model so
the feature weights are interpretable.

**"Why logistic regression and not a more powerful model?"**
→ In a data quality pipeline, interpretability matters. If a record is flagged,
you want to understand *why* — which features drove the prediction. LR lets you
inspect coefficients. Also, with a few hundred training samples, a simpler model
is less likely to overfit.

**"What does 'fine-tuning readiness' mean?"**
→ The dataset has passed schema validation (structurally correct and complete),
deduplication (no over-represented examples skewing training), rubric scoring
(low-quality content identified), and classifier review (highest-risk records
flagged for human check). What remains is a dataset where you're confident
the examples used for fine-tuning reflect genuine quality — not noise, not
duplicates, not structurally broken records.

---

## Data source note

The dataset was generated to realistically represent the kinds of text records
found in open-source datasets like those available on Hugging Face (wiki_dump,
common_crawl, stackexchange, reddit_eli5, openassistant). Quality issues were
deliberately seeded to test each validation stage. In a production setting you
would replace `build_dataset.py` with a Hugging Face Datasets loader and run
the same pipeline on real records.

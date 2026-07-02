"""
run_pipeline.py
Master script — runs the full AI Training Data Quality & Validation Framework
in sequence:

  Step 1: Schema Validation
  Step 2: Deduplication
  Step 3: Rubric-Based Quality Scoring
  Step 4: Classifier-Based Low-Quality Flagging
  Step 5: Summary Report

Run this file to execute the entire pipeline end to end.
"""

import pandas as pd
import time

from schema_validator  import run_schema_checks
from deduplicator      import deduplicate
from quality_scorer    import compute_rubric_scores
from quality_classifier import train_classifier, apply_classifier

print("=" * 65)
print(" AI Training Data Quality & Validation Framework")
print(" Aditya Tanwar — LLM Post-Training Data Project")
print("=" * 65)

start = time.time()

# ── STEP 1: Schema Validation ──────────────────────────────────────────────────
print("\n[Step 1/4] Schema Validation")
print("-" * 40)
df_raw = pd.read_csv("/home/claude/project2/raw_dataset.csv")
print(f"Raw dataset loaded: {len(df_raw):,} records")
schema_flags = run_schema_checks(df_raw)
print(f"Issues found: {len(schema_flags):,} across "
      f"{schema_flags['record_id'].nunique():,} records")
print(schema_flags["check"].value_counts().to_string())
schema_flags.to_csv("/home/claude/project2/schema_flags.csv", index=False)

# Remove records with critical schema failures before proceeding
critical_fail_ids = schema_flags[
    schema_flags["check"].isin(["missing_field", "empty_text"])
]["record_id"].unique()
df_schema_clean = df_raw[~df_raw["record_id"].isin(critical_fail_ids)].copy()
print(f"After removing critical schema failures: {len(df_schema_clean):,} records")

# ── STEP 2: Deduplication ──────────────────────────────────────────────────────
print("\n[Step 2/4] Deduplication")
print("-" * 40)
df_deduped, exact_dups, near_dups = deduplicate(df_schema_clean)
exact_dups.to_csv("/home/claude/project2/exact_duplicates.csv", index=False)
near_dups.to_csv("/home/claude/project2/near_duplicates.csv", index=False)
df_deduped.to_csv("/home/claude/project2/deduped_dataset.csv", index=False)

# ── STEP 3: Rubric-Based Quality Scoring ───────────────────────────────────────
print("\n[Step 3/4] Rubric-Based Quality Scoring")
print("-" * 40)
df_scored = compute_rubric_scores(df_deduped)
low_q = df_scored["rub_low_quality"].sum()
print(f"Records scored: {len(df_scored):,}")
print(f"Low-quality (rubric): {low_q:,} ({low_q/len(df_scored)*100:.1f}%)")
print("Average rubric scores:")
for col in ["rub_completeness","rub_clarity","rub_relevance",
            "rub_safety","rub_informativeness"]:
    print(f"  {col}: {df_scored[col].mean():.2f}")
df_scored.to_csv("/home/claude/project2/rubric_scored_dataset.csv", index=False)

# ── STEP 4: Classifier ─────────────────────────────────────────────────────────
print("\n[Step 4/4] Classifier Training & Application")
print("-" * 40)
clf, vectorizer, encoder = train_classifier(df_scored)
df_final = apply_classifier(df_scored, clf, vectorizer, encoder)

auto_flagged = df_final["clf_low_quality_pred"].sum()
high_conf    = df_final[df_final["clf_confidence"] >= 0.80]

df_final.to_csv("/home/claude/project2/final_validated_dataset.csv", index=False)
high_conf[["record_id","category","text","rub_avg_score",
           "clf_confidence","quality_score"]].to_csv(
    "/home/claude/project2/priority_review_queue.csv", index=False)

# ── STEP 5: Summary Report ─────────────────────────────────────────────────────
elapsed = round(time.time() - start, 1)
print("\n" + "=" * 65)
print(" PIPELINE SUMMARY REPORT")
print("=" * 65)
print(f"  Raw records loaded:              {len(df_raw):,}")
print(f"  Schema issues found:             {len(schema_flags):,}")
print(f"  After schema cleanup:            {len(df_schema_clean):,}")
print(f"  Exact duplicates removed:        {len(exact_dups):,}")
print(f"  Near-duplicate pairs flagged:    {len(near_dups):,}")
print(f"  After deduplication:             {len(df_deduped):,}")
print(f"  Rubric low-quality flags:        {low_q:,}")
print(f"  Classifier low-quality flags:    {auto_flagged:,}")
print(f"  Priority review queue:           {len(high_conf):,} records")
print(f"  Final clean dataset:             {len(df_final):,} records")
print(f"  Pipeline runtime:                {elapsed}s")
print("=" * 65)
print("\nOutputs saved:")
print("  schema_flags.csv             — schema validation issues")
print("  exact_duplicates.csv         — exact duplicate records")
print("  near_duplicates.csv          — near-duplicate pairs")
print("  deduped_dataset.csv          — after deduplication")
print("  rubric_scored_dataset.csv    — with rubric dimension scores")
print("  final_validated_dataset.csv  — fully validated with classifier predictions")
print("  priority_review_queue.csv    — high-confidence low-quality records for human review")

# Final project: class version vs final version, with numbers.
# Run: uv run python src/dm_course_backend/tests/compare_final.py
import warnings

import pandas as pd

from dm_course_backend.services.analytics_service import offline_evaluation
from dm_course_backend.services.conversion_services import train

warnings.filterwarnings("ignore")

print("=== 1. Conversion model (logistic regression, 7 day window, held-out test set)")
meta = train("logistic_regression", 7)
rows = {"class (threshold 0.5)": meta["metrics_default_threshold"],
        f"final (threshold {meta['threshold']})": meta["metrics"],
        "baseline: nobody buys": meta["baseline_majority"]}
table = pd.DataFrame({name: {k: v for k, v in m.items() if k in ("accuracy", "precision", "recall", "f1")} for name, m in rows.items()}).T
print(table.to_string())
print("ROC-AUC / PR-AUC (do not depend on the threshold):", meta["ranking"])
print("confusion matrix class:", meta["metrics_default_threshold"]["confusion_matrix"], " final:", meta["metrics"]["confusion_matrix"])

print("\n=== 2. Recommenders (offline time split, session seeds, K=5)")
result = offline_evaluation()
cols = ["method", "precision_at_k", "recall_at_k", "hit_rate_at_k", "ndcg_at_k", "catalog_coverage"]
print(pd.DataFrame(result["comparison"])[cols].to_string(index=False))
print("test cases:", result["n_test_cases"])

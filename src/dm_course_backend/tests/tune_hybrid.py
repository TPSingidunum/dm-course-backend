# Final project: how the weights of hybrid_v2 were chosen.
# Grid search on a VALIDATION window (last 20% of the TRAINING period). The test period is never used here.
# Run: uv run python src/dm_course_backend/tests/tune_hybrid.py
import itertools
import warnings

import pandas as pd

import dm_course_backend.services.analytics_service as A

warnings.filterwarnings("ignore")

state = A.trained()
train = state["train"]
cut = train["timestamp"].quantile(0.8)
fit, validation = train[train["timestamp"] < cut], train[train["timestamp"] >= cut]
recs = A.Recommenders(fit)                      # popularity, co-views, text similarity learned on `fit` only
cases, _ = A.session_cases(validation)          # seed = first product of a session, targets = rest of the session

grid = [0, 0.25, 0.5, 1.0]
results = []
for wc, wp, wco in itertools.product(grid, grid, grid):
    if wc + wp + wco == 0:
        continue
    A.HYBRID_V2_WEIGHTS.update(content=wc, popularity=wp, co_view=wco)
    recs.cache.clear()
    ndcg = pd.Series([A.ranking_metrics(recs.top_k("hybrid_v2", seed), targets)["ndcg_at_k"] for seed, targets in cases]).mean()
    results.append(((wc, wp, wco), round(float(ndcg), 4)))

results.sort(key=lambda r: -r[1])
print("validation cases:", len(cases))
print("top 5 (content, popularity, co_view) -> NDCG@5")
for weights, ndcg in results[:5]:
    print(" ", weights, ndcg)

import os
from pathlib import Path
import joblib

from dm_course_backend.models.conversion import _metrics, _ranking_metrics, _baseline_metrics
from dm_course_backend.models.data import load_events, load_orders
from dm_course_backend.models.conversion import *

MODEL_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[0] / "model"))

def train(model_type: str = "logistic_regression", window_days: int = 7):
    events, orders = load_events(), load_orders() 
    dataset = build_training_dataset(events, orders, window_days)
    train, test = split_dataset(dataset)
    model = train_conversion_model(train, model_type)
    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    threshold = choose_threshold(train, model_type)  # tuned on train only (out-of-fold)

    meta = {
        "model_type": model_type,
        "cutoff": str(time_cutoff(events, orders, window_days)),
        "n_train": len(train),
        "n_test": len(test),
        "base_rate": round(float(dataset[LABEL].mean()), 4) ,# Is the relationship between our buyers and non buyers
        "threshold": threshold,
        # final project version: the tuned threshold is used to say who is a likely buyer
        "metrics": _metrics(test[LABEL], (probabilities >= threshold).astype(int)),
        # class version (default 0.5 threshold), kept so the improvement can be shown with numbers
        "metrics_default_threshold": _metrics(test[LABEL], model.predict(test[FEATURES])),
        "ranking": _ranking_metrics(test[LABEL], probabilities),
        "baseline_majority": _baseline_metrics(test[LABEL]),
    }

    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "meta": meta
        },
        MODEL_DIR / "conversions.joblib"
    )

    return meta

def get_customer_probability(user_id: int) -> dict | None:
    saved = load()

    if saved is None:
        return None

    cutoff = pd.Timestamp(saved["meta"]["cutoff"])
    events, orders = load_events(), load_orders() # Clickhouse, KV, NoSQL data
    my_events = events[(events["user_id"] == user_id) & (events["timestamp"] < cutoff)]
    my_orders = orders[(orders["user_id"] == user_id) & (orders["timestamp"] < cutoff)]

    # Fallback mechanism
    if my_events.empty and my_orders.empty:
    
        return {
            "user_id": user_id,
            "probability": saved["meta"]["base_rate"],
            "fallback": True,
            "reason": "no_history"
        }


    user_features = customer_features(my_events, my_orders, cutoff)
    probability = predict_conversion_probability(saved["model"], user_features)

    threshold = saved["meta"].get("threshold", 0.5)

    return {
        "user_id": user_id,
        "probability": probability,
        "likely_buyer": probability >= threshold,
        "threshold": threshold,
        "fallback": False,
        "reason": None
    }


def load() -> dict | None:
    return joblib.load(MODEL_DIR / "conversions.joblib") if (MODEL_DIR / "conversions.joblib").exists() else None
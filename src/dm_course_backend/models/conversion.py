
# conversion metric for marketing is someone buying something
# How likely is it that a user will buy something - What we want to predict
# Start to recommend to him to complete his actions of buying
# Send him ads to buy something, send him messages to remind him
# sms, email, notification
# 0 - 1 where 0 is that user will not buy anything where 1 is that he will definitely buy
# New users will have an estimate of 0.5

# Targeting mechanism and budget
# 1. Targeting (which users do we target)
# 2. Budget (how much money will we spend on each segment)
# 3. Margin (What is the profit margin for each segment)
# 4. Timing (when to advertise to users)

# Timing, how often should we recommend users our products

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dm_course_backend.models.segments import build_features

import numpy as np
import pandas as pd

FEATURES = ["recency_days", "frequency", "monetary", "aov", "conversion", "sessions", "cart_adds", "product_views"]

LABEL = "will_purchase"

def customer_features(events: pd.DataFrame, orders: pd.DataFrame, now) -> pd.DataFrame:
    print(events.columns)
    features = build_features(events, orders, now)
    views = events[events["event_type"] == "product_view"]
    carts = events[events["event_type"] == "add_to_cart"]
    features["product_views"] = views.groupby("user_id").size()
    features["cart_adds"] = carts.groupby("user_id").size()
    features["sessions"] = events.groupby("user_id")["user_session"].nunique()

    df = features.fillna({
        "product_views": 0,
        "cart_adds": 0,
        "sessions": 0
    })

    return df[FEATURES]

def time_cutoff(events: pd.DataFrame, orders: pd.DataFrame, window_days: int = 7):
    now = max(events["timestamp"].max(), orders["timestamp"].max())
    return now - pd.Timedelta(days=window_days)

def build_training_dataset(events: pd.DataFrame, orders: pd.DataFrame, window_days: int = 7):
    cut_off = time_cutoff(events, orders, window_days)

    past_events = events[events["timestamp"] < cut_off]
    past_orders = orders[orders["timestamp"] < cut_off]

    dataset = customer_features(past_events, past_orders, now=cut_off)

    window_orders = orders[orders["timestamp"] >= cut_off]
    dataset[LABEL] = dataset.index.isin(window_orders["user_id"]).astype(int)

    return dataset

# We have a smaller buyer base than non buyer (12%)
def split_dataset(dataset: pd.DataFrame, test_size: float = 0.3):
    # After split guarantee that some buyers are in both the test and train split 6%
    return train_test_split(dataset, test_size=test_size, random_state=42, stratify=dataset[LABEL])

def _build_pipeline(model_type: str = "logistic_regression"):
    if model_type == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000)
    elif model_type == "random_forest":
        classifier = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        return None

    # Inversely scale certain features, for example recency_days
    # If a user has 3 orders in the last 3 weeks, he is less likely to buy something
    return make_pipeline(StandardScaler(), classifier)

def train_conversion_model(train: pd.DataFrame, model_type: str = "logistic_regression"):
    model = _build_pipeline(model_type)
    if model is None:
        return None
    return model.fit(train[FEATURES], train[LABEL])

# IMPROVEMENT (final project): decision threshold tuning.
# Only ~6% of users buy, so predict() with the default 0.5 cut-off almost never says "buyer":
# accuracy looks great (94%) but recall is ~10%. We pick the threshold that maximises F1.
# It is chosen on OUT-OF-FOLD predictions of the TRAIN set only, so the test set stays untouched.
def choose_threshold(train: pd.DataFrame, model_type: str = "logistic_regression") -> float:
    pipeline = _build_pipeline(model_type)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(pipeline, train[FEATURES], train[LABEL], cv=folds, method="predict_proba")[:, 1]
    candidates = np.linspace(0.02, 0.60, 59)
    f1_scores = [f1_score(train[LABEL], proba >= t, zero_division=0) for t in candidates]
    return round(float(candidates[int(np.argmax(f1_scores))]), 2)

# TODO: Pre production step, for introducing a feedback loop between sales, app, and a LLM
# via an MCP server
# LLM will check my predictions, and probabilities vs real world purchase orders, and see the quality
# of the predictions

# Probability Calculation, the recency days

# Budget (SMS, EMAIL)

# One month of marketing or prediction. Do some statistics and figure out if our predictions are correct
# The missing baseline metrics 
def _metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0,1]).tolist(),
        "n": len(y_true)
    }

def predict_conversion_probability(model, features_row: pd.DataFrame):
    probability = model.predict_proba(features_row[FEATURES])
    return round(float(probability[0,1]), 4)

# IMPROVEMENT (final project): metrics that do not depend on the threshold, and a "dumb" baseline.
def _ranking_metrics(y_true, proba) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),   # can the model rank buyers above non buyers?
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),  # same, but focused on the rare buyer class
    }

def _baseline_metrics(y_true) -> dict:
    # "Nobody will buy" classifier: this is what 94% accuracy is worth on an imbalanced dataset
    return _metrics(y_true, np.zeros(len(y_true), dtype=int))

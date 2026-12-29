from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

from src.data.preprocess import clean_text
from src.quarantine.store import (
    quarantine_email,
    list_quarantined,
    update_quarantine_status,
    delete_quarantine_item,
)

app = FastAPI(title="Email Spam Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://postmarkspamfilter.netlify.app/"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/count_vectorizer.pkl")
FEATURE_NAMES = vectorizer.get_feature_names_out()
CLASSES = [str(c) for c in model.classes_]
SPAM_IDX = CLASSES.index("spam")
HAM_IDX = CLASSES.index("ham")


def _compute_model_stats():
    df = pd.read_csv("data/processed/cleaned_emails.csv")
    df["clean_email"] = df["clean_email"].fillna("")

    X = vectorizer.transform(df["clean_email"])
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    preds = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, preds))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, preds, labels=["spam", "ham"], zero_division=0
    )
    cm = confusion_matrix(y_test, preds, labels=["spam", "ham"])

    log_prob_diff = model.feature_log_prob_[SPAM_IDX] - model.feature_log_prob_[HAM_IDX]
    top_spam_indices = np.argsort(log_prob_diff)[::-1][:10]
    top_ham_indices = np.argsort(log_prob_diff)[:10]

    label_counts = df["label"].value_counts().to_dict()

    return {
        "model": {
            "algorithm": type(model).__name__,
            "alpha": float(getattr(model, "alpha", 1.0)),
            "vectorizer": type(vectorizer).__name__,
            "ngram_range": list(getattr(vectorizer, "ngram_range", (1, 1))),
            "vocab_size": int(len(FEATURE_NAMES)),
            "classes": CLASSES,
        },
        "dataset": {
            "total_emails": int(len(df)),
            "unique_emails": int(df["email_text"].nunique()),
            "spam_count": int(label_counts.get("spam", 0)),
            "ham_count": int(label_counts.get("ham", 0)),
            "test_size": int(len(y_test)),
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "spam": {
                "precision": round(float(precision[0]), 4),
                "recall": round(float(recall[0]), 4),
                "f1": round(float(f1[0]), 4),
                "support": int(support[0]),
            },
            "ham": {
                "precision": round(float(precision[1]), 4),
                "recall": round(float(recall[1]), 4),
                "f1": round(float(f1[1]), 4),
                "support": int(support[1]),
            },
        },
        "confusion_matrix": {
            "labels": ["spam", "ham"],
            "matrix": [[int(v) for v in row] for row in cm],
        },
        "top_features": {
            "spam": [
                {"term": str(FEATURE_NAMES[i]), "weight": round(float(log_prob_diff[i]), 3)}
                for i in top_spam_indices
            ],
            "ham": [
                {"term": str(FEATURE_NAMES[i]), "weight": round(float(-log_prob_diff[i]), 3)}
                for i in top_ham_indices
            ],
        },
    }


MODEL_STATS = _compute_model_stats()


def _explain_prediction(X_vec):
    probs = model.predict_proba(X_vec)[0]
    prob_map = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    log_prob_diff = model.feature_log_prob_[SPAM_IDX] - model.feature_log_prob_[HAM_IDX]

    row = X_vec.tocoo()
    contributions = []
    for col_idx, count in zip(row.col, row.data):
        score = float(log_prob_diff[col_idx] * count)
        contributions.append(
            {
                "term": str(FEATURE_NAMES[col_idx]),
                "count": int(count),
                "impact": round(score, 3),
                "direction": "spam" if score >= 0 else "ham",
            }
        )
    contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return prob_map, contributions[:10]


def _classify_one(raw_text: str):
    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])
    label = str(model.predict(X)[0])
    probabilities, top_features = _explain_prediction(X)
    confidence = probabilities.get(label, 0.0)

    quarantine_record = None
    if label == "spam":
        quarantine_record = quarantine_email(raw_text, label, confidence=confidence)

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "cleaned_text": cleaned,
        "token_count": len(cleaned.split()) if cleaned.strip() else 0,
        "matched_features": top_features,
        "quarantined": quarantine_record is not None,
        "quarantine_id": quarantine_record["id"] if quarantine_record else None,
    }


class Email(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class BatchEmails(BaseModel):
    emails: list[str] = Field(..., min_length=1, max_length=50)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": type(model).__name__,
        "vocab_size": int(len(FEATURE_NAMES)),
    }


@app.post("/predict")
def predict(email: Email):
    text = email.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Email text cannot be empty.")
    return _classify_one(text)


@app.post("/predict/batch")
def predict_batch(payload: BatchEmails):
    results = []
    for raw in payload.emails:
        text = raw.strip()
        if not text:
            continue
        item = _classify_one(text)
        item["email_text"] = text
        results.append(item)
    if not results:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty email.")
    return {
        "count": len(results),
        "spam_count": sum(1 for r in results if r["label"] == "spam"),
        "ham_count": sum(1 for r in results if r["label"] == "ham"),
        "results": results,
    }


@app.get("/quarantine")
def get_quarantine(status: str = Query(default="all")):
    if status not in ("all", "quarantined", "released"):
        raise HTTPException(status_code=400, detail="Invalid status filter.")
    items = list_quarantined(status=status)
    all_items = list_quarantined(status="all")
    return {
        "items": items,
        "counts": {
            "total": len(all_items),
            "quarantined": sum(1 for r in all_items if r["status"] == "quarantined"),
            "released": sum(1 for r in all_items if r["status"] == "released"),
        },
    }


@app.post("/quarantine/{item_id}/release")
def release_quarantined_email(item_id: str):
    updated = update_quarantine_status(item_id, "released")
    if updated is None:
        raise HTTPException(status_code=404, detail="Quarantined email not found.")
    return updated


@app.post("/quarantine/{item_id}/restore")
def restore_quarantined_email(item_id: str):
    updated = update_quarantine_status(item_id, "quarantined")
    if updated is None:
        raise HTTPException(status_code=404, detail="Quarantined email not found.")
    return updated


@app.delete("/quarantine/{item_id}")
def remove_quarantined_email(item_id: str):
    deleted = delete_quarantine_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Quarantined email not found.")
    return {"deleted": True, "id": item_id}


@app.get("/stats")
def get_stats():
    all_items = list_quarantined(status="all")
    return {
        **MODEL_STATS,
        "quarantine": {
            "total": len(all_items),
            "quarantined": sum(1 for r in all_items if r["status"] == "quarantined"),
            "released": sum(1 for r in all_items if r["status"] == "released"),
        },
    }


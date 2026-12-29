import csv
import os
import uuid
from datetime import datetime

QUARANTINE_FILE = "data/quarantine/quarantine.csv"
HEADERS = ["id", "timestamp", "label", "status", "email_text", "confidence"]


def _read_all_rows():
    if not os.path.exists(QUARANTINE_FILE):
        return []

    rows = []
    with open(QUARANTINE_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            rows.append(
                {
                    "id": row.get("id") or f"legacy-{idx}",
                    "timestamp": row.get("timestamp", ""),
                    "label": row.get("label", "spam"),
                    "status": row.get("status") or "quarantined",
                    "email_text": row.get("email_text", ""),
                    "confidence": float(row["confidence"])
                    if row.get("confidence") not in (None, "")
                    else None,
                }
            )
    return rows


def _write_all_rows(rows):
    os.makedirs(os.path.dirname(QUARANTINE_FILE), exist_ok=True)
    with open(QUARANTINE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "label": row["label"],
                    "status": row["status"],
                    "email_text": row["email_text"],
                    "confidence": ""
                    if row.get("confidence") is None
                    else f"{row['confidence']:.4f}",
                }
            )


def quarantine_email(email_text, label, confidence=None):
    rows = _read_all_rows()
    record = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": str(label),
        "status": "quarantined",
        "email_text": str(email_text),
        "confidence": float(confidence) if confidence is not None else None,
    }
    rows.append(record)
    _write_all_rows(rows)
    return record


def list_quarantined(status=None):
    rows = _read_all_rows()
    if status and status != "all":
        rows = [r for r in rows if r["status"] == status]
    return list(reversed(rows))


def update_quarantine_status(item_id, new_status):
    rows = _read_all_rows()
    updated = None
    for row in rows:
        if row["id"] == item_id:
            row["status"] = new_status
            updated = row
            break
    if updated is not None:
        _write_all_rows(rows)
    return updated


def delete_quarantine_item(item_id):
    rows = _read_all_rows()
    remaining = [r for r in rows if r["id"] != item_id]
    if len(remaining) == len(rows):
        return False
    _write_all_rows(remaining)
    return True


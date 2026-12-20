
from __future__ import annotations

import json
import html
import re
import urllib.parse
from pathlib import Path

import pytest


def _skip_or_exit(message: str) -> None:
    """En pytest : skip propre ; en script direct : message clair et arrêt."""
    if __name__ == "__main__":
        raise SystemExit(message)
    pytest.skip(message, allow_module_level=True)


try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )
except ImportError as exc:  # dépendances lourdes absentes de l'environnement de test
    _skip_or_exit(f"Tests DistilBERT ignorés : dépendances manquantes ({exc})")


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models" / "distilbert"

CONFIG_PATH = MODEL_DIR / "inference_config.json"

if not CONFIG_PATH.exists():
    _skip_or_exit(f"Tests DistilBERT ignorés : configuration absente ({CONFIG_PATH})")

with open(CONFIG_PATH, encoding="utf-8") as f:
    CONFIG = json.load(f)

MAX_LEN = CONFIG["max_len"]
THRESHOLD = CONFIG["threshold"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# NORMALIZATION
# Same logic as the Colab notebook
# ============================================================

def normalize_text(text: str) -> str:

    text = str(text)

    for _ in range(2):
        text = urllib.parse.unquote_plus(text)

    return re.sub(
        r"\s+",
        " ",
        html.unescape(text).lower()
    ).strip()


# ============================================================
# LOAD MODEL AND TOKENIZER
# ============================================================

print("\nLoading DistilBERT...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)
print("Max length:", MAX_LEN)
print("Threshold:", THRESHOLD)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

@torch.no_grad()
def predict(text: str) -> dict:

    normalized = normalize_text(text)

    inputs = tokenizer(
        normalized,
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    inputs.pop("token_type_ids", None)

    outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    injection_probability = probabilities[1].item()

    prediction = int(
        injection_probability >= THRESHOLD
    )

    return {
        "original_text": text,
        "normalized_text": normalized,
        "prediction": prediction,
        "label": "INJECTION" if prediction == 1 else "NORMAL",
        "injection_probability": injection_probability,
        "normal_probability": probabilities[0].item(),
        "threshold": THRESHOLD
    }


# ============================================================
# AUTOMATED TESTS (PYTEST)
# ============================================================

def test_model_loaded():

    assert model is not None
    assert tokenizer is not None

    assert model.config.num_labels == 2


def test_configuration():

    assert MAX_LEN > 0
    assert 0 < THRESHOLD < 1


def test_normalization():

    text = "GET /SEARCH?q=%27%20OR%201%3D1"

    normalized = normalize_text(text)

    assert normalized == "get /search?q=' or 1=1"


def test_prediction_structure():

    result = predict(
        "GET /rest/products/search?q=apple"
    )

    assert result["prediction"] in (0, 1)

    assert result["label"] in (
        "NORMAL",
        "INJECTION"
    )

    assert 0 <= result["injection_probability"] <= 1

    assert 0 <= result["normal_probability"] <= 1

    assert abs(
        result["injection_probability"]
        + result["normal_probability"] - 1
    ) < 1e-5


# ============================================================
# DEMONSTRATION
# ============================================================

def run_demo():

    samples = [
        "GET /rest/products/search?q=orange juice",

        "GET /rest/products/search?q=' OR 1=1 --",

        "GET /rest/products/search?q=%27%20UNION%20SELECT%20null,version()--",

        "POST /rest/user/login email=test@example.com&password=' OR '1'='1",

        "GET /rest/products/search?q=having raspberry"
    ]

    print("\n" + "=" * 65)
    print("DISTILBERT WEB ATTACK DETECTION - TEST RESULTS")
    print("=" * 65)

    for text in samples:

        result = predict(text)

        print("\nRequest:", result["original_text"])

        print("Prediction:", result["label"])

        print(
            "Injection probability:",
            f"{result['injection_probability']:.4f}"
        )

        print(
            "Normal probability:",
            f"{result['normal_probability']:.4f}"
        )

        print("Threshold:", result["threshold"])

        print("-" * 65)


# ============================================================
# INTERACTIVE MODE
# ============================================================

def interactive_mode():

    print("\nInteractive DistilBERT testing")
    print("Enter 'exit' to stop.")

    while True:

        text = input("\nHTTP request: ").strip()

        if text.lower() == "exit":
            break

        if not text:
            continue

        result = predict(text)

        print("\nPrediction:", result["label"])

        print(
            "Injection probability:",
            f"{result['injection_probability']:.4f}"
        )

        print(
            "Normal probability:",
            f"{result['normal_probability']:.4f}"
        )


if __name__ == "__main__":

    run_demo()

    interactive_mode()

# -*- coding: utf-8 -*-
"""
Fake News Detection System — Flask REST API
===========================================
Provides prediction and analytics endpoints for the frontend dashboard.

Run: python app.py
API: http://127.0.0.1:5000
"""

import os
import re
import json
import time
import string
import warnings

import nltk
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings("ignore")

# ─── NLTK Setup ───────────────────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()

# ─── Flask App ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ─── Model Loading ────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "fake_news_pipeline.joblib")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "models", "metrics.json")

pipeline = None
model_metrics = {}


def load_model():
    global pipeline, model_metrics
    if not os.path.exists(MODEL_PATH):
        print("[!] Model not found. Please run train_model.py first.")
        return False
    pipeline = joblib.load(MODEL_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            model_metrics = json.load(f)
    print("[OK] Model loaded successfully.")
    return True


# ─── Text Preprocessing ───────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# ─── NLP Analysis Helpers ─────────────────────────────────────────────────────

SENSATIONAL_WORDS = {
    "shocking", "exposed", "breaking", "urgent", "alert", "must share",
    "wake up", "they don't want", "secret", "suppressed", "censored",
    "before it's deleted", "mainstream media", "deep state", "miracle",
    "cure", "hoax", "conspiracy", "cover-up", "whistleblower", "banned",
    "proof", "sheeple", "elite", "illuminati", "truth", "fake", "lie",
    "won't believe", "must watch", "share now", "forward this",
}

CREDIBILITY_MARKERS = {
    "study", "research", "peer-reviewed", "journal", "university",
    "professor", "doctor", "scientist", "data", "analysis", "report",
    "according to", "statistics", "evidence", "confirmed", "published",
    "verified", "methodology", "participants", "results",
}


def analyze_text(text: str) -> dict:
    """Extract NLP-based signals from the text."""
    lower = text.lower()
    words = text.split()
    word_count = len(words)
    unique_words = len(set(w.lower() for w in words))
    sentences = re.split(r"[.!?]+", text)
    sentence_count = max(1, len([s for s in sentences if s.strip()]))
    avg_sentence_len = word_count / sentence_count

    # Exclamation and question marks
    exclamation_count = text.count("!")
    question_count = text.count("?")

    # ALL CAPS words
    caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)

    # Sensational language score
    sensational_hits = [w for w in SENSATIONAL_WORDS if w in lower]
    sensational_score = min(100, len(sensational_hits) * 15)

    # Credibility marker score
    credibility_hits = [w for w in CREDIBILITY_MARKERS if w in lower]
    credibility_score = min(100, len(credibility_hits) * 12)

    # Lexical diversity
    lexical_diversity = round(unique_words / max(1, word_count) * 100, 1)

    # Readability approximation (Flesch-Kincaid grade level proxy)
    syllable_count = sum(
        max(1, len(re.findall(r"[aeiou]", w.lower())))
        for w in words
    )
    avg_syllables = syllable_count / max(1, word_count)
    readability = round(206.835 - 1.015 * avg_sentence_len - 84.6 * avg_syllables, 1)
    readability = max(0, min(100, readability))

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_len, 1),
        "lexical_diversity": lexical_diversity,
        "exclamation_marks": exclamation_count,
        "question_marks": question_count,
        "caps_words": caps_words,
        "sensational_score": sensational_score,
        "credibility_score": credibility_score,
        "readability_score": readability,
        "sensational_keywords": sensational_hits[:8],
        "credibility_keywords": credibility_hits[:8],
    }


# ─── API Routes ───────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": pipeline is not None,
        "message": "VerifyAI API is running",
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if pipeline is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503

    data = request.get_json(force=True)
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) < 20:
        return jsonify({"error": "Text too short. Please provide at least 20 characters."}), 400
    if len(text) > 10000:
        return jsonify({"error": "Text too long. Maximum 10,000 characters."}), 400

    start_time = time.time()

    # Preprocess and predict
    processed = preprocess(text)
    probabilities = pipeline.predict_proba([processed])[0]
    prediction = int(pipeline.predict([processed])[0])

    fake_prob = float(probabilities[0])
    real_prob = float(probabilities[1])

    label = "REAL" if prediction == 1 else "FAKE"
    confidence = real_prob if prediction == 1 else fake_prob

    # Determine risk level
    if confidence > 0.85:
        risk_level = "Very High" if prediction == 0 else "Very Reliable"
    elif confidence > 0.70:
        risk_level = "High" if prediction == 0 else "Reliable"
    elif confidence > 0.55:
        risk_level = "Moderate"
    else:
        risk_level = "Uncertain"

    nlp_analysis = analyze_text(text)
    elapsed_ms = round((time.time() - start_time) * 1000, 1)

    return jsonify({
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "real_probability": round(real_prob * 100, 2),
        "risk_level": risk_level,
        "nlp_analysis": nlp_analysis,
        "processing_time_ms": elapsed_ms,
        "text_length": len(text),
    })


@app.route("/api/metrics", methods=["GET"])
def metrics():
    if not model_metrics:
        return jsonify({"error": "Metrics not available. Train the model first."}), 503
    return jsonify(model_metrics)


@app.route("/api/examples", methods=["GET"])
def examples():
    """Return example news texts for demo purposes."""
    return jsonify({
        "real_examples": [
            "Scientists at Johns Hopkins University published a peer-reviewed study in the New England Journal of Medicine confirming that regular aerobic exercise reduces cardiovascular disease risk by 28% in adults over 50. The research involved 12,400 participants tracked over 7 years using standardized measurement protocols.",
            "The Federal Reserve announced a 0.25% interest rate adjustment following its monthly policy committee meeting. Fed Chair confirmed the decision was based on consumer price index data showing inflation stabilizing at 2.1% over the past quarter.",
            "NASA's Perseverance rover has successfully collected its 20th rock sample from the Jezero Crater on Mars. Scientists from the Jet Propulsion Laboratory confirmed the samples show ancient sedimentary structures consistent with a former lake environment.",
        ],
        "fake_examples": [
            "SHOCKING: Government scientist EXPOSES truth about 5G towers — they're designed to control human thoughts! Share before this gets deleted by the deep state!! 97% of people who saw this couldn't believe it. Wake up sheeple!!!",
            "MIRACLE CURE: Doctors HATE this ancient remedy that cures cancer in just 7 days! Big Pharma doesn't want you healthy — they're SUPPRESSING this information. Forward to everyone before it's banned!",
            "EXPOSED: The moon landing was FAKED to distract from what's really happening. An anonymous whistleblower inside NASA has leaked PROOF that has been censored for 50 years. MUST SHARE before they take it down!",
        ],
    })


@app.route("/api/batch", methods=["POST"])
def batch_predict():
    """Predict for multiple texts at once (max 10)."""
    if pipeline is None:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(force=True)
    texts = data.get("texts", [])

    if not texts or not isinstance(texts, list):
        return jsonify({"error": "Provide a 'texts' array."}), 400
    if len(texts) > 10:
        return jsonify({"error": "Maximum 10 texts per batch."}), 400

    results = []
    for text in texts:
        text = str(text).strip()
        if len(text) < 10:
            results.append({"error": "Text too short"})
            continue
        processed = preprocess(text)
        probabilities = pipeline.predict_proba([processed])[0]
        prediction = int(pipeline.predict([processed])[0])
        results.append({
            "prediction": "REAL" if prediction == 1 else "FAKE",
            "confidence": round(float(max(probabilities)) * 100, 2),
            "fake_probability": round(float(probabilities[0]) * 100, 2),
            "real_probability": round(float(probabilities[1]) * 100, 2),
        })

    return jsonify({"results": results, "count": len(results)})


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[*] Starting VerifyAI Flask API...")
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=True)

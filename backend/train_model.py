# -*- coding: utf-8 -*-
"""
Fake News Detection System - Model Training Script
====================================================
Trains a Logistic Regression classifier using TF-IDF features.
Generates a realistic synthetic dataset and saves the trained pipeline.

Run: python train_model.py
"""

import os
import json
import random
import re
import string
import warnings
import numpy as np
import pandas as pd
import nltk
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─── NLTK Downloads ──────────────────────────────────────────────────────────
print("[*] Downloading NLTK resources...")
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()

# ─── Synthetic Data Generation ───────────────────────────────────────────────

REAL_TEMPLATES = [
    "Scientists at {university} published a peer-reviewed study in {journal} confirming that {finding}. The research involved {n} participants over {years} years.",
    "According to official data released by the {agency}, {statistic}. Experts from {university} verified the findings.",
    "The {government} announced new policies on {topic} after months of deliberation. {official}, spokesperson for the department, confirmed the decision.",
    "A new report by {organization} highlights the importance of {topic} in addressing {issue}. The analysis is based on data from over {n} countries.",
    "Researchers have discovered that {finding}, according to a study published in {journal}. The peer-reviewed paper was co-authored by teams from three universities.",
    "{company} released its quarterly earnings report showing {statistic}, in line with analyst expectations of {expected}.",
    "Health authorities in {country} confirmed {n} new cases of {disease}, bringing the total to {total}. Officials urge citizens to follow safety protocols.",
    "The Supreme Court ruled {decision} in a landmark case that could affect millions of citizens across the country.",
    "Climate scientists at {university} have measured record levels of {metric}, publishing their findings in the journal {journal}.",
    "Global leaders gathered at the {summit} to discuss strategies for {topic}. The summit resulted in {outcome}, according to official statements.",
]

FAKE_TEMPLATES = [
    "SHOCKING: {celebrity} secretly {action} — mainstream media won't tell you THIS! Share before it's deleted!",
    "EXPOSED: The government is hiding the TRUTH about {topic}. Insiders reveal {conspiracy}. Wake up sheeple!",
    "You won't BELIEVE what {politician} just did — {outrageous_claim}. This is the END of {institution}!",
    "BREAKING: Scientists SILENCED after discovering that {pseudoscience}. Big {industry} doesn't want you to know!",
    "100% PROOF that {conspiracy_theory}. The evidence has been suppressed for {years} years! MUST SHARE!",
    "MIRACLE CURE: Doctors HATE this {remedy} that cures {disease} in just {days} days! They don't want you healthy!",
    "ALERT: {alien_claim} confirmed by anonymous whistleblower. Government cover-up exposed!",
    "They're putting {chemical} in {food_item} to control the population. Here's the proof they're trying to hide!",
    "SECRET VIDEO shows {politician} admitting to {crime}. Why isn't the media reporting this??",
    "URGENT: Forward this to everyone you know! {scam_claim} — your {asset} is at risk! Act NOW!",
]

UNIVERSITIES = ["MIT", "Stanford", "Harvard", "Oxford", "Cambridge", "Johns Hopkins", "UCLA"]
JOURNALS = ["Nature", "Science", "The Lancet", "NEJM", "Cell", "JAMA", "PNAS"]
AGENCIES = ["WHO", "CDC", "NIH", "EPA", "FDA", "NASA", "NOAA"]
GOVERNMENTS = ["U.S. Department of Health", "Ministry of Science", "Federal Reserve", "European Commission"]
ORGANIZATIONS = ["World Bank", "IMF", "UN", "OECD", "Amnesty International", "WHO"]
COMPANIES = ["Apple", "Microsoft", "Google", "Amazon", "Tesla", "Meta"]
COUNTRIES = ["Germany", "Japan", "Canada", "Australia", "France", "South Korea"]
OFFICIALS = ["Dr. Sarah Chen", "Prof. James Wilson", "Director Maria Lopez", "Commissioner Robert Hayes"]
SUMMITS = ["G20 Summit", "COP29", "UN Climate Conference", "World Economic Forum"]
CELEBRITIES = ["A-list actor", "Pop star", "Famous athlete", "Tech billionaire"]
POLITICIANS = ["the senator", "the governor", "the minister", "the president"]
INDUSTRIES = ["Pharma", "Food", "Tech", "Medical", "Chemical"]
INSTITUTIONS = ["Democracy", "The Free Press", "Science", "Healthcare"]

FINDINGS = [
    "regular exercise reduces cardiovascular disease risk by 30%",
    "Mediterranean diet improves cognitive function in elderly populations",
    "early childhood education significantly boosts lifetime earnings",
    "air quality has improved in major cities over the past decade",
    "renewable energy costs have dropped 89% since 2010",
]

CONSPIRACY_THEORIES = [
    "the moon landing was staged to distract from global events",
    "5G towers are being used to control human thoughts",
    "vaccines contain microchips for population surveillance",
    "the Earth is actually flat and space agencies are lying",
    "chemtrails are being used for weather modification",
]

PSEUDOSCIENCES = [
    "drinking bleach cures autoimmune diseases",
    "essential oils can reverse cancer",
    "magnets can cure diabetes by realigning blood cells",
    "raw water is healthier than treated water",
    "colloidal silver eliminates all viruses",
]


def fill_template(template: str, is_real: bool) -> str:
    """Fill a news template with random plausible values."""
    replacements = {
        "{university}": random.choice(UNIVERSITIES),
        "{journal}": random.choice(JOURNALS),
        "{agency}": random.choice(AGENCIES),
        "{government}": random.choice(GOVERNMENTS),
        "{organization}": random.choice(ORGANIZATIONS),
        "{company}": random.choice(COMPANIES),
        "{country}": random.choice(COUNTRIES),
        "{official}": random.choice(OFFICIALS),
        "{summit}": random.choice(SUMMITS),
        "{celebrity}": random.choice(CELEBRITIES),
        "{politician}": random.choice(POLITICIANS),
        "{industry}": random.choice(INDUSTRIES),
        "{institution}": random.choice(INSTITUTIONS),
        "{finding}": random.choice(FINDINGS),
        "{conspiracy}": "damning information about the global elite",
        "{conspiracy_theory}": random.choice(CONSPIRACY_THEORIES),
        "{pseudoscience}": random.choice(PSEUDOSCIENCES),
        "{outrageous_claim}": "sold all national assets to foreign powers",
        "{topic}": random.choice(["climate change", "healthcare reform", "education policy", "economic inequality"]),
        "{issue}": random.choice(["global poverty", "climate change", "public health", "food security"]),
        "{statistic}": f"revenues grew by {random.randint(5,25)}% year-over-year",
        "{expected}": f"{random.randint(3,20)}% growth",
        "{metric}": random.choice(["CO₂ concentrations", "ocean temperatures", "sea level rise"]),
        "{disease}": random.choice(["respiratory illness", "seasonal flu", "viral outbreak"]),
        "{n}": str(random.randint(500, 50000)),
        "{years}": str(random.randint(2, 10)),
        "{total}": str(random.randint(1000, 500000)),
        "{days}": str(random.randint(3, 14)),
        "{remedy}": random.choice(["herbal tea", "household spice", "ancient remedy"]),
        "{chemical}": random.choice(["fluoride", "lithium", "sodium", "aluminum"]),
        "{food_item}": random.choice(["tap water", "processed food", "vaccines", "chemtrails"]),
        "{alien_claim}": "Alien spacecraft over major city",
        "{scam_claim}": "Your bank account will be frozen tomorrow",
        "{asset}": random.choice(["savings", "social security", "retirement fund"]),
        "{action}": random.choice(["faked their death", "joined a secret society", "confessed to a crime"]),
        "{decision}": "unanimously in favor of expanding civil rights protections",
        "{outcome}": "a binding agreement on emissions reductions",
    }
    text = template
    for key, val in replacements.items():
        text = text.replace(key, val)
    return text


def generate_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """Generate a balanced dataset of real and fake news articles."""
    print(f"[*] Generating {n_samples} synthetic news samples...")

    records = []
    half = n_samples // 2

    for _ in range(half):
        template = random.choice(REAL_TEMPLATES)
        text = fill_template(template, is_real=True)
        # Add realistic length variation
        extra = random.choice([
            " The findings were independently verified by multiple research institutions.",
            " Experts recommend consulting official sources for more information.",
            " The data was collected using standardized methodology approved by the committee.",
            " Further studies are planned to explore long-term implications.",
            " The results are consistent with previous peer-reviewed research in this field.",
        ])
        records.append({"text": text + extra, "label": 1})  # 1 = Real

    for _ in range(half):
        template = random.choice(FAKE_TEMPLATES)
        text = fill_template(template, is_real=False)
        extra = random.choice([
            " SHARE THIS NOW before the deep state removes it!!!",
            " The mainstream media is LYING to you about this.",
            " This has been CENSORED on all major platforms — spread the truth!",
            " Watch the full video they don't want you to see at [LINK REMOVED].",
            " 97% of people who read this were SHOCKED. Are you one of them?",
        ])
        records.append({"text": text + extra, "label": 0})  # 0 = Fake

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[OK] Dataset generated: {len(df)} samples ({half} real, {half} fake)")
    return df


# ─── Text Preprocessing ───────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """Clean and normalize text for NLP."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"<.*?>", " ", text)                     # remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)                  # keep only letters
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# ─── Model Training ───────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame):
    """Train Logistic Regression on TF-IDF features and evaluate performance."""
    print("\n[*] Preprocessing text...")
    df["processed"] = df["text"].apply(preprocess)

    X = df["processed"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[*] Training pipeline (TF-IDF + Logistic Regression)...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    # ── Metrics ──
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Cross-validation
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    print("\n[RESULTS] Model Performance:")
    print(f"   Accuracy  : {acc:.4f}")
    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"   F1 Score  : {f1:.4f}")
    print(f"   CV Mean   : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Fake', 'Real'])}")

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "cv_mean": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    return pipeline, metrics


# ─── Save Artifacts ───────────────────────────────────────────────────────────

def save_artifacts(pipeline, metrics: dict):
    """Persist model pipeline and metrics to disk."""
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "fake_news_pipeline.joblib")
    metrics_path = os.path.join(models_dir, "metrics.json")

    joblib.dump(pipeline, model_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[SAVED] Model saved -> {model_path}")
    print(f"[SAVED] Metrics saved -> {metrics_path}")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    df = generate_dataset(n_samples=3000)
    pipeline, metrics = train_and_evaluate(df)
    save_artifacts(pipeline, metrics)

    print("\n[DONE] Training complete! You can now start the Flask API with: python app.py")

# 🔍 VerifyAI — Fake News Detection System

An AI-powered full-stack project that classifies news articles and social media posts as **Real** or **Fake** using NLP and Machine Learning.

---

## 🚀 Tech Stack

| Layer        | Technology                                  |
|--------------|---------------------------------------------|
| ML Model     | Scikit-learn (Logistic Regression + TF-IDF) |
| NLP          | NLTK (tokenization, stopwords, stemming)    |
| Backend API  | Python + Flask + Flask-CORS                 |
| Frontend     | HTML5 + CSS3 + Vanilla JS + Chart.js        |
| Data         | Synthetic dataset (realistic patterns)      |

---

## 📁 Project Structure

```
fake-news-detector/
├── backend/
│   ├── app.py              ← Flask REST API
│   ├── train_model.py      ← ML training script
│   ├── requirements.txt    ← Python dependencies
│   └── models/             ← Saved model artifacts (auto-created)
├── frontend/
│   ├── index.html          ← Main UI dashboard
│   ├── style.css           ← Styling
│   └── app.js              ← Frontend logic & API calls
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```

### 3. Start the Flask API
```bash
python app.py
```
> API runs at: http://127.0.0.1:5000

### 4. Open the Frontend
Open `frontend/index.html` in your browser (or use Live Server in VS Code).

---

## 🎯 Features

- ✅ Real-time fake news classification
- ✅ Confidence score with probability breakdown
- ✅ Word-cloud style keyword highlighting
- ✅ NLP metrics: readability, sentiment cues, source reliability
- ✅ Model performance dashboard (accuracy, precision, recall, F1)
- ✅ History log of analyzed articles
- ✅ Responsive dark-themed UI

---

## 📊 ML Pipeline

```
Raw Text → Preprocessing (lowercase, stopword removal, stemming)
        → TF-IDF Vectorization (10,000 features, unigrams+bigrams)
        → Logistic Regression Classifier
        → Probability Score → Real / Fake Label
```

---

## 🎓 Academic Use

This project demonstrates:
- **NLP**: Text preprocessing, TF-IDF feature extraction
- **ML**: Binary classification, model evaluation
- **Data Analysis**: EDA, confusion matrix, feature importance
- **Web Dev**: REST API, AJAX, responsive UI

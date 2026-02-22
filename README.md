# 🎬 IMDB Sentiment Analysis App

A Machine Learning web application built using **Streamlit** that analyzes movie reviews and predicts whether the sentiment is:

😊 Positive
😠 Negative

The model uses **TF-IDF Vectorization + Naive Bayes** for text classification.

---

## 🚀 Features

✅ Upload your own IMDB CSV dataset
✅ Automatic preprocessing of sentiments
✅ Model training in real-time
✅ Accuracy display
✅ Confusion Matrix visualization
✅ Live review sentiment prediction

---

## 🛠️ Tech Stack

* Python
* Streamlit
* Pandas
* Scikit-learn
* Seaborn
* Matplotlib

---

## 🧠 Machine Learning Model

This app uses:

* **TF-IDF Vectorizer** → Converts text into numerical features
* **Multinomial Naive Bayes** → Classifies sentiment

Pipeline:

Text → TF-IDF → Naive Bayes → Prediction

---

## 📂 Project Structure

IMDB-Sentiment-App/
│── app.py        # Streamlit app
│── README.md     # Documentation

---

## 📄 Dataset Format

Upload a CSV file containing:

* review → Text review
* sentiment → positive / negative

Example:

review,sentiment
"Great movie!",positive
"Very boring film",negative

---

## ▶️ Run Locally

### 1️⃣ Install Dependencies

```bash id="b1k39f"
pip install streamlit pandas scikit-learn matplotlib seaborn
```

---

### 2️⃣ Run the App

```bash id="s7d2xf"
streamlit run app.py
```

---

### 3️⃣ Open in Browser

Streamlit will generate:

[http://localhost:8501](http://localhost:8501)

---

## 🎮 How It Works

1. Upload IMDB dataset CSV
2. Model trains automatically
3. Accuracy is displayed
4. Confusion Matrix is generated
5. Enter your own review
6. Get sentiment prediction

---

## 📊 Output Includes

* Model Accuracy
* Confusion Matrix
* Custom Review Prediction

---

## 🎯 Learning Outcomes

This project demonstrates:

* Text preprocessing
* TF-IDF feature extraction
* Naive Bayes classification
* Model evaluation
* Interactive ML deployment

---

## 📸 Future Improvements

* Add model download option
* Support multi-class sentiment
* Add probability confidence
* Deploy on Streamlit Cloud
* Use larger IMDB dataset

---

## 👨‍💻 Author

Yash Tripathi

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="IMDB Sentiment Analysis",page_icon="",layout="centered")
st.title(" IMDB Sentiment Analysis")
uploaded_file=st.file_uploader("Upload IMDB Dataset CSV",type="csv")

if uploaded_file:
    df=pd.read_csv(uploaded_file,encoding="ISO-8859-1")
    df["sentiment"]=df["sentiment"].map({"positive":1,"negative":0})
    st.subheader("Dataset Preview")
    st.dataframe(df.head(),use_container_width=True)

    X_train,X_test,y_train,y_test=train_test_split(df["review"],df["sentiment"],test_size=0.2,random_state=42,stratify=df["sentiment"])
    tfidf=TfidfVectorizer(stop_words="english",max_features=5000)
    X_train_tfidf=tfidf.fit_transform(X_train)
    X_test_tfidf=tfidf.transform(X_test)

    nb=MultinomialNB()
    nb.fit(X_train_tfidf,y_train)
    y_pred=nb.predict(X_test_tfidf)
    acc=accuracy_score(y_test,y_pred)
    st.info(f"Model Accuracy: {acc*100:.2f}%")

    fig,ax=plt.subplots()
    sns.heatmap(confusion_matrix(y_test,y_pred),annot=True,fmt="d",cmap="mako",ax=ax)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)

    st.subheader("Test a Review")
    user_review=st.text_input("Enter Review Text")
    if user_review.strip()!="":
        vec=tfidf.transform([user_review])
        pred=nb.predict(vec)[0]
        if pred==1:
            st.success("Sentiment: Positive ")
        else:
            st.error("Sentiment: Negative ")
else:
    st.warning("Upload a CSV file with 'review' and 'sentiment' columns")

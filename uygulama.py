import re
import gradio as gr
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

def temizle_metin(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def modelleri_egit(csv_yolu="turkish_movie_sentiment_dataset.csv"):
    df = pd.read_csv(csv_yolu)
    df["puan_num"] = pd.to_numeric(
        df["point"].astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce"
    )
    df = df[df["puan_num"].notna() & ((df["puan_num"] >= 4.0) | (df["puan_num"] <= 2.0))].copy()
    df["duygu"] = (df["puan_num"] >= 4.0).astype(int)
    df["temiz_yorum"] = df["comment"].apply(temizle_metin)
    df = df[df["temiz_yorum"].str.len() > 0].drop_duplicates(subset=["temiz_yorum"]).copy()

    X_train, _, y_train, _ = train_test_split(
        df["temiz_yorum"], df["duygu"], test_size=0.2, random_state=42, stratify=df["duygu"]
    )

    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)),
        ("clf", MultinomialNB(alpha=1.0))
    ])
    svc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)),
        ("clf", LinearSVC(C=1.0, random_state=42))
    ])

    nb_pipe.fit(X_train, y_train)
    svc_pipe.fit(X_train, y_train)
    return nb_pipe, svc_pipe

nb_model, svc_model = modelleri_egit()

def duygu_tahmin_et(yorum):
    if not yorum or not yorum.strip():
        return "Lütfen bir film yorumu girin.", "Lütfen bir film yorumu girin."

    temiz = temizle_metin(yorum)
    nb_sonuc = "Olumlu (1)" if nb_model.predict([temiz])[0] == 1 else "Olumsuz (0)"
    svc_sonuc = "Olumlu (1)" if svc_model.predict([temiz])[0] == 1 else "Olumsuz (0)"
    return nb_sonuc, svc_sonuc

arayuz = gr.Interface(
    fn=duygu_tahmin_et,
    inputs=gr.Textbox(
        lines=3,
        label="Film Yorumu",
        placeholder="Örneğin: Konusu akıcıydı ama sonu biraz aceleye gelmişti..."
    ),
    outputs=[
        gr.Textbox(label="MultinomialNB Tahmini"),
        gr.Textbox(label="LinearSVC Tahmini")
    ],
    title="Türkçe Film Yorumları Duygu Analizi Uygulaması",
    description="Yeni bir Türkçe film yorumu girerek MultinomialNB ve LinearSVC modellerinin tahminlerini karşılaştırabilirsiniz."
)

if __name__ == "__main__":
    arayuz.launch()
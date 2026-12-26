import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Veri setini yükle
df = pd.read_csv("turkish_movie_sentiment_dataset.csv")

# Puan sütununu ("5,0" -> 5.0) sayısal float değerine çevir
df["puan_num"] = pd.to_numeric(
    df["point"].astype(str).str.replace(",", ".", regex=False).str.strip(),
    errors="coerce"
)

# İkili duygu etiketi oluştur: >= 4.0 Olumlu (1), <= 2.0 Olumsuz (0), arası hariç
def etiketle(p):
    if pd.isna(p):
        return np.nan
    if p >= 4.0:
        return 1
    elif p <= 2.0:
        return 0
    else:
        return np.nan

df["duygu"] = df["puan_num"].apply(etiketle)
df_ikili = df.dropna(subset=["comment", "duygu"]).copy()
df_ikili["duygu"] = df_ikili["duygu"].astype(int)

# Yorum metnini temel temizle ve boş/tekrarlayan kayıtları incele
def temel_temizlik(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

df_ikili["temiz_yorum"] = df_ikili["comment"].apply(temel_temizlik)
df_ikili = df_ikili[df_ikili["temiz_yorum"].str.len() > 0].copy()

tekrar_sayisi = df_ikili.duplicated(subset=["temiz_yorum"]).sum()
print("İkili sınıflandırma için satır sayısı:", len(df_ikili))
print("Tekrarlayan temiz yorum sayısı:", tekrar_sayisi)

# Tekrarlayan yorumları çıkararak daha temiz bir değerlendirme seti oluşturalım 
df_ikili = df_ikili.drop_duplicates(subset=["temiz_yorum"]).copy()
print("Tekrarlar çıkarıldıktan sonraki satır sayısı:", len(df_ikili))

dagilim = df_ikili["duygu"].value_counts().sort_index()
print("\nSınıf dağılımı (0: Olumsuz, 1: Olumlu):\n", dagilim)

# Görsel 1: Sınıf Dağılımı
plt.figure(figsize=(6, 4))
etiket_adlari = ["Olumsuz (0)", "Olumlu (1)"]
plt.bar(etiket_adlari, [dagilim.get(0, 0), dagilim.get(1, 0)], color=["#e74c3c", "#2ecc71"])
plt.title("Sınıf Dağılımı (Temizlenmiş Veri Seti)")
plt.ylabel("Yorum Sayısı")
plt.tight_layout()
plt.savefig("sinif_dagilimi.png", dpi=300)
plt.close()

# 2. Eğitim ve Test Ayrımı (%80 Eğitim, %20 Test)
X = df_ikili["temiz_yorum"]
y = df_ikili["duygu"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Sızıntısız Pipeline Modelleri
nb_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2
    )),
    ("clf", MultinomialNB(alpha=1.0))
])

svc_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2
    )),
    ("clf", LinearSVC(C=1.0, random_state=42))
])

# 4. Eğitim seti üzerinde 5-katlı çapraz doğrulama
for ad, pipe in [("MultinomialNB", nb_pipe), ("LinearSVC", svc_pipe)]:
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_weighted")
    print(f"\n{ad} - 5-Katlı CV F1 (weighted): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 5. Nihai Eğitim ve Test Seti Değerlendirmesi
sonuclar = []
modeller = {"MultinomialNB": nb_pipe, "LinearSVC": svc_pipe}

for ad, pipe in modeller.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    sonuclar.append({
        "Model": ad,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4)
    })

    print(f"\n=== {ad} Test Seti Sonuçları ===")
    print(classification_report(
        y_test, y_pred, target_names=["Olumsuz (0)", "Olumlu (1)"], digits=4, zero_division=0
    ))

    # Görsel 2 & 3: Karışıklık Matrisleri
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Olumsuz", "Olumlu"])
    disp.plot(cmap="Blues")
    plt.title(f"{ad} - Karışıklık Matrisi")
    plt.tight_layout()
    plt.savefig(f"cm_{ad.lower()}.png", dpi=300)
    plt.close()

sonuc_df = pd.DataFrame(sonuclar)
print("\nModel Karşılaştırma Tablosu:\n", sonuc_df.to_string(index=False))

# Görsel 4: Modeller Arası Başarım Karşılaştırması
metrik_sutunlari = ["Accuracy", "Precision", "Recall", "F1"]
x_idx = np.arange(len(metrik_sutunlari))
genislik = 0.35

nb_degerler = sonuc_df.loc[sonuc_df["Model"] == "MultinomialNB", metrik_sutunlari].values.flatten()
svc_degerler = sonuc_df.loc[sonuc_df["Model"] == "LinearSVC", metrik_sutunlari].values.flatten()

plt.figure(figsize=(7, 4.5))
plt.bar(x_idx - genislik/2, nb_degerler, width=genislik, label="MultinomialNB")
plt.bar(x_idx + genislik/2, svc_degerler, width=genislik, label="LinearSVC")
plt.xticks(x_idx, metrik_sutunlari)
plt.ylim(0, 1.05)
plt.ylabel("Skor")
plt.title("MultinomialNB vs. LinearSVC Test Başarımı")
plt.legend()
plt.tight_layout()
plt.savefig("model_karsilastirma.png", dpi=300)
plt.close()

# 6. Yeni Yorum Tahmini
deneme_yorumlar = [
    "Oyunculuklar ve senaryo harikaydı, kesinlikle izlenmeli.",
    "Tam bir zaman kaybıydı, ilk yarısında sıkılıp kapattım."
]
for yrm in deneme_yorumlar:
    temiz = temel_temizlik(yrm)
    nb_t = "Olumlu" if nb_pipe.predict([temiz])[0] == 1 else "Olumsuz"
    svc_t = "Olumlu" if svc_pipe.predict([temiz])[0] == 1 else "Olumsuz"
    print(f"\nYorum: {yrm}\n  -> MultinomialNB: {nb_t} | LinearSVC: {svc_t}")
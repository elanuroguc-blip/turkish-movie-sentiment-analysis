import pandas as pd

# Dosya yolunu kendi proje klasöründeki konuma göre güncelle
dosya_yolu = "turkish_movie_sentiment_dataset.csv"

# Farklı ayraç/encoding ihtimaline karşı önce standart okuma deneyelim
df = pd.read_csv(dosya_yolu)

print("Boyut (satır, sütun):", df.shape)
print("Sütunlar:", df.columns.tolist())
print("\nİlk 8 satır:\n", df.head(8))
print("\nEksik değer sayıları:\n", df.isna().sum())
print("\npoint sütunundaki benzersiz değerler (ilk 25):\n", df["point"].value_counts(dropna=False).head(25))
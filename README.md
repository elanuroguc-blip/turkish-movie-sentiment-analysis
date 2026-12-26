# Türkçe Film Yorumları Duygu Analizi Projesi


## 1. Proje Özeti
Bu projede, Türkçe film yorumlarının **olumlu (1)** veya **olumsuz (0)** olarak otomatik sınıflandırılması amaçlanmıştır. Metin verileri **TF-IDF (Term Frequency-Inverse Document Frequency)** yöntemi ile sayısallaştırılmış ve iki farklı makine öğrenmesi yaklaşımı olan **Multinomial Naive Bayes (`MultinomialNB`)** ile **Linear Support Vector Classification (`LinearSVC`)** algoritmaları aynı deney düzeneğinde karşılaştırılmıştır. Ayrıca kullanıcının yeni film yorumları girerek her iki modelin tahminini anlık görebildiği etkileşimli bir **Gradio** web arayüzü geliştirilmiştir.


## 2. Proje Klasör Yapısı

* `turkish_movie_sentiment_dataset.csv`: Projede kullanılan Türkçe film yorumları veri seti.
* `kesif.py`: Veri setinin boyutunu, sütun isimlerini, eksik değerleri ve puan dağılımını inceleyen ilk keşif kodu.
* `egitim_ve_degerlendirme.py`: Veri temizleme, ikili etiketleme, eğitim/test ayrımı (`%80` eğitim, `%20` test, `random_state=42`), 5-katlı çapraz doğrulama, model eğitimi, başarım metrikleri ve görselleri (`sinif_dagilimi.png`, `cm_multinomialnb.png`, `cm_linearsvc.png`, `model_karsilastirma.png`) üreten ana deney kodu.
* `uygulama.py`: Kullanıcının tarayıcı üzerinden yeni film yorumu girerek `MultinomialNB` ve `LinearSVC` tahminlerini karşılaştırabildiği etkileşimli Gradio uygulaması.

## 3. Veri Seti Bilgisi ve Ön İşleme Özeti
* **Veri Seti:** Türk Filmi Duygu Analizi Veri Seti (`turkish_movie_sentiment_dataset.csv`)
* **Lisans:** CC0 1.0 Public Domain (Kamu Malı)
* **Ham Veri Boyutu:** 83.227 satır, 3 sütun (`comment`, `film_name`, `point`)
*  Creative Commons, "CC0 1.0 Universal (CC0 1.0) Public Domain Dedication," Creative Commons. [Çevrimiçi]. Lisans koşullarına uygun erişim bağlantısı. Erişilebilir: https://creativecommons.org/publicdomain/zero/1.0/
* **Etiketleme ve Temizlik:**
  * `point >= 4.0` olan yorumlar **Olumlu (1)**, `point <= 2.0` olan yorumlar **Olumsuz (0)** olarak etiketlenmiş; ara puanlar (`2.0 < point < 4.0`) hariç tutulmuştur.
  * Küçük harfe çevirme ve fazla boşluk temizliği sonrası tespit edilen 175 tekrarlayan yorum çıkarılarak **56.724** benzersiz kayıt (**42.914 Olumlu**, **13.810 Olumsuz**) elde edilmiştir.
  * Veri sızıntısını önlemek amacıyla `TfidfVectorizer` yalnızca eğitim verisine (`fit`) uygulanmıştır.


## 4. Gereksinimler ve Kurulum

```bash
# 1. Gerekli kütüphaneleri kur
pip install -r requirements.txt

# 2. Veri setini incele (boyut, sütunlar, eksik değer ve puan dağılımı)
python kesif.py

# 3. Modelleri eğit, 5-katlı CV ve test metriklerini hesapla, görselleri (.png) oluştur
python egitim_ve_degerlendirme.py

# 4. Etkileşimli Gradio web arayüzünü başlat
python uygulama.py
```

### Özet Test Sonuçları

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | 5-Katlı CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MultinomialNB** | 0.8948 | 0.8961 | 0.8948 | 0.8877 | 0.8762 |
| **LinearSVC** | **0.8964** | 0.8940 | **0.8964** | **0.8945** | **0.8917** |

## 5. Görseller
![Sınıf Dağılımı](sinif_dagilimi.png)
![Model Karşılaştırması](model_karsilastirma.png)
![LinearSVC Karışıklık Matrisi](cm_linearsvc.png)
![MultinomialNB Karışıklık Matrisi](cm_multinomialnb.png)

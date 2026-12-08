[🇬🇧 English version](README.md)

# Yemek Tanıma CNN (Food-101) ve Tkinter Arayüzü

Yemek fotoğraflarını **Food-101 veri setindeki 101 sınıfa** ayırmak için sıfırdan eğitilmiş hafif bir evrişimli sinir ağı (CNN) ve küçük bir Tkinter masaüstü uygulaması: bir görsel seçilir, tahmin edilen yemek ve modelin güveni gösterilir.

Yaz stajı sırasında (Haziran–Temmuz 2025) TensorFlow / Keras ile geliştirildi.

![Arayüz örneği](screenshots/gui-demo.png)

## Model

Giriş 224×224×3 (pikseller 0–1 aralığına ölçeklenir):

`Conv2D(16) → MaxPool → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64, ReLU) → Dense(101, softmax)`

Yaklaşık 2,8 milyon parametre. Adam optimizer, categorical cross-entropy, batch boyutu 32, 20 epoch, CPU üzerinde eğitim. Veri artırma, dropout ve önceden eğitilmiş ağırlık kullanılmadı.

## Veri seti

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard ve ark., ETH Zürich): 101 sınıf × 1.000 görsel = 101.000 görsel.

- Veri seti bu depoda **yok** (yaklaşık 4,8 GB; fotoğraflar Foodspotting kullanıcılarına ait ve o sitenin koşullarına tabi). Resmi sayfadan indirebilirsiniz.
- Resmi train/test bölünme dosyaları kullanılmadı. 101.000 görselin tamamı sınıf klasörlerinden okundu ve Keras `validation_split=0.2` ile rastgele %80 / %20 ayrıldı (yaklaşık 80.800 eğitim, 20.200 doğrulama).

## Sonuçlar

`results/` içindeki kayıtlı eğitim grafiklerinden okunan değerler (20 epoch):

| Ölçüt | Değer |
|---|---|
| Son eğitim doğruluğu | ≈ %94 |
| Son doğrulama doğruluğu | ≈ %10 (eğitimin başında, 3. epoch civarında en fazla ≈ %17) |
| Doğrulama kaybı | en düşük ≈ 3,6 (2. epoch), 20. epoch'ta ≈ 18 |
| Rastgele tahmin düzeyi (101 sınıf) | ≈ %1 |

![Doğruluk](results/train_accuracy.png) ![Kayıp](results/train_loss.png)

### Bu sayılar nasıl okunmalı

- Bu **güçlü bir aşırı öğrenme (overfitting)** örneği: model eğitim görsellerini ezberliyor, doğrulama doğruluğu kullanılabilir düzeyden uzak (rastgele tahminden yaklaşık on kat iyi ama hâlâ düşük).
- Arayüz, softmax'ın en yüksek olasılığını gösterir. Tek bir görselde %99 gibi yüksek bir değer, özellikle o görsel eğitim verisinde yer aldıysa, **doğruluk ölçümü değildir**.
- Resmi Food-101 test bölünmesinde bir değerlendirme yapılmadı.

İyileştirme fikirleri: veri artırma, dropout / ağırlık cezası, daha derin bir ağ, önceden eğitilmiş modelden transfer öğrenme (örneğin MobileNetV2 veya EfficientNet), GPU'da eğitim ve resmi test bölünmesinde değerlendirme.

## Proje yapısı

```
train_model.py     veri akışlarını kurar, CNN'i eğitir, model.h5 ve grafikleri kaydeder
gui_app.py         Tkinter uygulaması: görsel seç, tahmin edilen sınıfı ve güveni gör
model.h5           eğitilmiş ağırlıklar (optimizer durumu olmadan kaydedildi)
classes.txt        101 sınıf adı (alfabetik, model çıkışıyla aynı sırada)
results/           eğitim doğruluk ve kayıp grafikleri
requirements.txt
```

## Kurulum

Python 3.10 ve TensorFlow 2.19.0 ile geliştirildi.

```bash
pip install -r requirements.txt
python gui_app.py
```

`gui_app.py` aynı klasörde `model.h5` bekler. Tkinter, standart Python kurulumuyla gelir.

Yeniden eğitmek için Food-101'i indirip sınıf klasörlerini `Dataset/images/<sinif_adi>/` altına koyun ve çalıştırın:

```bash
python train_model.py
```

## Yapay zeka kullanımı

Bu dokümantasyonun yazımında yapay zeka asistanlarından yararlanılmıştır. Model, eğitim ve sonuçlar bana aittir ve yukarıdaki sınırlılıklarla birlikte ölçüldüğü haliyle sunulmuştur.

## Yazar

Şeydanur Kurbetoğlu, Bilgisayar Mühendisliği mezunu, Bitlis Eren Üniversitesi

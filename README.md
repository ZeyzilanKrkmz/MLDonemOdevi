# BMM4111 - Bir veri kümesi, üç problem

Bu klasör, Balıkesir Üniversitesi BMM4111 dönem ödevi için **çalıştırılabilir kod başlangıcıdır**. Resmî teslimde el yazısı rapor, taranmış tek PDF, kâğıt asılları ve erişilebilir GitHub deposu ayrıca gereklidir.

## Veri ve hedefler

- Kaynak: [ggplot2 `diamonds` açıklaması](https://ggplot2.tidyverse.org/reference/diamonds.html); kullanılan CSV [seaborn-data deposu](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv). Veri açık kaynaklıdır; indirilmiş `diamonds.csv` bu klasördedir.
- Gözlem: tek bir elmas. Ham veride 53.940 satır, 10 sütun. Tıpatıp aynı 146 satır bölmeden önce çıkarıldığı için modelleme 53.794 satırda yapılır; ayrı fiziksel elmaslar da aynı ölçümleri paylaşabilir, bu nedenle bu bir deney tasarımı tercihidir.
- Ortak girdiler (8): `carat`, `color`, `clarity`, `depth`, `table`, `x`, `y`, `z`.
- Sınıflandırma: `cut` (beş kategorili kesim kalitesi). Regresyon: `price` (USD cinsinden sürekli sayısal fiyat). Kümeleme: hiçbir hedef olmadan ortak sekiz girdi.
- `cut` ve `price` hiçbir görevin girdi sütunlarında bulunmaz. `depth` fiziksel boyutlardan hesaplanan bir özelliktir, hedeflerden türetilmemiştir.

## Çalıştırma

Python 3.10+ ve `requirements.txt` paketleri gerekir.

```bash
python -m pip install -r requirements.txt
python diamonds_ml.py
```

Aynı klasördeki `diamonds_ml.ipynb` dosyasını Google Colab'de kullanmak için `diamonds.csv` dosyasını da Colab çalışma dizinine yükleyin. Not defterinin hücreleri sırayla çalıştırılır. Çalıştırmanın sonunda tablolar ve grafikler `results/` altına yazılır. CPU'da birkaç dakika sürebilir.

## Deney tasarımı

1. Verideki 146 tam kopya satır ayrımdan önce çıkarılır; böylece aynısı hem eğitim hem testte bulunmaz. Tohum 42 ve aynı %80 eğitim/%20 test ayrımı kullanılır. Kesim kalitesi sınıfı için ayrım tabakalıdır.
2. Sıfır veya 20 mm'yi aşan `x/y/z` değerleri sabit bir alan kuralıyla geçersiz işaretlenir. Dolgu medyanı, sayısal ölçek ve kategorik kodlayıcı her CV katının eğitim bölümünde `Pipeline` aracılığıyla öğrenilir. Aşırı ölçülerin hepsi otomatik silinmez; aykırılık kararı yorumlanmalıdır.
3. Üç katlı CV yalnız eğitim bölümünde yapılır. Sınıflandırmada macro F1, regresyonda RMSE ile model seçilir. Test kümesi son karşılaştırma içindir. İki ANN mimarisi karşılaştırılır.
4. Kümeleme gözetimsizdir. Hedefler dışlanır. `k=2..6` için 1.800 sabit örnekte silhouette skoruyla küme sayısı seçilir; kümeler yalnız girdi özellikleriyle profillenir. Burada eğitim/test ve baseline gerekmez.
5. `results/` içinde sınav/rapor için rakamlar, karmaşıklık matrisi, gerçek-tahmin ve silhouette grafikleri oluşur. Gerçek sonuçları inceleyip kendi yorumunuzu yazın; yüksek eğitim ve düşük test performansı aşırı uyuma işaret edebilir.

## Teslim öncesi

GitHub'a bu klasördeki kod, not defteri, CSV, README ve sonuç dosyalarını koyun. GitHub depo bağlantısını **el yazısı raporun sonuna** ekleyin. Öğrenci bilgilerini, kendi deney yorumlarınızı ve okunaklı sayfa numaralarını rapora kendiniz yazın. Teams PDF adı `OgrenciNo_Ad_Soyad_ML_F26.pdf`; son tarih 20 Aralık 23:59.

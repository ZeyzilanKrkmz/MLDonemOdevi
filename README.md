# BMM4111 - Bir veri kümesi, üç problem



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



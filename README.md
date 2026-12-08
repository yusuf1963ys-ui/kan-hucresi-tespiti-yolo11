[readme (1).md](https://github.com/user-attachments/files/36047782/readme.1.md)
# Kan Hücresi Tespiti (RBC, WBC, Platelets) — YOLO11 & ONNX

Mikroskop kan yayma görüntülerinde kırmızı kan hücresi (**RBC**), beyaz kan hücresi (**WBC**) ve trombosit (**Platelets**) tespiti için geliştirilen **YOLO11** tabanlı nesne tespit projesi. Model, `640×640` sabit girişli **ONNX** biçimine dönüştürülerek doğrulanmıştır.

**Geliştirici:** Yusuf Şahin  
**Yapay Zeka Desteği:** Deney planlaması, hiperparametre iyileştirmesi, ONNX doğrulama akışı ve dokümantasyon süreçlerinde **Gemini** yapay zeka asistanından yardım alınmıştır.

## Veri Seti Özeti

Veri seti **218 eğitim** ve **55 doğrulama** görüntüsünden oluşmaktadır (`640×480` ham çözünürlük, YOLO formatında etiketler):

| Sınıf ID | Sınıf | Açıklama | Eğitim Örnek Sayısı | Doğrulama Örnek Sayısı |
| ----- | ----- | ----- | ----- | ----- |
| `0` | **RBC** | Kırmızı kan hücresi (Eritrosit) | 2.453 | 644 |
| `1` | **WBC** | Beyaz kan hücresi (Lökosit) | 220 | 57 |
| `2` | **Platelets** | Trombosit | 211 | 69 |

* **Temel zorluklar:** `RBC` örnekleri toplam etiketlerin ~%85'ini oluştururken `WBC` ve `Platelets` sınıfları ~11 kat daha azdır. Ayrıca trombositler ortalama ~39×38 px boyutunda küçük nesneler olduğu için `mAP50-95` metriğinde kutu hassasiyeti kritik öneme sahiptir.

## Deneyler ve Model Karşılaştırması

Tüm modeller yalnızca verilen eğitim verisiyle Google Colab / Kaggle T4 GPU üzerinde eğitilmiş ve ONNX (`imgsz=640`, `simplify=True`, `batch=1`) biçiminde doğrulanmıştır:

| Deneme | Model | Öne Çıkan Ayarlar | ONNX Val `mAP50-95` | ONNX Val `mAP50` | Test `mAP50-95` |
| ----- | ----- | ----- | ----- | ----- | ----- |
| `v1` (`kan_hucresi`) | `yolo11m.pt` | `copy_paste=0.15`, `mixup=0.1`, `close_mosaic=15` | `0.635` | `0.925` | `0.617` |
| `v2` (`kan_v2_m`) | `yolo11m.pt` | `mixup=0.0`, `copy_paste=0.0`, `box=9.5`, `close_mosaic=20` | `0.645` | `0.932` | — |
| **`v3` (`kan_v3_s`)** | **`yolo11s.pt`** | `box=9.5`, `scale=0.35`, `copy_paste=0.1`, `close_mosaic=20` | **`0.646`** | **`0.937`** | **`0.629`** |
| `v4` (`kan_v4_s`) | `yolo11s.pt` | `box=10.0`, `scale=0.15`, `copy_paste=0.0`, `close_mosaic=25` | `0.629` | `0.928` | — |

### Seçilen Nihai Model (`kan_v3_s` — `YOLO11s`)

218 görüntülük küçük veri setinde daha az parametreye (9.4M) sahip olan `yolo11s.pt`, `yolo11m.pt` (20M) modeline kıyasla daha iyi genelleme sağlamıştır:

* **ONNX Doğrulama (`val`):** `mAP50-95 = 0.646` | `mAP50 = 0.937` | `Precision = 0.898` | `Recall = 0.900`
  * `RBC`: `0.622` (`mAP50: 0.862`)
  * `WBC`: `0.825` (`mAP50: 1.000`)
  * `Platelets`: `0.492` (`mAP50: 0.949`)
* **Gizli Test Kümesi Sonucu:** `mAP50-95 = 0.629` | `mAP50 = 0.904` | `Precision = 0.816` | `Recall = 0.898`

## Kurulum ve Yeniden Üretim

### 1. Gereksinimler

```bash
pip install ultralytics onnx onnxslim onnxruntime
```

### 2. Eğitim (`kan_v3_s`)

```bash
yolo detect train \
  model=yolo11s.pt \
  data=data.yaml \
  imgsz=640 \
  epochs=150 \
  patience=35 \
  batch=16 \
  optimizer=AdamW \
  lr0=0.0015 \
  cos_lr=True \
  weight_decay=0.002 \
  box=9.5 \
  degrees=10.0 \
  scale=0.35 \
  flipud=0.5 \
  fliplr=0.5 \
  mosaic=0.8 \
  close_mosaic=20 \
  mixup=0.0 \
  copy_paste=0.1 \
  seed=42
```

### 3. ONNX Dışa Aktarım ve Doğrulama

```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 simplify=True
yolo detect val model=runs/detect/train/weights/best.onnx data=data.yaml imgsz=640 device=cpu
```

## Önerilen `.gitignore` İçeriği

Ham veri setini ve büyük ağırlık dosyalarını GitHub'a yüklememek için `.gitignore` dosyanıza şu satırları ekleyebilirsiniz:

```gitignore
veri/
dataset*/
*.zip
runs/
*.pt
*.onnx
```

## Lisans

Bu projedeki kan hücresi görüntü ve etiketleri **MIT Lisansı** (`Copyright (c) 2017 shenggan`) kapsamında sunulan açık kaynaklı veri kümesinden türetilmiştir. Orijinal lisans metni için `LICENSE.txt` dosyasına bakınız.

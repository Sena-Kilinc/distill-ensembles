# Distill Ensembles

Kolektif Öğrenme dönem final projesi (Proje 3), Yıldız Teknik Üniversitesi, Bilgisayar Mühendisliği.

Üç açık kaynak teacher modelin (Qwen3-4B, Phi-4-mini-instruct, SmolLM3-3B) matematik çözümleriyle Qwen3-1.7B-Base student modelini LoRA ile eğittim. Her teacher'dan ayrı bir student (S1, S2, S3), en iyi teacher'ın soru başına üç çözümünden bir student (BEST) ve üç teacher'ın birer çözümünden bir student (MIX) elde ettim. MIX'i, en iyi teacher Qwen3-4B ile S1, S2, S3 assistant'larını hedef alan on-policy distillation (OPD) ile geliştirdim; S1, S2 ve S3'ü ayrıca majority vote (MV_S) ile birleştirdim. Yöntemin ve sonuçların ayrıntısı raporda: [`report/Distill_Ensembles_IEEE.pdf`](report/Distill_Ensembles_IEEE.pdf).

## Sonuçlar

NuminaMath-1.5'ten ayırdığım 500 soruluk test kümesinde doğruluk (%):

| Model | Test | %95 GA | cn_k12 | orca_math |
|---|---|---|---|---|
| base (4 örnekle) | 50,2 | 45,8 ile 54,6 | 40,1 | 61,9 |
| S1 (Qwen3-4B) | 58,6 | 54,2 ile 62,8 | 53,2 | 64,9 |
| S2 (Phi-4-mini) | 60,8 | 56,4 ile 65,0 | 53,9 | 68,8 |
| S3 (SmolLM3) | 58,6 | 54,2 ile 62,8 | 50,9 | 67,5 |
| BEST | 60,4 | 56,0 ile 64,6 | 56,5 | 64,9 |
| MIX | 61,6 | 57,2 ile 66,0 | 56,9 | 67,1 |
| OPD (100. adım) | 62,6 | 58,4 ile 66,8 | 58,4 | 67,5 |
| MV_S | 62,8 | 58,6 ile 67,0 | 56,9 | 69,7 |

- **H1** (her model base'i geçer): destekliyorum. Altı modelin hepsi base'i 8,4 ile 12,4 puan geçti; farkların hepsi Holm düzeltmesinden sonra da anlamlı.
- **H2** (MV_S her student'tan iyi): kısmen destekliyorum. MV_S, S1 ve S3'ü anlamlı biçimde geçti (+4,2); S2'ye karşı farkı (+2,0) anlamlı değil.
- **H3** (OPD en iyi student'tan iyi): desteklemiyorum. OPD en yüksek doğruluklu tek model, ama S2'ye karşı +1,8 puanlık farkı anlamlı değil.
- BEST ile MIX arasında anlamlı fark yok.

Ayrıntılı tablolar `results/main_table.csv` ve `results/claims.csv` dosyalarında. OPD'nin ilk yapılandırması (hedefte yalnız assistant'lar, learning rate 1e-4) testte %61,0'da kalmıştı; Bölüm 8 bu yapılandırmayı, Bölüm 11 tablodaki son yapılandırmayı çalıştırır.

## Kurulum

Bütün işi tek bir dizüstü bilgisayarda yaptım: NVIDIA RTX 5080 Laptop GPU (16 GB), Windows, Python sanal ortamı uv ile. Bütün üretimi Hugging Face transformers ile yaptım.

```
git clone https://github.com/Sena-Kilinc/distill-ensembles.git
cd distill-ensembles
uv venv
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

VS Code'da notebook kernel'i olarak `.venv`'i seç. Veri setleri ve modeller herkese açık, Hugging Face'e giriş yapmak gerekmiyor.

## Çalıştırma

`distill_ensembles.ipynb` notebook'unu yukarıdan aşağıya çalıştır. Bütün ayarlar Bölüm 1'deki `CFG` sözlüğünde; notebook bunları `config.yaml` dosyasına da yazar.

| Bölüm | Ne yapar | Son çalıştırmada süre (RTX 5080 Laptop) |
|---|---|---|
| 4. Veri | NuminaMath-1.5'ten soruları seçer ve böler | birkaç dakika |
| 5. Pilot | Teacher'ları ve 0.6B ile SFT'yi küçük ölçekte dener, soru sayısını süre bütçesine göre seçer | 0,7 saat |
| 6. Teacher çözümleri | İki aşamalı üretim ve ortak havuz | 9,3 saat |
| 7. SFT | S1, S2, S3, BEST, MIX | 10,0 saat |
| 8. OPD (ilk yapılandırma) | Assistant'ların havuzu çözmesi, 100 adım eğitim, checkpoint seçimi | 11,8 saat |
| 9. Değerlendirme | 7 model, 500 test sorusu | 3,2 saat |
| 10. Analiz | Tablolar, istatistik testleri, şekil | birkaç dakika |
| 11. OPD (son yapılandırma) | Qwen3-4B (4-bit) ve assistant'lar hedefte, 378 zor soru, 120 adım; doğrulama ve test. 11.5, `main_table.csv`, `claims.csv` ve `test_accuracy.png`'yi bu modelle yeniden yazar | 4,0 saat |

Bölüm 8 ile 10 arasındaki doğrulama değerlendirmeleri (toplam 1,6 saat) bölümlere dağılmış durumda; bütün çalıştırma yaklaşık 41 saat sürdü. Her bölüm sonuçlarını diske yazar. Notebook yarıda kalırsa baştan çalıştırman yeterli: notebook biten adımları atlar, yarım kalan üretime kaldığı yerden devam eder (OPD eğitimi hariç).

## Klasörler

```
distill_ensembles.ipynb   bütün kod (tek notebook)
gen_worker.py             notebook'un yazdığı üretim betiği (notebook yeniden yazar)
config.yaml               son çalıştırmanın ayarları
requirements.txt          paketler
results/                  tablolar, şekil, süreler ve puanlı tahminler
  main_table.csv          model doğrulukları
  claims.csv              hipotez testleri (fark, %95 GA, McNemar, Holm)
  test_accuracy.png       test doğruluğu grafiği
  timings.json            aşama süreleri
  opd_log.csv             ilk OPD yapılandırmasının eğitim kaydı (KL, çözüm uzunluğu)
  opd2_log.csv            son OPD yapılandırmasının eğitim kaydı (Şekil 4)
  opd2_choice.json        son OPD yapılandırmasının checkpoint seçimi
  opd2_compare.csv        son OPD'nin S2, MIX, ilk OPD ve base ile karşılaştırması
  graded/                 her modelin puanlı tahminleri
report/                   IEEE formatında rapor (PDF)
```

Notebook çalışırken `data/`, `generations/` ve `models/` klasörlerini de oluşturur. Bunlar büyük olduğu için repoda yok; notebook onları yeniden üretir.

## Veri ve modeller

| | Kaynak | Lisans |
|---|---|---|
| Veri | [AI-MO/NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5) (cn_k12 ve orca_math) | Apache-2.0 |
| Leakage kontrolü | [MathArena/smallmath](https://huggingface.co/datasets/MathArena/smallmath) | CC BY-NC-SA 4.0 |
| Student | [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Apache-2.0 |
| Teacher | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Apache-2.0 |
| Teacher | [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | MIT |
| Teacher | [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Apache-2.0 |

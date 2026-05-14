# Pre-Drowsiness Prediction Engine — Kapsamli Implementasyon Plani

**Tarih:** 2026-04-01
**Hedef:** Gozler kapanmadan ONCE uyku/yorgunluk tahmini yapabilen, derin ogrenme tabanli bir prediction engine eklemek.
**Referans Makale:** Shang et al. "Driver Emotion and Fatigue State Detection Based on Time Series Fusion" (Electronics 2023, MDPI)
**Ek Literatur:** Makowski et al. (PMLR 2024), UL-DD Dataset (Nature 2026), PMMCT (MDPI 2025), Schwarz et al. (2023)

---

## 1. PROBLEM TANIMI

Mevcut sistem uyku/yorgunlugu **tespit** ediyor (goz kapandi → alarm). Ancak:
- Gozler kapandiginda surus icin cok gec olabilir (microsleep = 1-4 saniye korfez)
- Referans makale zaman serisi fuzyonu kullaniyor ama sadece detection yapiyor, prediction yok
- Literatur gosteriyor ki uykunun **5-30 dakika oncesindeki** fizyolojik sinyaller degisiyor:
  - Blink hizi yavaslama (closing velocity %40-60 duser)
  - Yavas goz hareketi (SEM, 0.1-0.5 Hz)
  - HRV degisimi (LF/HF ratio artisi, RMSSD dususu)
  - EAR trend decline (kademeli dusus)
  - Blink rate artisi + slow blink orani artisi
  - Head pitch drift (yavas one egilme)

**Hedef:** Bu erken sinyalleri yakalayip "30 saniye icinde uyuklama riski %75" seklinde **ongorucu** uyari vermek.

---

## 2. MEVCUT SISTEM ANALIZI

### 2.1 Halihazirda Var Olan Ozellikler

| Ozellik | Dosya | Durum |
|---------|-------|-------|
| EAR (Eye Aspect Ratio) | `utils/ear_calculator.py` | ✅ Aktif |
| MAR (Mouth Aspect Ratio) | `utils/ear_calculator.py` | ✅ Aktif |
| PERCLOS | `detector.py` inline | ✅ Aktif (60s pencere) |
| Head Pose (pitch/yaw/roll) | `utils/head_pose.py` | ✅ Aktif (solvePnP) |
| Blink Tracking | `utils/blink_tracker.py` | ✅ Aktif (rate, duration, micro-sleep) |
| Gaze Tracking | `utils/gaze_tracker.py` | ✅ Aktif (iris-based h/v angle) |
| rPPG Heart Rate | `utils/rppg_estimator.py` | ✅ Aktif (CHROM, 150-frame buffer) |
| Emotion Detection | `utils/emotion_detector.py` | ✅ Aktif (5 sinif) |
| Distraction Detection | `utils/distraction_detector.py` | ✅ Aktif |
| Attention Score | `utils/attention_scorer.py` | ✅ Aktif (composite 0-100) |
| YOLO11 Detection | `detector.py` | ✅ Aktif (async thread) |
| Rule-Based Predictor | `utils/drowsiness_predictor.py` | ✅ Aktif (linear regression slope) |

### 2.2 Mevcut Predictor'un Zayifliklari

`drowsiness_predictor.py` su an:
- Basit OLS slope hesapliyor (EAR, blink rate, head pitch, attention deque'leri uzerinde)
- Linear extrapolation: "EAR ne zaman 0.21'in altina dusecek?" — uyku onset'i linear degildir
- Hard-coded agirliklar (0.6 * max_score + 0.4 * mean_score) — ogrenimi yok
- Temporal pattern tanima yok (ornegin "blink rate artti sonra EAR dustu" gibi)
- HRV feature yok (sadece kaba RMSSD tabanli stress_level)
- Blink velocity/waveform yok
- SEM (Slow Eye Movement) algisi yok

---

## 3. YENI FEATURE EXTRACTORS

### 3.1 HRV Metrics Extractor — `utils/hrv_extractor.py` (YENI)

**Neden:** Kalp atisi degiskenligi uykunun 5-10 dk oncesinde degisiyor (Vicente et al. 2016, Jiao et al. 2023).

Mevcut `rppg_estimator.py`'daki `_ibi_values` deque'sinden (inter-beat intervals) cikarilacak:

**Time-domain:**
- **SDNN**: `np.std(ibi_array)` — genel HRV, uyku oncesi duser
- **RMSSD**: Ardilik IBI farklarinin RMS'i — parasempatik marker
- **pNN50**: Ardisik IBI farki > 50ms olan ciftlerin yuzde

**Frequency-domain:**
- **LF power** (0.04-0.15 Hz): sempatik + parasempatik
- **HF power** (0.15-0.40 Hz): parasempatik (vagal tonus)
- **LF/HF ratio**: uyku gecisinde parasempatik cekilme ile yukari kayar

**Gerekli degisiklik:** `rppg_estimator.py`'da `_ibi_values` maxlen 64 → **128**'e cikarilmali (LF bandi 0.04 Hz icin minimum ~25 saniye veri gerekli).

```python
@dataclass
class HRVResult:
    sdnn: float         # ms
    rmssd: float        # ms
    pnn50: float        # 0-1
    lf_power: float
    hf_power: float
    lf_hf_ratio: float
    hrv_fatigue_score: float  # 0-1 composite

class HRVExtractor:
    def __init__(self, window_seconds: int = 120):
        self._rr_intervals: deque  # (timestamp, rr_ms)

    def update(self, timestamp: float, bpm: float) -> Optional[HRVResult]:
        # BPM'den RR interval derive et, birikir, yeterli veri olunca HRV hesapla
        # Frequency domain: Lomb-Scargle (esit aralikli olmayan IBI icin)

    def reset(self) -> None: ...
```

### 3.2 Blink Velocity Analyzer — `utils/blink_velocity_analyzer.py` (YENI)

**Neden:** Yavas kapanan gozler uykunun en erken habercisi — PERCLOS bozulmadan 5-15 dk once blink velocity duser (Schleicher et al. 2008).

Mevcut `blink_tracker.py` sadece state gecisi ve sure takibi yapiyor. EAR trajectory'si kayit altina alinmiyor.

```python
@dataclass
class BlinkVelocityResult:
    avg_closing_velocity: float    # EAR-units/sec (~2.0 alert, ~0.5 drowsy)
    avg_opening_velocity: float
    velocity_ratio: float          # closing/opening — yorgunlukla artar
    blink_amplitude: float         # EAR dusus miktari
    slow_blink_ratio: float        # son 60s'de sure > 300ms olan blinklerin orani
    blink_duration_cv: float       # coefficient of variation — yorgunlukla artar
    blink_velocity_fatigue: float  # 0-1 composite

class BlinkVelocityAnalyzer:
    def __init__(self, window_seconds: int = 60):
        self._ear_buffer: deque     # (timestamp, ear_value)
        self._blink_events: deque   # tamamlanmis blink waveform'lari

    def update(self, timestamp: float, ear: float, threshold: float) -> BlinkVelocityResult:
        # Her frame'de EAR kaydeder
        # Blink gecislerinde waveform yakalar
        # Kapanma/acilma velocity hesaplar

    def _compute_blink_velocity(self, waveform: list) -> dict:
        # EAR min noktasina kadar = closing phase
        # EAR min'den sonra = opening phase
        # amplitude = ears[0] - ears[min_idx]
        # closing_velocity = amplitude / close_dt
        # opening_velocity = reopen_amplitude / open_dt
```

### 3.3 Slow Eye Movement (SEM) Detector — `utils/sem_detector.py` (YENI)

**Neden:** SEM, uyku oncesi en guclu biyomarker — yavas, yuvarlanma seklinde goz hareketleri (0.1-0.5 Hz, 5-15 derece amplitud). PMMCT paper (MDPI 2025) bunu CNN-Transformer ile tespit ediyor.

Mevcut `gaze_tracker.py` sadece anlik aci tutuyor, gecmis yok.

```python
@dataclass
class SEMResult:
    sem_power: float        # 0-1, SEM bant gucu / toplam guc
    sem_detected: bool      # sem_power > 0.3
    gaze_entropy: float     # gaze dagilim olcusu (h_std * v_std)
    saccade_rate: float     # sakkad/dakika
    avg_saccade_velocity: float  # derece/saniye
    fixation_duration_ms: float  # ortalama fixation suresi

class SEMDetector:
    def __init__(self, window_seconds: int = 30, fps: float = 30.0):
        self._gaze_history: deque  # (timestamp, gaze_h, gaze_v) — 10s at 30fps

    def update(self, timestamp: float, gaze_h: float, gaze_v: float) -> SEMResult:
        # Gaze magnitude sinyali = sqrt(h^2 + v^2)
        # FFT ile 0.1-0.5 Hz bant gucu hesapla (SEM bandi)
        # Toplam guce oranla SEM guc orani
        # Sakkad tespiti: ardisik frame'ler arasi buyuk aci degisimi
        # Fixation: sakkadlar arasi sabit bakis suresi

    def reset(self) -> None: ...
```

### 3.4 Ek Turetilmis Ozellikler (Feature Assembly Asamasinda)

Feature vector olusturulurken eklenecek:
- **EAR derivative**: 1. derece fark (smoothed) — anlik goz kapanma hizi
- **Head pitch velocity**: derece/saniye — ardisik frame farki
- **Head pitch jerk variability**: yuksek frekanli bas sallanimi (microsleep'in karakteristik "head nod" paterni)
- **Yawn interval**: son esnemeden gecen sure — kisa araliklar = artan yorgunluk
- **Session fatigue accumulator**: zaman-agirlikli (100 - attention_score) integrali

---

## 4. DERIN OGRENME MODELI: Temporal Convolutional Network (TCN)

### 4.1 Neden TCN?

| Kriter | LSTM | Transformer | **TCN** |
|--------|------|-------------|---------|
| CPU inference latency | ~2ms/step | ~5-10ms (attention O(n^2)) | **~0.5-1ms** (causal conv, paralel) |
| Egitim stabilitesi | Vanishing gradients | Iyi ama warmup gerekli | **Mukemmel**, recurrent state yok |
| Receptive field kontrolu | Implicit | Full sequence (pahali) | **Explicit**: dilation faktorleri |
| Online inference | Hidden state yonetimi | Tum pencereyi re-attend | **Saf feedforward**, sliding window |
| Model boyutu | 50-200K params | 200K-2M params | **30-80K params** yeterli |

**TCN acik ara kazanan** — gercek zamanli CPU inference icin, mevcut detection pipeline'inin yaninda calisabilir.

### 4.2 Mimari Spesifikasyonu

```
Input: [batch, seq_len=90, features=28]  (3 saniye @ 30fps)
                    │
            Input Projection (Linear 28 → 64)
                    │
            TCN Block 1: dilation=1, kernel=3, channels=64
            TCN Block 2: dilation=2, kernel=3, channels=64
            TCN Block 3: dilation=4, kernel=3, channels=64
            TCN Block 4: dilation=8, kernel=3, channels=32
                    │
            Global Average Pool (zaman boyutu uzerinde)
                    │
            FC(32 → 16) + ReLU + Dropout(0.1)
                    │
            FC(16 → 3)  ── 3 output head
```

**Her TCN Block:**
```python
class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        padding = (kernel_size - 1) * dilation  # causal padding
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(0.05)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):  # x: [B, C, T]
        res = self.residual(x)
        out = self.conv1(x)[:, :, :x.size(2)]  # trim causal padding
        out = F.relu(self.norm1(out))
        out = self.dropout(out)
        out = self.conv2(out)[:, :, :x.size(2)]
        out = F.relu(self.norm2(out))
        return F.relu(out + res)
```

**Receptive field:** Dilation [1,2,4,8] + kernel_size=3 → efektif 30 frame = 1 saniye. 90 frame input ile 3 saniye gecmis gorebilir.

**Toplam parametreler:** ~62K (float32 = 248KB, quantized int8 = 62KB). L1 cache'e sigar.

### 4.3 Input Feature Vector (28 boyut, frame basina @ 30fps)

| Index | Feature | Aralik | Normalizasyon |
|-------|---------|--------|---------------|
| 0 | `ear` | [0, 0.5] | /0.5 |
| 1 | `ear_velocity` (delta/frame) | [-0.1, 0.1] | /0.1 |
| 2 | `mar` | [0, 1.0] | raw |
| 3 | `perclos` | [0, 1.0] | raw |
| 4 | `blink_rate` (blinks/min) | [0, 60] | /60 |
| 5 | `blink_duration_ms` | [0, 2000] | /2000 |
| 6 | `closing_velocity` | [0, 5] | /5 |
| 7 | `opening_velocity` | [0, 5] | /5 |
| 8 | `blink_amplitude` | [0, 0.3] | /0.3 |
| 9 | `slow_blink_ratio` | [0, 1] | raw |
| 10 | `blink_duration_cv` | [0, 2] | /2 |
| 11 | `head_pitch` | [-90, 90] | /90 |
| 12 | `head_yaw` | [-90, 90] | /90 |
| 13 | `head_roll` | [-90, 90] | /90 |
| 14 | `head_pitch_velocity` (deg/s) | [-180, 180] | /180 |
| 15 | `gaze_h` | [-60, 60] | /60 |
| 16 | `gaze_v` | [-45, 45] | /45 |
| 17 | `sem_power` | [0, 1] | raw |
| 18 | `gaze_entropy` | [0, 100] | /100 |
| 19 | `heart_rate_bpm` | [40, 200] | (x-40)/160 |
| 20 | `sdnn` | [0, 200] | /200 |
| 21 | `rmssd` | [0, 100] | /100 |
| 22 | `pnn50` | [0, 1] | raw |
| 23 | `lf_hf_ratio` | [0, 10] | /10 |
| 24 | `attention_score` | [0, 100] | /100 |
| 25 | `fatigue_indicator` | [0, 1] | raw |
| 26 | `yawn_active` | {0, 1} | raw |
| 27 | `session_minutes` | [0, 480] | /480 |

### 4.4 Output (3 head)

| Output | Aciklama | Loss |
|--------|----------|------|
| `p_drowsy_15s` | Sonraki 15 saniyede uyuklama olasiligi | BCE |
| `p_drowsy_60s` | Sonraki 60 saniyede uyuklama olasiligi | BCE |
| `severity_score` | Tahmini siddet [0,1] (0=alert, 1=tehlikeli) | MSE |

**Combined loss:** `L = BCE_15s + 0.5 * BCE_60s + 0.3 * MSE_severity`

### 4.5 Performans Butcesi

Mevcut frame basina breakdown:
- MediaPipe FaceLandmarker (VIDEO mode): ~12ms
- YOLO (her 5. frame, threaded): ~0ms ortalama main thread
- EAR/MAR/head pose/gaze/blink/attention: ~1ms
- rPPG CHROM: ~0.5ms
- Distraction detector (her 2. frame): ~2ms ortalama
- **Toplam mevcut: ~15-16ms/frame** (30fps = 33ms/frame → ~17ms bos kapasite)

**TCN inference butcesi: 3ms altinda olmali.**
- 62K parametre, 90x28 input → ~60K FLOP
- PyTorch CPU: 0.3-0.8ms
- ONNX Runtime: **0.1-0.3ms**
- **ONNX export zorunlu** (mevcut YOLO_USE_ONNX pattern'i takip edilecek)

---

## 5. DATASET VE EGITIM STRATEJISI

### 5.1 Acik Datasetler

| Dataset | Kaynak | Modaliteler | Etiketler | Boyut | Uygunluk |
|---------|--------|-------------|-----------|-------|----------|
| **UL-DD** | Zenodo (Nature 2026) | 3D yuz video, IR, HR, EDA, SpO2, sicaklik, ivmeolcer, grip sensor | KSS (1-9) her 4dk | 19 kisi, 1400 dk | ⭐⭐⭐⭐⭐ En uygun — surekli gradual etiketler |
| **DROZY** | drozy.ulg.ac.be | Video, EEG, EOG | KSS | 14 kisi | ⭐⭐⭐⭐ Multimodal, fizyolojik sinyal zengin |
| **YawDD** | IEEE DataPort | Dashboard/mirror kamera | Yawn/no-yawn | 107 video | ⭐⭐ Sadece esneme, prediction icin sinirli |
| **NTHU-DDD** | NTHU | IR kamera | 5 seviye (alert→drowsy) | 36 kisi | ⭐⭐⭐⭐ Genis, gradual etiketler |
| **DMD** | ECCV 2020 | RGB+IR+depth | Dikkat + uyarlik | 37 kisi | ⭐⭐⭐ Coklu kamera, genis |
| **DDD (Kaggle)** | Kaggle | Video frames | Binary (drowsy/alert) | ~2GB | ⭐⭐ Basit, ama baslangi icin yeterli |
| **SUST-DDD** | Gercek surus | Video + GPS | KSS + uzman | 20 kisi | ⭐⭐⭐ Gercek surus verisi |
| **Makowski et al.** | Gaze Meets ML | Eye-gaze + eye-closure raw | KSS + reaction time + microsleep | Halka acik | ⭐⭐⭐⭐⭐ Microsleep PREDICTION icin ideal |

### 5.2 Self-Supervised Retrospective Labeling Stratejisi

Mevcut kural-tabanli detection sistemi **egitim sinyali olarak** kullanilacak:

```
Session kaydi sirasinda:
1. Her frame'de 28-boyutlu feature vector toplanir
2. Mevcut detector "drowsy", "severity", "attention_score < 30" gibi olaylari loglar
3. Session sonunda RETROSPEKTIF etiketleme:
   - Her 90-frame pencere icin:
     - p_drowsy_15s = 1 eger sonraki 15 saniyede herhangi bir "drowsy" olayi varsa
     - p_drowsy_60s = 1 eger sonraki 60 saniyede herhangi bir "drowsy" olayi varsa
     - severity_score = sonraki 60 saniyedeki max severity (low=0.33, medium=0.66, high=1.0)
```

Bu "self-supervised" yaklasim: kural-tabanli sistem egitim sinyali verir, DL modeli kural-tabanli alarmlari ONCEDEN tahmin etmeyi ogrenir.

```python
def generate_labels(log_data, fps=30):
    features = np.array([x[1] for x in log_data])
    n = len(features)
    labels = np.zeros((n, 3))  # p_15s, p_60s, severity
    severity_map = {None: 0, "low": 0.33, "medium": 0.66, "high": 1.0}

    for i in range(n):
        for horizon_s, col in [(15, 0), (60, 1)]:
            horizon_frames = horizon_s * fps
            future = log_data[i+1 : min(i+1+horizon_frames, n)]
            if any(d["drowsy"] or d["attention_score"] < 30 for _, _, d in future):
                labels[i, col] = 1.0
        future_60 = log_data[i+1 : min(i+1+1800, n)]
        if future_60:
            labels[i, 2] = max(severity_map.get(d["severity"], 0) for _, _, d in future_60)
    return features, labels
```

### 5.3 3-Asamali Egitim Pipeline'i

**Asama 1 — Public Dataset Pre-training:**
- UL-DD + NTHU-DDD + Makowski dataseti
- KSS etiketlerini binary'ye cevir: KSS >= 7 → drowsy
- Feature extraction: datasetlerdeki video'lardan MediaPipe ile EAR/MAR/head pose/gaze cikar
- Bu asamada HRV/rPPG feature'lari olmayacak → ilgili input'lar sifirlanir (model ogrenir)
- ~50 epoch, batch_size=64, lr=1e-3, AdamW

**Asama 2 — Self-Supervised Fine-tuning:**
- Kendi sistemimizden toplanan session verisi (Faz 1'de collection mode)
- Retrospective labeling ile etiketleme
- Tum 28 feature mevcut (HRV dahil)
- ~20 epoch, lr=1e-4, ogrenim hizi yarilama

**Asama 3 — Online Adaptation (Opsiyonel):**
- Her session sonunda model hafifce fine-tune edilir
- Experience replay buffer (10K sample)
- 1 epoch, lr=1e-5, gradient clipping=1.0
- Kisiye ozel pattern'ler ogrenilir

### 5.4 Data Augmentation (Zaman Serisi)

- **Jittering**: Gaussian noise (sigma=0.01) ekleme
- **Scaling**: Random [0.9, 1.1] carpim
- **Time warping**: DTW-benzeri zaman ekseni bozma
- **Window slicing**: Pencere icinden random sub-window
- **Channel dropout**: Random feature kanallarini sifirlama (%10)
- **Mixup**: Iki sample'in agirlikli ortalmasi (alpha=0.2)

---

## 6. ENTEGRASYON MIMARISI

### 6.1 Yeni Dosyalar

| Dosya | Tip | Aciklama |
|-------|-----|----------|
| `utils/hrv_extractor.py` | YENI | rPPG IBI'dan HRV metrikleri |
| `utils/blink_velocity_analyzer.py` | YENI | Blink kapanma/acilma hizi analizi |
| `utils/sem_detector.py` | YENI | Yavas goz hareketi (SEM) tespiti |
| `utils/dl_predictor.py` | YENI | TCN model inference wrapper (ONNX) |
| `utils/prediction_ensemble.py` | YENI | Kural-tabanli + DL prediction birlestirici |
| `utils/training_data_collector.py` | YENI | Etiketli egitim verisi toplama |
| `scripts/train_tcn.py` | YENI | Offline egitim pipeline'i |
| `scripts/export_onnx.py` | YENI | PyTorch → ONNX donusturucu |
| `sounds/prediction_chime.wav` | YENI | Erken uyari icin yumusak ses |
| `models/drowsiness_tcn.onnx` | YENI | Egitilmis model (sonra eklenir) |
| `models/drowsiness_tcn_stats.npz` | YENI | Normalizasyon istatistikleri |

### 6.2 Degistirilecek Dosyalar

| Dosya | Degisiklik |
|-------|-----------|
| `detector.py` | DetectionResult'a yeni field'lar, __init__'e 3 yeni extractor + DL predictor, process_frame'e feature assembly + DL inference |
| `config.py` | DL model path, prediction horizon, ensemble weight, training toggle, yeni threshold'lar |
| `alarm.py` | PREDICTION severity seviyesi, yumusak chime loop, severity siralama guncelleme |
| `dashboard.py` | DL prediction metrikleri, prediction_update WebSocket event'i, update_metrics parametreleri |
| `main.py` | DL field'larini dashboard'a gecirme, prediction alarm trigger, SessionLogger genisletme, TrainingDataCollector entegrasyonu |
| `templates/index.html` | Prediction timeline chart, risk trajectory gauge, early warning banner, feature contribution panel |
| `utils/rppg_estimator.py` | _ibi_values maxlen 64→128 |
| `utils/gaze_tracker.py` | _gaze_history deque ekleme (SEM icin) |

### 6.3 Detection Flow (Guncellenimis)

```
main.py — CameraManager frame yakalama
    │
    ▼
detector.py — DrowsinessDetector.process_frame()
    │
    ├── [MEVCUT] ear_calculator.py → EAR, MAR
    ├── [MEVCUT] head_pose.py → pitch, yaw, roll
    ├── [MEVCUT] blink_tracker.py → blink rate, duration, micro-sleep
    ├── [MEVCUT] gaze_tracker.py → gaze h/v
    ├── [MEVCUT] rppg_estimator.py → BPM, stress
    ├── [MEVCUT] emotion_detector.py → emotion, fatigue_indicator
    ├── [MEVCUT] distraction_detector.py → distraction
    ├── [MEVCUT] attention_scorer.py → attention 0-100
    ├── [MEVCUT] YOLO async thread → yolo detections
    │
    ├── [YENI] blink_velocity_analyzer.py → closing/opening velocity, amplitude, slow_blink_ratio
    ├── [YENI] sem_detector.py → sem_power, gaze_entropy, saccade_rate
    ├── [YENI] hrv_extractor.py → sdnn, rmssd, pnn50, lf_hf_ratio
    │
    ├── [YENI] Feature Assembly → 28-boyutlu normalize vector
    ├── [YENI] _feature_buffer (deque, 90 frame sliding window)
    │
    ├── [YENI] dl_predictor.py → TCN inference (her 1 saniyede, ~0.3ms ONNX)
    │     │
    │     └── Output: p_drowsy_15s, p_drowsy_60s, severity_score
    │
    ├── [YENI] prediction_ensemble.py → DL + rule-based birlestirme
    │     │
    │     └── Output: merged probability, risk_level, recommendation, source
    │
    ├── [YENI] training_data_collector.py → .npz kayit (opsiyonel)
    │
    ▼
    DetectionResult (genisletilmis)
    │
    ├── alarm.py → PREDICTION / LOW / MEDIUM / HIGH
    ├── dashboard.py → WebSocket emission (prediction_update event)
    └── main.py → session log (genisletilmis)
```

### 6.4 DL Predictor Entegrasyonu (`detector.py` degisiklikleri)

```python
# __init__'e ekle:
from utils.sem_detector import SEMDetector
from utils.blink_velocity_analyzer import BlinkVelocityAnalyzer
from utils.hrv_extractor import HRVExtractor
from utils.dl_predictor import DLDrowsinessPredictor
from utils.prediction_ensemble import PredictionEnsemble

self._sem_detector = SEMDetector()
self._blink_velocity = BlinkVelocityAnalyzer()
self._hrv_extractor = HRVExtractor()
self._dl_predictor = DLDrowsinessPredictor(model_path=config.DL_MODEL_PATH)
self._ensemble = PredictionEnsemble(self._predictor, self._dl_predictor)
self._feature_buffer = deque(maxlen=90)

# process_frame() sonuna ekle (tum feature extraction'lardan sonra):
# 1. Yeni extractor'lari besle
sem_result = self._sem_detector.update(now, gaze_h, gaze_v)
blink_vel = self._blink_velocity.update(now, avg_ear, self._personal_ear_threshold)
hrv_result = self._hrv_extractor.update(now, bpm) if bpm else None

# 2. Feature vector olustur
feature_dict = {
    "ear": avg_ear or 0, "mar": mar or 0,
    "blink_rate": result.blink_rate, "blink_duration_ms": result.blink_duration_ms,
    "head_pitch": result.head_pitch, "head_yaw": result.head_yaw, "head_roll": result.head_roll,
    "perclos": result.perclos, "attention_score": result.attention_score,
    "gaze_h": result.gaze_h, "gaze_v": result.gaze_v,
    "heart_rate_bpm": result.heart_rate_bpm, "stress_level": result.stress_level,
    "fatigue_indicator": result.fatigue_indicator,
    "sem_fatigue_score": sem_result.sem_fatigue_score if sem_result else 0,
    "saccade_rate": sem_result.saccade_rate if sem_result else 0,
    "blink_velocity_fatigue": blink_vel.blink_velocity_fatigue,
    "avg_closing_velocity": blink_vel.avg_closing_velocity,
    "hrv_fatigue_score": hrv_result.hrv_fatigue_score if hrv_result else 0,
    "rmssd": hrv_result.rmssd if hrv_result else 0,
}

# 3. DL predictor'a gonder (her frame, <0.1ms)
self._dl_predictor.push_features(feature_dict)

# 4. Inference (her 1 saniyede calisir, <0.3ms ONNX)
dl_pred = self._dl_predictor.maybe_run_inference()

# 5. Ensemble
ensemble_result = self._ensemble.predict(rule_pred, dl_pred)
result.dl_prediction_probability = ensemble_result["probability"]
result.dl_prediction_risk = ensemble_result["risk_level"]
result.dl_model_confidence = ensemble_result.get("dl_confidence", 0)
```

### 6.5 Prediction Ensemble Mantigi

```python
class PredictionEnsemble:
    def predict(self, rule_result, dl_result) -> dict:
        # DL mevcut degilse veya model yuklenmemisse → rule-based
        if dl_result is None or not self._dl.is_available:
            return {"probability": rule_result.drowsiness_probability,
                    "risk_level": rule_result.risk_level, "source": "rule_based"}

        # DL guveni dusukse → rule-based'e geri don
        if dl_result.confidence < DL_MIN_CONFIDENCE:
            return {"probability": rule_result.drowsiness_probability,
                    "risk_level": rule_result.risk_level, "source": "rule_based_low_confidence"}

        # Ensemble: agirlikli ortalama
        merged_prob = DL_ENSEMBLE_WEIGHT * dl_result.probability \
                    + (1 - DL_ENSEMBLE_WEIGHT) * rule_result.drowsiness_probability

        # Daha yuksek risk seviyesini sec
        risk_order = {"safe": 0, "watch": 1, "warning": 2, "imminent": 3}
        if risk_order[dl_result.risk_level] >= risk_order[rule_result.risk_level]:
            risk_level = dl_result.risk_level
        else:
            risk_level = rule_result.risk_level

        return {"probability": merged_prob, "risk_level": risk_level,
                "source": "ensemble", "dl_confidence": dl_result.confidence}
```

---

## 7. ALARM SISTEMI GUNCELLEMESI

### 7.1 Yeni PREDICTION Severity Seviyesi

```
MEVCUT:     [YOK]         →  LOW (15 frame) →  MEDIUM (30 frame) →  HIGH (60 frame)
YENI:   PREDICTION (tahmin) →  LOW (tespit)  →  MEDIUM (tespit)   →  HIGH (tespit)
```

**PREDICTION seviyesi:**
- Tek yumusak chime + TTS uyari (tekrarlanmayan)
- Cooldown: 30 saniye (detection alarm'larindan uzun)
- Sadece `dl_prediction_risk` "warning" veya "imminent" oldugunda
- Aktif bir detection alarm yoksa tetiklenir
- Farkli ses dosyasi: `sounds/prediction_chime.wav` (alci frekansl, kisa)

**TTS mesajlari:**
- watch: "Dikkat, yorgunluk belirtileri algilandi. Mola planlayin."
- warning: "Uyari: yorgunluk artisi tespit edildi. 10 dakika icinde mola verin."
- imminent: "Tehlike: 30 saniye icinde uyuklama riski yuksek. Hemen kenara cekin!"

### 7.2 `alarm.py` degisiklikleri

```python
# Yeni severity enum degeri
class AlarmSeverity(Enum):
    PREDICTION = "prediction"  # YENI
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

# Severity siralama guncelleme
severity_order = {
    AlarmSeverity.PREDICTION: 0,  # en dusuk oncelik
    AlarmSeverity.LOW: 1,
    AlarmSeverity.MEDIUM: 2,
    AlarmSeverity.HIGH: 3,
}

# Yeni alarm loop
def _alarm_loop_prediction(self) -> None:
    """Tek yumusak chime + TTS. Tekrarlanmaz."""
    self._play_sound_once(config.PREDICTION_CHIME_PATH)
    with self._lock:
        self._playing = False
```

---

## 8. DASHBOARD GUNCELLEMESI

### 8.1 Yeni WebSocket Event'leri

```python
# dashboard.py — yeni emit
self.socketio.emit("prediction_update", {
    "probability": dl_prediction_probability,
    "risk": dl_prediction_risk,
    "confidence": dl_model_confidence,
    "source": prediction_source,
    "timestamp": time.time(),
    "contributing_features": top_features,  # ["blink_velocity", "sem_power", "ear_decline"]
    "time_to_drowsiness_s": estimated_seconds,
})
```

### 8.2 Yeni UI Elementleri (`templates/index.html`)

**1. Prediction Timeline Chart:**
- Chart.js line chart, son 5 dakika
- 2 cizgi: DL prediction (mavi) + rule-based (sari)
- Yatay esik bantlari: 0.25 (watch/sari), 0.5 (warning/turuncu), 0.75 (imminent/kirmizi)

**2. Risk Trajectory Gauge:**
- Radyal/arc gauge, animasyonlu ok
- Renk kodlu: yesil → sari → turuncu → kirmizi
- Riskin artis/azalis yonunu gosterir

**3. Early Warning Banner:**
- Header altinda tam genislik alert bar
- `dl_prediction_risk` "watch"+ oldugunda kayarak iner
- Animasyonlu border pulse (mevcut `borderPulseRed` keyframe'i yeniden kullanilir)
- Oneri metni + uyuklama zamanlayicisi countdown

**4. Feature Contribution Panel:**
- Kucuk panel, DL modelinin neden bu tahminide bulundugunu gosterir
- Top 3 contributing feature (ornegin: "Blink hizi %40 yavas, SEM tespit edildi, EAR dusiyor")
- Her inference cycle'da guncellenir

```javascript
// Yeni prediction timeline chart
const predCtx = document.getElementById('predictionChart').getContext('2d');
const predictionChart = new Chart(predCtx, {
    type: 'line',
    data: {
        labels: [],
        datasets: [
            { label: 'AI Prediction', data: [], borderColor: '#39d0ff', tension: 0.3 },
            { label: 'Rule-Based', data: [], borderColor: '#ffd166', tension: 0.3 },
        ]
    },
    options: { /* threshold annotation bantlari */ }
});

socket.on('prediction_update', (data) => {
    updatePredictionTimeline(data);
    updateRiskGauge(data.probability, data.risk);
    updateEarlyWarningBanner(data);
    updateFeatureContribution(data.contributing_features);
});
```

---

## 9. CONFIG DEGISIKLIKLERI

```python
# config.py'ye eklenecek yeni parametreler:

# --- Derin Ogrenme Prediction ---
DL_MODEL_PATH = os.getenv("DL_MODEL_PATH", "")          # bos = devre disi
DL_PREDICTION_HORIZON_S = float(os.getenv("DL_PREDICTION_HORIZON_S", "30"))
DL_INFERENCE_INTERVAL_S = float(os.getenv("DL_INFERENCE_INTERVAL_S", "1.0"))
DL_SEQUENCE_LENGTH = int(os.getenv("DL_SEQUENCE_LENGTH", "90"))
DL_ENSEMBLE_WEIGHT = float(os.getenv("DL_ENSEMBLE_WEIGHT", "0.7"))
DL_MIN_CONFIDENCE = float(os.getenv("DL_MIN_CONFIDENCE", "0.4"))

# --- Prediction Alarm ---
SEVERITY_PREDICTION = "prediction"
PREDICTION_ALARM_ENABLED = os.getenv("PREDICTION_ALARM_ENABLED", "true").lower() == "true"
PREDICTION_ALARM_COOLDOWN_SECONDS = float(os.getenv("PREDICTION_ALARM_COOLDOWN_S", "30"))
PREDICTION_CHIME_PATH = "sounds/prediction_chime.wav"

# --- Egitim Verisi Toplama ---
TRAINING_DATA_ENABLED = os.getenv("TRAINING_DATA_ENABLED", "true").lower() == "true"
TRAINING_DATA_DIR = os.getenv("TRAINING_DATA_DIR", "data/training")
TRAINING_SAMPLE_INTERVAL_S = float(os.getenv("TRAINING_SAMPLE_INTERVAL_S", "5.0"))

# --- Yeni Feature Thresholds ---
SEM_DETECTION_THRESHOLD = float(os.getenv("SEM_DETECTION_THRESHOLD", "0.3"))
SLOW_BLINK_DURATION_MS = float(os.getenv("SLOW_BLINK_DURATION_MS", "300"))
HRV_WINDOW_SECONDS = int(os.getenv("HRV_WINDOW_SECONDS", "120"))
```

---

## 10. MIGRASYON STRATEJISI (4 FAZ)

### Faz 1 — Veri Toplama (Hafta 1-2)

**Hedef:** Yeni feature extractor'lari ekle, egitim verisi toplamaya basla.

- [x] 3 yeni extractor implement et (HRV, Blink Velocity, SEM)
- [x] `detector.py`'ye entegre et
- [x] `TrainingDataCollector` ekle, `DL_MODEL_PATH=""` (model yok)
- [x] Dashboard'a yeni feature metric'lerini ekle (gorsel, henuz prediction yok)
- [x] Mevcut rule-based predictor tek basina calisir
- [x] Her session'da `.npz` dosyalari `data/training/` altina kaydedilir

**Cikti:** 2+ haftalik session verisi, 28-boyutlu feature vector'ler + retrospective label'lar.

### Faz 2 — Offline Egitim (Hafta 3)

**Hedef:** Toplanan veri + public dataset ile TCN modelini egit.

- [ ] UL-DD + NTHU-DDD datasetlerini indir, feature extraction pipeline'i calistir
- [ ] Public datasetten pre-training (50 epoch)
- [ ] Kendi verisiyle fine-tuning (20 epoch)
- [ ] ONNX export + normalizasyon stats kaydetme
- [ ] Validation: precision, recall, F1, AUC-ROC
- [ ] Model `models/drowsiness_tcn.onnx` olarak yerlestirilir

**Cikti:** Egitilmis ONNX model (~300KB) + stats dosyasi.

### Faz 3 — Shadow Mode (Hafta 4)

**Hedef:** DL model calisir ama alarm tetiklemez, sadece gozlemlenir.

- [ ] `DL_MODEL_PATH` set et
- [ ] Ensemble calisir, dashboard her iki cizgiyi gosterir
- [ ] DL prediction alarm devre disi (`PREDICTION_ALARM_ENABLED=false`)
- [ ] Karsilastirma: DL tahmini vs gercek detection olaylari
- [ ] False positive/negative analizi
- [ ] Gerekirse model fine-tune

**Cikti:** Dogrulanmis model performansi, metrik raporu.

### Faz 4 — Tam Aktivasyon (Hafta 5+)

**Hedef:** DL prediction alarm'larini ac.

- [ ] `PREDICTION_ALARM_ENABLED=true`
- [ ] `DL_ENSEMBLE_WEIGHT=0.7`
- [ ] Early warning banner aktif
- [ ] Online adaptation opsiyonel olarak acilabilir
- [ ] Surekli izleme ve model guncelleme

**Rollback:** `DL_MODEL_PATH=""` ile aninda devre disi. Ensemble otomatik olarak rule-based'e doner.

---

## 11. GRACEFUL DEGRADATION

Sistem her seviyede DL model yoklugunu zarif bir sekilde handle eder:

1. **`DLDrowsinessPredictor._load_model()`**: FileNotFoundError, ImportError (onnxruntime yok), generic exception yakalar. `_model_available = False` ayarlar. Uyari loglar, crash etmez.

2. **`PredictionEnsemble.predict()`**: `self._dl.is_available` ve `dl_result.confidence` kontrol eder. DL yoksa `source: "rule_based"` ile rule-based sonuc doner.

3. **`detector.py`**: `push_features()` model olmasa bile veri toplar (egitim icin). `maybe_run_inference()` None doner, `if dl_pred:` guard yazmayi engeller.

4. **Dashboard**: JavaScript `prediction_source` field'ini kontrol eder. "rule_based" ise DL cizgisi gizlenir/grilesinir, early warning banner "(kural-tabanli tahmin)" gosterir.

5. **Alarm**: PREDICTION severity sadece ensemble result uzerinden tetiklenir. Ensemble rule-based donerse, prediction alarm daha yuksek esikle (probability >= 0.5) tetiklenir.

---

## 12. LITERATUR REFERANSLARI

1. **Shang et al. (2023)** — "Driver Emotion and Fatigue State Detection Based on Time Series Fusion", Electronics 12(1):26, MDPI. [Referans makale — EAR/MAR/PERCLOS/head pose + RM-Xception emotion + zaman serisi fuzyon]

2. **Makowski et al. (2024)** — "Detection of Drowsiness and Impending Microsleep from Eye Movements", PMLR 226:142-160. [Deep sequence model ile microsleep PREDICTION — en yakin calisma]

3. **Bodaghi et al. (2026)** — "A multimodal drowsiness dataset using video, biometric, and behavioral data", Scientific Data, Nature. [UL-DD dataset — 3D video + IR + HR + EDA + SpO2 + grip + telemetry]

4. **PMMCT (2025)** — "Parallel Multimodal CNN-Transformer Model to Detect Slow Eye Movement", Sensors 25(18):5671. [SEM detection icin CNN-Transformer]

5. **Schwarz et al. (2023)** — "Multi-sensor driver monitoring for drowsiness prediction", Traffic Injury Prevention 24:S100-S104. [Multi-sensor fuzyon ile prediction]

6. **Schleicher et al. (2008)** — "Blinks and saccades as indicators of fatigue in sleepiness warnings", Ergonomics 51:982-1010. [Blink velocity erken drowsiness marker'i]

7. **Vicente et al. (2016)** — "Drowsiness detection using heart rate variability", Med & Biol Eng & Computing 54:927-937. [HRV ile uyku tespiti]

8. **Jiao et al. (2023)** — "Driver fatigue detection using measures of HRV and EDA", IEEE Trans ITS 25:5510-5524. [HRV + EDA drowsiness]

9. **Ekenstam (2023)** — "Self-supervised pre-training for drowsiness prediction", Chalmers MSc Thesis. [Self-supervised pre-training stratejisi]

10. **Ghoddoosian et al. (2019)** — "A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection", CVPR Workshops. [Erken drowsiness detection temporal model]

---

## 13. RISK VE ACIK SORULAR

| # | Risk/Soru | Azaltma |
|---|-----------|---------|
| 1 | rPPG'den cikarilan HRV gürültülü olabilir | HRV feature'lari opsiyonel, model yoklugunu handle eder (sifir input) |
| 2 | SEM tespiti icin 30fps gerekli, dusuk FPS'de bozulabilir | Minimum FPS kontrolü, yetersizse SEM devre disi |
| 3 | Self-supervised labeling noisy olabilir (kural-tabanli hata yapabilir) | Public dataset pre-training + label smoothing + confidence threshold |
| 4 | Kisiye ozel farkliliklar buyuk (EAR baseline, blink pattern) | Kalibrasyon asamasi + online adaptation + kisisel threshold |
| 5 | TCN modeli 3 saniye pencere yeterli mi? | Hyperparameter: 3s vs 5s vs 10s pencere karsilastirmasi |
| 6 | PERCLOS + EAR decline correlation yuksek → multicollinearity | Feature importance analizi, gerekirse PCA veya feature selection |
| 7 | Gece surüsünde IR kamera yoksa yüz algılama bozulabilir | MediaPipe IR desteği mevcut, ama düşük ışıkta EAR hassasiyeti düşer |
| 8 | Egitim verisi dengesizligi (çoğu frame "alert") | Weighted sampling, focal loss, SMOTE-benzeri oversampling |

---

## 14. BASARI METRIKLERI

| Metrik | Hedef | Aciklama |
|--------|-------|----------|
| **15s Prediction AUC-ROC** | > 0.85 | 15 saniye oncesinden uyuklama tahmini |
| **60s Prediction AUC-ROC** | > 0.75 | 60 saniye oncesinden uyuklama tahmini |
| **False Positive Rate** | < 10% | Gereksiz alarm orani |
| **Latency (inference)** | < 3ms | CPU'da ONNX inference suresi |
| **FPS Impact** | < 2 FPS dusus | Mevcut 30fps'ye etki |
| **Model Size** | < 500KB | ONNX dosya boyutu |
| **Erken Uyari Suresi** | 15-60s | Uyuklama oncesinde kac saniye uyari |

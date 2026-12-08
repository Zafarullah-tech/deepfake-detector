# Deepfake Face Detection: Dataset Acquisition Guide

This guide provides step-by-step instructions for acquiring the datasets used in this project:
1. **FaceForensics++ (FF++)** *(Primary Train/Validation)*
2. **Celeb-DF v2** *(Cross-Dataset Generalization Test)*
3. **140k Real and Fake Faces** *(Rapid Prototyping & Single-Frame Image Baseline)*
4. **DFDC (DeepFake Detection Challenge) Preview Subset** *(Extra Evaluation)*

---

## 0. Quick Recommendation for University Compute & Deadlines

> **Compute Bottleneck Warning:**
> Full FaceForensics++ raw videos exceed 500 GB. Even with c23 compression, downloading all 5,000 videos requires ~40 GB of bandwidth and days of preprocessing.
>
> **Recommended Strategy for Course Milestones:**
> 1. **Immediate Start (Today):** Download **140k Real and Fake Faces** (1.4 GB on Kaggle) or a **subset of 200 videos per class** from FaceForensics++ and Celeb-DF.
> 2. **Verification:** Confirm that frame sampling, face extraction, and CNN training run end-to-end on Colab/Kaggle or local GPU.
> 3. **Scale Up:** Add additional videos once the pipeline passes all unit tests.

---

## 1. Expected Directory Layout

Place all downloaded raw data inside the `data/raw/` directory (or point `DFD_DATA_ROOT` / `configs/default.yaml` to your external drive or Kaggle/Colab path):

```text
data/raw/
├── FaceForensics++/
│   ├── original_sequences/
│   │   └── youtube/
│   │       └── c23/
│   │           └── videos/               # Real videos (e.g., 000.mp4, 001.mp4, ...)
│   └── manipulated_sequences/
│       ├── Deepfakes/
│       │   └── c23/
│       │       └── videos/               # Deepfakes manipulation
│       ├── Face2Face/
│       │   └── c23/
│       │       └── videos/               # Face2Face manipulation
│       ├── FaceSwap/
│       │   └── c23/
│       │       └── videos/               # FaceSwap manipulation
│       └── NeuralTextures/
│           └── c23/
│               └── videos/               # NeuralTextures manipulation
├── Celeb-DF-v2/
│   ├── Celeb-real/                       # ~590 real celebrity videos
│   ├── Celeb-synthesis/                  # ~5,639 synthesized deepfake videos
│   ├── YouTube-real/                     # Additional real videos
│   └── List_of_testing_videos.txt        # Official test split indices
├── 140k-real-and-fake-faces/             # Pre-cropped image dataset (optional rapid start)
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── valid/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
└── DFDC/                                 # DFDC subset (optional)
    └── sample_videos/
```

---

## 2. Dataset 1: FaceForensics++ (FF++)

FaceForensics++ is the standard benchmark dataset for facial forgery detection. It contains 1,000 pristine YouTube videos manipulated by four automated methods: Deepfakes, Face2Face, FaceSwap, and NeuralTextures.

### Access Request
1. Fill out the official FaceForensics Terms of Use Google Form:
   - Form link: [Official FaceForensics Request Form](https://forms.gle/bncdX9b7p4Z5xXpA6) (or via [TUM Visual Computing repo](https://github.com/ondyari/FaceForensics)).
   - Use your institutional university email address (`@nutech.edu.pk` or equivalent).
   - Approval is usually granted automatically within a few minutes to hours with a unique download script.

### Downloading with the Official Script
Once approved, you will receive `download_faceforensics.py`. Download the **c23 (high quality / light compression)** subset:

```bash
# 1. Download original real YouTube videos (c23 compression)
python download_faceforensics.py data/raw/FaceForensics++ \
    -d youtube -c c23 -t videos

# 2. Download the 4 main manipulation methods (c23 compression)
python download_faceforensics.py data/raw/FaceForensics++ \
    -d Deepfakes -c c23 -t videos

python download_faceforensics.py data/raw/FaceForensics++ \
    -d Face2Face -c c23 -t videos

python download_faceforensics.py data/raw/FaceForensics++ \
    -d FaceSwap -c c23 -t videos

python download_faceforensics.py data/raw/FaceForensics++ \
    -d NeuralTextures -c c23 -t videos
```

### Kaggle Mirror Option (Fast & Cloud-Ready)
If access approval is delayed, Kaggle hosts verified community mirrors of the c23 compressed videos:
```bash
# Using the Kaggle CLI:
kaggle datasets download -d sorokin/faceforensics-c23-subset
unzip faceforensics-c23-subset.zip -d data/raw/FaceForensics++/
```

---

## 3. Dataset 2: Celeb-DF (v2)

Celeb-DF (v2) is a challenging dataset designed specifically to expose the generalization failure of detectors trained on FF++. It features 590 real celebrity YouTube clips and 5,639 high-quality synthesis videos with minimal boundary artifacts.

### Access & Download
1. **GitHub Repository:** [Celeb-DF GitHub](https://github.com/yuezunli/celeb-deepfakeforensic)
2. Submit the request agreement form linked in the repository.
3. **Kaggle Mirror (Direct):**
   ```bash
   kaggle datasets download -d rebeccaf/celeb-df-v2
   mkdir -p data/raw/Celeb-DF-v2
   unzip celeb-df-v2.zip -d data/raw/Celeb-DF-v2/
   ```

---

## 4. Dataset 3: 140k Real and Fake Faces (Image Baseline)

For instant experimentation, test suite validation, and initial CNN fine-tuning without video decoding overhead, use the **140k Real and Fake Faces** dataset:
- **Real:** 70,000 real human faces from Flickr-Faces-HQ (FFHQ).
- **Fake:** 70,000 high-quality AI-generated faces from StyleGAN.
- **Size:** ~1.4 GB compressed.

### Download Command:
```bash
kaggle datasets download -d xhlulu/140k-real-and-fake-faces
mkdir -p data/raw/140k-real-and-fake-faces
unzip 140k-real-and-fake-faces.zip -d data/raw/140k-real-and-fake-faces/
```

---

## 5. Dataset 4: DFDC Preview Subset (Optional)

The DeepFake Detection Challenge (DFDC) dataset from Meta contains over 100,000 video clips. A manageable 5 GB preview subset is available on Kaggle:
```bash
kaggle datasets download -d calebkao/dfdc-preview-dataset
mkdir -p data/raw/DFDC
unzip dfdc-preview-dataset.zip -d data/raw/DFDC/
```

---

## 6. Subsetting for Limited Compute (e.g. 200 Videos Per Class)

When working locally or on free Google Colab/Kaggle tiers, do not extract all 5,000 videos at once. Use the preprocessing CLI with the `--max-videos-per-class` flag:

```bash
# Extract face crops from at most 200 real and 200 fake videos per manipulation method:
python scripts/preprocess.py --config configs/default.yaml \
    --datasets faceforensics celebdf \
    --max-videos-per-class 200 \
    --num-workers 4
```

This reduces preprocessing time from 14 hours to ~25 minutes and yields ~12,000 face crops (30 frames × 400 videos), which is more than enough to achieve >90% validation AUC with EfficientNet-B0.

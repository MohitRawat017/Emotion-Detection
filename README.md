# 🎭 Emotion Detection

A deep learning-based emotion detection system that classifies human emotions from facial expressions using PyTorch and transfer learning with MobileNetV2.

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Limitations](#-limitations)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

## 🔍 Overview

This project implements an emotion detection system capable of recognizing seven human emotions from facial images: **angry, disgust, fear, happy, neutral, sad, and surprise**. The system uses a two-stage transfer learning approach with a pretrained MobileNetV2 backbone. The author's local training run reported **58.5% test accuracy** on the 7-class task (artifacts are not committed; see [Results](#-results)).

## ✨ Features

- **Face Detection & Cropping**: Automatic face detection using MTCNN with margin-based cropping
- **Data Preprocessing Pipeline**: Complete pipeline including blur filtering, normalization, and augmentation
- **Class Imbalance Handling**: Weighted loss function and targeted augmentation for minority classes
- **Two-Stage Transfer Learning**: Head-only training followed by backbone fine-tuning
- **Mixed Precision Training**: Faster training with automatic mixed precision (AMP)
- **Early Stopping**: Prevents overfitting with patience-based early stopping
- **Comprehensive Evaluation**: Confusion matrix, per-class metrics, and training history visualization

## 🛠 Technologies Used

### Deep Learning
- **PyTorch**: Primary deep learning framework for model training
- **torchvision**: Pretrained models (MobileNetV2) and image transformations
- **Mixed Precision**: `torch.cuda.amp` for faster training

### Preprocessing & Computer Vision
- **OpenCV**: Image processing and face cropping
- **MTCNN**: Face detection (uses TensorFlow as backend)
- **Albumentations**: Data augmentation for minority classes
- **scikit-learn**: Train/val/test splitting and evaluation metrics

### Data Visualization
- **Matplotlib**: Training history and confusion matrix plots
- **Seaborn**: Statistical visualizations
- **tqdm**: Progress bars

## 📁 Project Structure

```
Emotion-Detection/
│
├── src/
│   ├── Preprocessing/
│   │   └── main.py              # Data preprocessing pipeline
│   │       # - Face detection & cropping (MTCNN)
│   │       # - Blur filtering (Laplacian variance)
│   │       # - Augmentation for minority classes
│   │       # - Train/val/test splitting
│   │
│   └── training/
│       └── train.py             # Model training script
│           # - EmotionClassifier (MobileNetV2 + custom head)
│           # - Two-stage transfer learning
│           # - Mixed precision training
│           # - Evaluation & visualization
│
├── requirements.txt             # Project dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # Project documentation
```

### Generated Artifacts (gitignored)

The following directories are created during preprocessing/training but are **not committed** to the repository:

```
src/Preprocessing/Data/           # Raw, processed, augmented, and split data
src/training/models/             # Model checkpoints and final model
src/training/results/             # Evaluation metrics and plots
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip package manager
- CUDA-enabled GPU (recommended for faster training, CPU also works)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/MohitRawat017/Emotion-Detection.git
   cd Emotion-Detection
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv myvenv

   # On Windows
   myvenv\Scripts\activate

   # On macOS/Linux
   source myvenv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   > **Note**: The `requirements.txt` includes CUDA-specific PyTorch versions (`torch==2.5.1+cu121`). If you don't have a CUDA GPU, install CPU-only PyTorch separately:
   > ```bash
   > pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   > ```

## 💻 Usage

### Step 1: Data Preprocessing

Organize your raw dataset in the following structure:

```
Data/raw/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

Each subdirectory should contain `.jpg`, `.png`, or `.jpeg` images of faces for that emotion.

Run the preprocessing pipeline:

```bash
cd src/Preprocessing
python main.py
```

This will:
1. **Detect & crop faces** using MTCNN with 25% margin
2. **Filter blurry images** using Laplacian variance (threshold: 100)
3. **Convert to RGB** and resize to 224×224
4. **Augment minority classes** to balance the dataset (target: 70% of majority)
5. **Split into train/val/test** (70%/15%/15%) with stratification
6. **Verify dataset quality** (RGB check, size check, corruption check)

Output is saved to `src/Preprocessing/Data/splits/`.

### Step 2: Model Training

```bash
cd src/training
python train.py
```

The training script performs:

1. **Stage 1 — Head Training** (15 epochs)
   - Backbone frozen, only classifier head trained
   - Learning rate: 1e-4
   - Early stopping patience: 7

2. **Stage 2 — Fine-tuning** (25 epochs)
   - Last 30 backbone layers unfrozen
   - Learning rate: 1e-5 (10× smaller)
   - Early stopping patience: 7

3. **Evaluation**
   - Loads best Stage 2 checkpoint
   - Computes accuracy, precision, recall, F1-score
   - Generates confusion matrix and training history plots

4. **Model Export**
   - Saves final model to `models/final/emotion_model.pth`
   - Saves label mapping to `models/final/label_map.json`
   - Saves metrics to `results/metrics.json`

### Configuration

All hyperparameters are defined in the `Config` class within each script:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model_name` | `mobilenet_v2` | Pretrained backbone |
| `num_classes` | 7 | Emotion categories |
| `batch_size` | 64 | Training batch size |
| `img_size` | 224 | Input image dimensions |
| `learning_rate` | 1e-4 | Stage 1 learning rate |
| `num_epochs_stage1` | 15 | Head-only training epochs |
| `num_epochs_stage2` | 25 | Fine-tuning epochs |
| `early_stopping_patience` | 7 | Epochs without improvement before stopping |
| `mixed_precision` | True | Automatic mixed precision training |

## 📊 Dataset

The raw dataset is **not included** in this repository. Place the images before
running preprocessing. The system is designed for facial emotion datasets with
7 emotion categories:

- **angry**, **disgust**, **fear**, **happy**, **neutral**, **sad**, **surprise**

Compatible datasets:
- **FER2013**: Facial Expression Recognition 2013
- **CK+**: Extended Cohn-Kanade dataset
- **AffectNet**: Large-scale facial expression dataset
- **RAF-DB**: Real-world Affective Faces Database

### Data Format

```
Data/raw/
├── angry/        # *.jpg, *.png images
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

## 🏗 Model Architecture

### EmotionClassifier

```
Input (3 × 224 × 224)
    │
    ▼
┌─────────────────────────────┐
│  MobileNetV2 Backbone        │  (pretrained on ImageNet)
│  - Feature extraction        │
│  - Frozen in Stage 1         │
│  - Last 30 layers unfrozen   │  (Stage 2 fine-tuning)
└─────────────────────────────┘
    │
    ▼  (1280 features)
┌─────────────────────────────┐
│  Custom Classifier Head      │
│  - Dropout(0.3)              │
│  - Linear(1280 → 256)        │
│  - ReLU                      │
│  - Dropout(0.4)              │
│  - Linear(256 → 128)         │
│  - ReLU                      │
│  - Dropout(0.3)              │
│  - Linear(128 → 7)           │  (7 emotion classes)
└─────────────────────────────┘
    │
    ▼
Output logits (7 classes)
```

### Training Strategy

1. **Class Weights**: Inverse frequency weighting to handle class imbalance
2. **Two-Stage Transfer Learning**:
   - Stage 1: Train only the classifier head (backbone frozen)
   - Stage 2: Fine-tune last 30 backbone layers with 10× smaller LR
3. **ReduceLROnPlateau**: Learning rate reduced by 0.5× when validation loss plateaus
4. **Mixed Precision**: FP16 training for faster computation and lower memory usage

## 📈 Results

> **Note:** these numbers are reported from the author's local training run.
> Checkpoints, `metrics.json`, training plots, and the dataset are git-ignored
> and not committed, so the results cannot be re-verified from this repository
> alone. Re-run preprocessing and training to reproduce them.

### Overall Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **58.55%** |
| **Macro F1-Score** | 0.521 |
| **Weighted F1-Score** | 0.592 |

### Per-Class Metrics

| Emotion | Precision | Recall | F1-Score | Support |
|---------|-----------|--------|----------|---------|
| angry | 0.449 | 0.511 | 0.478 | 756 |
| disgust | 0.168 | 0.576 | 0.260 | 66 |
| fear | 0.388 | 0.356 | 0.372 | 615 |
| happy | 0.861 | 0.747 | 0.800 | 1496 |
| neutral | 0.571 | 0.606 | 0.588 | 1150 |
| sad | 0.548 | 0.455 | 0.497 | 1081 |
| surprise | 0.610 | 0.705 | 0.654 | 623 |

### Key Observations

- **Happy** class has the highest F1-score (0.800) — easiest to detect
- **Disgust** class has the lowest F1-score (0.260) — hardest to detect (small support: 66 samples)
- **Surprise** class has good recall (0.705) — well-detected
- Overall accuracy of 58.5% is reasonable for 7-class emotion classification with class imbalance

## ⚠️ Limitations

- **No committed results or weights:** training outputs are git-ignored; see the note under Results.
- **Dataset not included:** you must supply images in `src/Preprocessing/Data/raw/<emotion>/`.
- **Preprocessing pipeline:** run preprocessing before training; expected split paths are relative to `src/Preprocessing` and `src/training` respectively.
- **Hardware:** the CUDA PyTorch pins in `requirements.txt` assume an NVIDIA GPU. Install CPU-only wheels on machines without CUDA.
- **No automated tests:** this repository contains no test suite.

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/improvement`)
3. Make your changes
4. Commit your changes (`git commit -am 'Add new feature'`)
5. Push to the branch (`git push origin feature/improvement`)
6. Create a Pull Request

### Areas for Contribution

- [ ] Add more emotion categories
- [ ] Implement real-time video detection
- [ ] Optimize model performance (try EfficientNet, ResNet)
- [ ] Add web interface for inference
- [ ] Add unit tests
- [ ] Improve disgust class detection (lowest F1-score)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Contact

**Mohit Rawat**

- GitHub: [@MohitRawat017](https://github.com/MohitRawat017)
- Project Link: [https://github.com/MohitRawat017/Emotion-Detection](https://github.com/MohitRawat017/Emotion-Detection)

---

⭐ Star this repository if you find it helpful!

🐛 Found a bug? [Open an issue](https://github.com/MohitRawat017/Emotion-Detection/issues)

💡 Have a suggestion? [Start a discussion](https://github.com/MohitRawat017/Emotion-Detection/discussions)
# 🔍 Face Recognition Model Bake-off

**Clean, Professional iOS Face Recognition Evaluation Framework**

A well-structured, easy-to-use framework for evaluating face recognition models for iOS deployment. Compare accuracy, performance, memory usage, and Core ML compatibility to find the best face-embedding model for iOS photo libraries.

## ✨ Key Features

- **🎯 iOS-Focused**: Memory constraints, Core ML conversion, iPhone performance estimation
- **📊 Comprehensive Metrics**: Retrieval accuracy, similarity analysis, child-adult confusion
- **🚀 Easy to Use**: Simple CLI commands and interactive dashboard
- **🧹 Clean Structure**: Well-organized, professional codebase
- **⚡ Fast Setup**: One-command installation and testing

## 🚀 Quick Start

### Interactive Face Recognition Dashboard (NEW!)

#### Quick Setup
```bash
# Automated setup (recommended)
python setup_dashboard.py

# Manual setup
pip install -r requirements.txt
mkdir -p data/seeds/person01 data/seeds/person02 data/seeds/person03 data/gallery

# Add photos and launch
python dashboard.py
```

#### Troubleshooting
If you see "No models could be initialized":

```bash
# 1. Test model imports
python test_models.py

# 2. Install core dependencies
pip install insightface opencv-python streamlit

# 3. Test InsightFace specifically
python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(); app.prepare(ctx_id=-1)"
```

### Traditional Batch Evaluation

```bash
# 1. Setup (one-time)
pip install -r requirements.txt

# 2. Test Environment
python test_setup.py

# 3. Run evaluation
python main.py --seeds data/seeds --gallery data/gallery

# 4. View results
python dashboard.py

# Or use batch commands
run.bat test
run.bat eval data/seeds data/gallery
run.bat dashboard
```

## 🔍 Interactive Face Recognition Dashboard

The new interactive dashboard allows you to:

### 🎯 Core Features
- **Person Selection**: Choose target person from seeds folder dropdown
- **Model Selection**: Compare multiple face recognition models simultaneously
- **Real-time Processing**: Extract embeddings and compute similarities on-demand
- **Visual Results**: View top-K ranked gallery photos with similarity scores
- **TP/FP Indicators**: Green borders for correct matches, red for incorrect matches
- **Adjustable K**: Show top 10, 25, 50, or 100 results
- **Model Comparison**: Switch between models to see ranking differences

### 📁 Data Structure
```
data/
├── seeds/           # Target person photos (2-5 each)
│   ├── person01/    # John's photos
│   │   ├── photo1.jpg
│   │   ├── photo2.jpg
│   │   └── photo3.jpg
│   ├── person02/    # Sarah's photos
│   │   └── ...
│   └── person03/    # Mike's photos
│       └── ...
└── gallery/         # Search photos (hundreds/thousands)
    ├── img001.jpg
    ├── img002.jpg
    └── ...
```

### 🎮 Example Workflow
1. Select "John" as target person
2. Select "buffalo_s" as model
3. Dashboard shows top 50 gallery photos ranked by similarity to John's seed photos
4. Visual verification: Photos 1-8 are John (green ✅ TP), photo 9 is Sarah (red ❌ FP)
5. Switch to "buffalo_l" model to see how rankings differ
6. Compare which model ranks correct photos highest and has fewer false positives

## 📋 Models Evaluated

### Available Models
- **Buffalo_L** (`buffalo_l`): High-accuracy InsightFace model (512D)
- **Buffalo_S** (`buffalo_s`): Lightweight MobileFaceNet-based model (512D)
- **Buffalo_M** (`buffalo_m`): Medium ArcFace ResNet50-based model (512D)
- **W600K MobileFaceNet** (`w600k_mbf`): Pure MobileFaceNet architecture (512D)
- **GlintR100** (`glintr100`): Large-scale trained ArcFace ResNet100 model (512D)

## 📊 Evaluation Metrics

### Retrieval Performance
- Precision@50, Precision@100
- Recall@50, Recall@100
- mAP (mean Average Precision)
- TPR@FPR=1e-3, TPR@FPR=1e-4

### iOS Deployment
- **Inference-only memory tracking** (excludes model loading overhead)
- Memory usage per inference (target: <50MB per photo)
- Latency (target: <50ms)
- Core ML model size (target: <50MB)
- iPhone 14 performance estimation

### Quality Analysis
- Child-adult confusion rate
- Similarity score distributions
- Optimal threshold selection
- Small/side face performance

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Quick Install
```bash
# Clone repository
git clone <repository-url>
cd face-recognition-bakeoff

# Install dependencies
pip install -r requirements.txt

# Test setup
python test_setup.py
```

## 📖 Usage

### Command Line Interface

```bash
# Basic evaluation
python main.py --seeds data/seeds --gallery data/gallery

# With data cleaning
python main.py --seeds data/seeds --gallery data/gallery --clean

# Custom configuration
python main.py --seeds data/seeds --gallery data/gallery --config custom.yaml
```

### Interactive Dashboard

```bash
# Launch dashboard (simple)
python dashboard.py

# Or directly with Streamlit
streamlit run dashboard/app.py
```

### Testing Setup

```bash
# Test if everything is working
python test_setup.py
```

### 📱 CoreML Conversion & iOS Deployment

```bash
# Convert specific model to CoreML
run.bat coreml buffalo_l

# Convert all models to CoreML (buffalo_l, buffalo_s, buffalo_m, w600k_mbf, glintr100)
run.bat coreml all

# Comprehensive evaluation with CoreML export
run.bat comprehensive data/seeds data/gallery

# Analyze existing results
run.bat analyze
```

### 📊 Comprehensive Analysis Features

The framework now provides advanced analysis capabilities:

- **🧠 Peak Memory Usage**: Track memory consumption during inference
- **👶 Child-Adult Confusion**: Analyze age-group recognition accuracy
- **📱 iOS Compatibility**: Assess deployment readiness for iOS
- **🏆 Model Ranking**: Automatic top-2 model selection
- **📦 Export Formats**: ONNX and CoreML for deployment
- **📋 Deployment Report**: One-page recommendation with thresholds

## 📁 Project Structure

```
face-recognition-bakeoff/
├── 📄 README.md                    # This file
├── 📄 run.bat                      # Easy commands
├── 📄 test_setup.py                # Setup validation
├── 📄 dashboard.py                 # Dashboard launcher
├── 📄 main.py                      # Main evaluation script
├── 📁 config/                      # Configuration files
│   └── models.yaml                 # Model configurations
├── 📁 data/                        # Dataset directory
│   ├── seeds/                      # Seed images
│   └── gallery/                    # Gallery images
├── 📁 src/                         # Source code
│   ├── models/                     # Model implementations
│   ├── evaluation/                 # Evaluation metrics
│   └── utils/                      # Utilities & CoreML converter
├── 📁 scripts/                     # Advanced scripts
│   ├── comprehensive_evaluation.py # Full analysis with CoreML
│   └── convert_to_coreml.py        # CoreML conversion

├── 📁 dashboard/                   # Streamlit dashboard
│   └── app.py                      # Dashboard implementation
└── 📁 outputs/                     # Results directory
    ├── evaluations/                # Model evaluation results
    │   └── {model_name}/           # Individual model results
    ├── models/                     # Converted models
    │   ├── coreml/                 # Core ML models (.mlmodel)
    │   └── onnx/                   # ONNX models
    ├── conversions/                # Conversion summaries
    └── reports/                    # Analysis reports
```

## 🎯 Sprint Goals

### Core Features (40%)
- ✅ Clean, professional framework
- ✅ Tier 1 models with full metrics
- ✅ Interactive dashboard
- ✅ iOS-specific evaluation

### Final Delivery (60%)
- ✅ All 5 models evaluated (buffalo_l, buffalo_s, buffalo_m, w600k_mbf, glintr100)
- ✅ Core ML conversion pipeline
- ✅ Comprehensive artifacts with inference-only memory tracking
- ✅ Final recommendation with iOS deployment insights

## 📊 Expected Outputs

### Per-Model Results
- `{model}_results.json`: Detailed metrics
- `{model}_similarity_distributions.png`: Score analysis
- `{model}.mlmodel`: Core ML conversion (if successful)

### Comparison Reports
- `model_comparison.csv`: Cross-model comparison
- `evaluation_summary.json`: Overall results
- `roc_curves.png`: Performance visualization

### Final Deliverable
- One-page recommendation with:
  - Best out-of-box model
  - Best for iOS production
  - Deployment risk assessment
  - Next steps

## 🔧 Configuration

Models and evaluation settings are configured in `config/models.yaml`:

```yaml
models:
  buffalo_l:
    name: "Buffalo_L"
    type: "insightface"
    model_name: "buffalo_l"
    embedding_dim: 512

  buffalo_s:
    name: "Buffalo_S (MobileFaceNet)"
    type: "insightface"
    model_name: "buffalo_s"
    embedding_dim: 512

  buffalo_m:
    name: "Buffalo_M (ArcFace ResNet50)"
    type: "insightface"
    model_name: "buffalo_m"
    embedding_dim: 512

  w600k_mbf:
    name: "w600kmbf (pure MobileFaceNet)"
    type: "insightface"
    model_name: "w600k_mbf"
    embedding_dim: 512

  glintr100:
    name: "Glintr100 (ArcFace ResNet100)"
    type: "insightface"
    model_name: "antelopev2"
    embedding_dim: 512

evaluation:
  similarity_metric: "cosine"
  top_k_values: [10, 25, 50, 100]
  fpr_targets: [1e-3, 1e-4]
  child_adult_evaluation: true
  inference_memory_tracking: true  # Measures memory increase per inference only
```

## 🧪 Testing

```bash
# Run setup tests
python test_setup.py

# Or using batch file
run.bat test
```

## 📦 Model Zoo
https://github.com/deepinsight/insightface/tree/master/python-package#model-zoo


**Ready to find the best face recognition model for iOS? Let's go! 🚀**

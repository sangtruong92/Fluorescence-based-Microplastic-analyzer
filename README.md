# Fluorescence-based Microplastic Analyzer (FL-MPA)

**Advanced computer vision and machine learning software for detecting, analyzing, and classifying microplastic particles in microscopy images.**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Requirements & Dependencies](#requirements--dependencies)
- [Project Structure](#project-structure)
- [Usage Guide](#usage-guide)
- [Analysis Methods](#analysis-methods)
- [Image Generation](#image-generation)
- [Machine Learning Models](#machine-learning-models)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Features

### Analysis Methods
- **Quick Analysis**: Fast screening with Otsu thresholding
- **Deep Analysis**: Comprehensive shape detection with RGB multi-channel processing
- **Watershed Segmentation**: Separates touching/overlapping particles
- **Adaptive Analysis**: Handles uneven illumination and complex backgrounds
- **Edge Detection**: Identifies well-defined particle boundaries

### Microscopy Support
- **Brightfield Microscopy**: White background, dark particles
- **Fluorescent Microscopy**: Dark background, bright particles (auto-detected)
- **USB Camera Integration**: Real-time capture and analysis
- **ESP32-CAM Support**: Network-based image capture

### Shape Classification
Automatic classification into 5 morphometric categories:

| Shape | Characteristics | Aspect Ratio | Circularity | Use Case |
|-------|-----------------|--------------|-------------|----------|
| **Microbead/Pellet** | Spherical | 1.0-1.5 | > 0.82 | Microbeads, pellets |
| **Fiber/Filament** | Elongated threads | > 3.0 | < 0.55 | Fibers, filaments |
| **Fragment** | Irregular pieces | 1.2-3.0 | 0.38-0.72 | Broken particles |
| **Film** | Thin sheets | Variable | < 0.50 | Plastic films |
| **Irregular** | Miscellaneous | < 3.0 | < 0.55 | Unclassified |

### Additional Features
- Color analysis (HSV-based with fluorescent support)
- Synthetic dataset generation with ground truth
- YOLO v8 dataset export for training
- HTML benchmark reports with precision/recall/F1-score
- Side-by-side comparison mode
- Batch processing capabilities
- **Synthetic Data Generation:** Create training datasets with known ground truth
- **YOLO Dataset Export:** Generate YOLOv8-compatible training data
- **Benchmark Reports:** HTML reports with precision, recall, F1-score
- **Comparison Mode:** Side-by-side Quick vs Deep analysis
- **Color Analysis:** HSV-based classification with fluorescent support
- **Camera Calibration:** Convert pixel measurements to real-world micrometers

### Recent Updates Integrated from a Colleague's Branch

The combined project includes the following additions and improvements from a
colleague's code:

- **A REST API for application integrations**, with endpoints for image
  analysis, batch benchmarking, calibration, and synthetic-data generation.
- **More reliable YOLO benchmarking**, including consistent class labels,
  object-level matching by bounding-box overlap, raw-detection tracking, and
  saved benchmark snapshots for reviewing results.
- **Improved synthetic-data and YOLO export workflows**, using particle
  bounding boxes derived from the generated masks and including updated YOLO
  model versions.
- **Analysis and calibration refinements**, plus clearer diagnostics, API
  documentation, and regression tests for the benchmark and export workflows.

See the [development changelog](docs/development_changelog.md) for a detailed
technical walkthrough, the [YOLO evaluation audit](docs/yolo_evaluation_audit_and_retrain_plan.md)
for the model and benchmark findings, and the
[benchmark comparison](docs/benchmark_compare_before_after.md) for before-and-after
results. The Raspberry Pi AI Camera support and low-light image handling are
also retained in this combined version.

### Camera Setup Controls

Open **Capture from Camera** and select a supported camera to see its available
settings in the live preview. Camera settings are saved per device and reused
the next time it is opened.

- **Raspberry Pi AI Camera:** available Picamera2 controls, such as exposure,
  brightness, gain, and focus, are shown when the camera supports them.
- **Windows USB cameras:** available focus modes, exposure settings, and image
  adjustments are shown when supported by the camera driver.

Controls vary by camera and driver. For example, manual focus is only possible
with a camera that has an adjustable focus mechanism; unsupported controls are
not available to the application. USB camera setup controls currently use the
Windows Qt Multimedia backend.

### Camera Calibration & Size Measurement

Calculate real-world particle sizes from camera images:

```python
from src.core.calibration import CameraCalibration

# Calibrate with reference object (e.g., 100 μm bead)
calib = CameraCalibration()
calib.calibrate_from_reference(reference_size_um=100, measured_pixels=40)

# Convert measurements
diameter_um = calib.calculate_real_diameter(area_pixels=500)  # → 63.1 μm
calib.save_calibration('calibration.json')
```

**GUI Features:**
- **Interactive calibration dialog** - Input camera parameters or use reference object
- **Real-time size conversion** - Results table shows Area (μm²), Diameter (μm)
- **Size distribution graphs** - Visualize particle sizes in micrometers
- **Size category analysis** - Automatic categorization (Nano, Micro, Macro)

**Documentation:**
- **[Quick Reference](docs/calibration_quick_reference.md)** - 3-step calibration guide
- **[Complete Guide](docs/camera_calibration_guide.md)** - Comprehensive documentation
- **[Tutorial](docs/calibration_tutorial.md)** - Step-by-step hands-on examples
- **[Math Reference](docs/calibration_math_reference.md)** - Formulas and theory
- **[GUI Guide](CALIBRATION_GUI_GUIDE.md)** - Interface usage
- **[Size Visualization](SIZE_VISUALIZATION_GUIDE.md)** - Chart types and features

See **[docs/README.md](docs/README.md)** for full documentation index.

---

## 📦 Installation

### Prerequisites
- **Python 3.8 or higher**
- **Git** (for cloning the repository)
- **pip** (Python package manager)

### Windows Installation

#### Step 1: Clone Repository
```powershell
D:
git clone https://github.com/sangtruong92/SoftWare_MicroPlastic_Detection.git
cd "Fluorescence-based Microplastic Analyzer"
```

#### Step 2: Create Virtual Environment (Recommended)
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

#### Step 3: Install Dependencies
```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

#### Step 4: Verify Installation
```powershell
python main.py --system-info
```

### macOS Installation

#### Step 1: Clone Repository
```bash
cd ~/Documents
git clone https://github.com/sangtruong92/SoftWare_MicroPlastic_Detection.git
cd "Fluorescence-based Microplastic Analyzer"
```

#### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

#### Step 3: Install Dependencies
```bash
# Upgrade pip
python3 -m pip install --upgrade pip

# Install required packages
pip3 install -r requirements.txt

# For macOS: Install additional system dependencies
brew install libomp  # Required for OpenCV
```

#### Step 4: Verify Installation
```bash
python main.py --system-info
```

### Linux Installation

#### Step 1: Clone Repository
```bash
cd ~/Projects
git clone https://github.com/sangtruong92/SoftWare_MicroPlastic_Detection.git
cd "Fluorescence-based Microplastic Analyzer"
```

#### Step 2: Install System Dependencies
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y python3-dev python3-pip
sudo apt-get install -y libgl1-mesa-glx libglib2.0-0  # For OpenCV
sudo apt-get install -y libxkbcommon-x11-0  # For PyQt5

# Raspberry Pi AI Camera (libcamera/Picamera2)
sudo apt-get install -y python3-picamera2 libcamera-apps
libcamera-hello  # Verify that the camera is detected

# Fedora/RHEL
sudo dnf install -y python3-devel
sudo dnf install -y mesa-libGL glib2  # For OpenCV
```

#### Step 3: Create Virtual Environment
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

On Raspberry Pi, Picamera2 is installed by apt. If you use a virtual
environment, create it with `--system-site-packages` so the application can
import Picamera2:

```bash
python3 -m venv --system-site-packages venv
```

#### Step 4: Install Python Dependencies
```bash
# Upgrade pip
python3 -m pip install --upgrade pip

# Install required packages
pip3 install -r requirements.txt
```

#### Step 5: Verify Installation
```bash
python main.py --system-info
```

---

## 📚 Requirements & Dependencies

### Core Dependencies

```
opencv-python>=4.6.0          # Computer vision library
numpy>=1.22.0                 # Numerical computing
scipy>=1.8.0                  # Scientific computing
scikit-image>=0.19.0          # Image processing
matplotlib>=3.5.0             # Plotting and visualization
pandas>=1.4.0                 # Data manipulation
PyQt5>=5.15.0                 # GUI framework
Pillow>=9.0.0                 # Image I/O
```

### Machine Learning (Optional)

```
torch>=1.12.0                 # PyTorch - Deep learning framework
torchvision>=0.13.0           # Vision models
ultralytics>=8.0.0            # YOLO v8 models
tensorboard>=2.9.0            # TensorBoard visualization
```

### Check Installed Packages

```bash
# List all installed packages
pip list

# Check specific package version
pip show package_name

# Export requirements (for future use)
pip freeze > requirements_current.txt
```

---

## 🗂️ Project Structure

```
Fluorescence-based Microplastic Analyzer/
│
├── src/                              # Main source code
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── quick_analyzer.py        # Fast analysis algorithm
│   │   ├── deep_analyzer.py         # Deep analysis with morphometrics
│   │   ├── ml_benchmark_analyzer.py # ML-based analysis
│   │   └── watershed_analyzer.py    # Watershed segmentation
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── image_processor.py       # Image preprocessing
│   │   ├── feature_extractor.py     # Feature extraction
│   │   ├── shape_classifier.py      # Shape classification
│   │   └── color_analyzer.py        # Color analysis
│   │
│   ├── data_generation/
│   │   ├── __init__.py
│   │   ├── synthetic_generator.py   # Synthetic image generation
│   │   ├── yolo_exporter.py         # YOLO dataset export
│   │   └── ground_truth_generator.py # Ground truth data
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── yolo_detector.py         # YOLO v8 model interface
│   │   ├── model_trainer.py         # Model training scripts
│   │   └── model_evaluator.py       # Evaluation metrics
│   │
│   └── gui/
│       ├── __init__.py
│       ├── main_window.py           # Main GUI window
│       ├── dialogs/                 # Dialog windows
│       └── styles/                  # GUI themes and styles
│
├── config/                           # Configuration files
│   ├── __init__.py
│   ├── constants.py                 # Application constants
│   ├── settings.py                  # Default settings
│   └── shape_thresholds.py          # Shape classification thresholds
│
├── models/                           # Pre-trained models
│   ├── YoloV8s_v3/
│   │   ├── best.pt                  # Best YOLOv8s model
│   │   └── last.pt                  # Latest checkpoint
│   ├── Yolov8Seg_v1/                # Segmentation models
│   └── FPT_Team_Yolo26/             # Custom models
│
├── main.py                          # Application entry point
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
└── .gitignore                       # Git ignore rules
```

---

## 🚀 Quick Start

### Windows Desktop App

The desktop build opens the existing HTML interface in a native window and runs
the FastAPI backend on an isolated loopback port.

```powershell
python -m pip install -r requirements.txt
python desktop_app.py
```

To use your own YOLO model, open the **Machine Learning (YOLO)** panel, click
**Import model file (.pt)** and choose the weights file. It is copied to
`src/ml/<file name>/best.pt` (or `%LOCALAPPDATA%\MicroplasticAnalyzer\models` for
the packaged `.exe`) and stays available after a restart. Only import files you
trust: loading a `.pt` file can run code stored inside it.

#### Cameras

In the **Camera** panel, choose **USB or built-in camera** or **Raspberry Pi
(network)** and press **Connect**. The live preview opens and the settings your
camera supports appear below it. They are saved for each camera. For a Raspberry
Pi, first start the [camera service](raspberry_pi/README.md) on it.

#### Sizes in micrometers

Load a picture, click **Calibrate Camera**, choose **Measure in the picture** and
drag a line along an object of known size. Calibrate again whenever the
magnification or the picture resolution changes.

#### Benchmark

Click **Run ML Benchmark** and choose a dataset folder. For a YOLO dataset the
test images are used. The result shows precision, recall and F1 score with a
link to the full report.

See [what changed in the combined version](docs/combined_version_improvements.md)
for all improvements, test results and next steps.

Build a standalone Windows executable:

```powershell
.\build_desktop.ps1
```

The generated executable is written to:

```text
dist\MicroplasticAnalyzer.exe
```

### Launch GUI Application
```powershell
# Windows
python main.py --gui

# macOS/Linux
python3 main.py --gui
```

### Run the ML Benchmark on `DataSimulation`

1. Start the GUI and load a YOLO model.
2. Select **Run ML Benchmark** → **Batch Processing (Folder)** → **Load Image Folder**.
3. Select the `DataSimulation` folder, or the dataset's `images/test` folder.
   When a dataset root is selected, the application automatically uses its
   `test` split when available.

The `DataSimulation` test split contains 100 images and 5,000 annotated
particles. Its detailed ground-truth text predates the bounding-box field;
the application reads each image's matching YOLO label file to supply those
boxes for spatial evaluation. **Single Image (Current)** runs analysis on the
current image and does not load batch ground truth.

### Command Line Quickstart

#### Quick Analysis
```bash
python main.py --quick-analyze image.jpg --output results.json
```

#### Deep Analysis
```bash
python main.py --deep-analyze image.jpg --output detailed_results.json
```

#### Generate Synthetic Data
```bash
# Generate 100 mixed-shape fluorescent images
python main.py --generate-data 100 --output-dir data/synthetic

# Generate 50 fiber-only images
python main.py --generate-data 50 --shape-type "Fiber only" --num-particles 20
```

#### Show System Info
```bash
python main.py --system-info
```

#### Display Classification Thresholds
```bash
python main.py --show-thresholds
```

---

## 🔧 Analysis Methods

### 1. Quick Analysis (Basic)
**Best for:** Real-time screening, large batches

```bash
python main.py --quick-analyze image.jpg --output results.json
```

**Features:**
- Otsu thresholding for fast segmentation
- Basic morphometric parameters
- Suitable for uniform illumination
- ~100-200 particles per second

### 2. Deep Analysis (Advanced)
**Best for:** Detailed classification, with selectable segmentation methods. The default `basic` method favors precision; `advanced` and `watershed` are more sensitive and may increase both recall and false positives.

```bash
python main.py --deep-analyze image.jpg --output detailed_results.json
```

**Features:**
- Selectable Otsu, adaptive, multi-channel RGB, and watershed segmentation
- Complete morphometric metrics
- Shape classification (5 categories)
- ~10-50 particles per second

### 2.1 Advanced
-	Multi-channel RGB analysis
-	Auto-detects background type (dark/white)
-	Best for: Complex images with varying contrast, bright backgrounds, and higher detection sensitivity

### 2.2 Watershed Segmentation
**Best for:** Touching/overlapping particles

**Parameters:**
- Separates clustered particles
- Slower processing
- Higher accuracy for complex samples

### 2.3 Adaptive Analysis
**Best for:** Variable illumination

**Features:**
- Automatic threshold adaptation
- Local contrast enhancement
- Robust to lighting variations

---

## 🎨 Image Generation

### Generate Synthetic Training Data

#### Basic Syntax
```bash
python main.py --generate-data N [OPTIONS]
```

#### Options

| Option | Values | Default | Description |
|--------|--------|---------|-------------|
| `--shape-type` | Mixed, Fiber, Filament, Microbead, Clean, Custom | Mixed | Which shapes to generate |
| `--color-type` | Fluorescent, Natural, Mixed Colors | Fluorescent | Color scheme |
| `--num-particles` | 1-50+ | 15 | Particles per image |

#### Examples

**Generate 100 mixed images:**
```bash
python main.py --generate-data 100 --output-dir data/synthetic
```

**Generate 50 fiber-only images:**
```bash
python main.py --generate-data 50 --shape-type "Fiber only" --num-particles 20 --output-dir data/fibers
```

**Generate images with natural colors:**
```bash
python main.py --generate-data 100 --color-type "Natural" --output-dir data/natural
```

### Generated Files

Each generated image produces:
- `synthetic_XXXX.png` - The synthetic image
- `synthetic_XXXX_gt.json` - Ground truth annotations

**Ground Truth Format:**
```json
{
  "image_size": [512, 512],
  "particles": [
    {
      "id": 1,
      "shape": "Fiber",
      "color": "Green",
      "bounding_box": [x, y, width, height],
      "mask": "polygon_coordinates",
      "area": 245.5,
      "circularity": 0.23,
      "aspect_ratio": 4.2
    }
  ]
}
```

---

## 🔍 Preprocessing Methods

### Available Methods

1. **Otsu Thresholding** (Automatic)
   - Best for: Uniform backgrounds
   - No parameter tuning needed
   
2. **Adaptive Thresholding**
   - Best for: Uneven illumination
   - Block size: 11-51 pixels (default: 31)
   
3. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**
   - Best for: Low contrast images
   - Improves visibility of faint particles
   
4. **Bilateral Filtering**
   - Smooths noise while preserving edges
   - Parameters: diameter=9, sigmaColor=75, sigmaSpace=75

### Preprocessing Parameters

```python
from config.settings import PreprocessingParams

# Create parameters
params = PreprocessingParams(
    method='advanced',           # 'quick', 'advanced', 'adaptive'
    min_area=10,                 # Minimum particle area (pixels²)
    max_area=10000,              # Maximum particle area
    threshold_value=127,         # Manual threshold (0-255)
    use_clahe=True,              # Enhanced contrast
    clahe_clip_limit=2.0,        # CLAHE strength
    morphological_kernel=5        # Kernel size for morphological ops
)
```

---

## 🤖 Machine Learning Models

### Pre-trained Models

#### YOLOv8s (Nano)
- **File:** `models/YoloV8s_v3/best.pt`
- **Size:** ~21 MB
- **Speed:** 45-100 FPS
- **Best for:** General detection, real-time processing

#### YOLOv8 Segmentation
- **File:** `models/Yolov8Seg_v1/best.pt`
- **Size:** ~40 MB
- **Speed:** 30-60 FPS
- **Best for:** Precise boundaries, pixel-level masks

### Using Pre-trained Models

```python
from src.ml import YoloDetector

# Initialize detector
detector = YoloDetector(model_path='models/YoloV8s_v3/best.pt')

# Run detection
results = detector.detect(image)

# Get predictions
for detection in results:
    print(f"Class: {detection['class']}")
    print(f"Confidence: {detection['confidence']:.2%}")
    print(f"Box: {detection['bbox']}")
```

### Training Custom Models

```bash
# Export dataset in YOLO format
python main.py --export-yolo --input data/annotated --output data/yolo_dataset

# Train model (requires ultralytics and PyTorch)
yolo detect train data=data/yolo_dataset/data.yaml model=yolov8s.pt epochs=100
```

---

## ✅ Testing Models

### Evaluate Pre-trained Models

```python
from src.ml import ModelEvaluator
from src.analysis import DeepAnalyzer

# Load test dataset
test_images = ['test1.jpg', 'test2.jpg', 'test3.jpg']

# Run analysis on test set
analyzer = DeepAnalyzer()
results = []

for image_path in test_images:
    result = analyzer.analyze(image_path)
    results.append(result)

# Generate benchmark report
evaluator = ModelEvaluator()
evaluator.generate_report(results, output_path='benchmark_report.html')
```

### Accuracy Metrics

Metrics calculated:
- **Precision:** True Positives / (True Positives + False Positives)
- **Recall:** True Positives / (True Positives + False Negatives)
- **F1-Score:** 2 × (Precision × Recall) / (Precision + Recall)
- **IoU (Intersection over Union):** For bounding box accuracy
- **Dice Coefficient:** Segmentation mask overlap

---

## 📖 Usage Guide

### GUI Application

#### 1. Launch Application
```bash
python main.py --gui
```

#### 2. Capture or Load Image
- **Capture from Camera:** USB Camera or ESP32-CAM
- **Load from File:** Select image from disk
- **Batch Process:** Process multiple images

#### 3. Select Analysis Method
- **Quick:** Fast screening
- **Deep:** Detailed analysis
- **Adaptive:** Variable lighting
- **ML:** Machine learning detection

#### 4. Configure Parameters
- Adjust preprocessing settings
- Set classification thresholds
- Choose output format

#### 5. Run Analysis
- Click "Analyze" button
- Monitor progress
- View results in real-time

#### 6. Export Results
- Save as JSON, CSV, or images
- Generate HTML report
- Export YOLO dataset

### Python API

#### Basic Analysis
```python
import cv2
from src.analysis import QuickAnalyzer
from config.settings import PreprocessingParams

# Load image
image = cv2.imread('sample.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Analyze
analyzer = QuickAnalyzer()
params = PreprocessingParams(method='advanced')
result = analyzer.analyze(image, params)

# Process results
print(f"Detected: {result.num_detections} particles")
for feature in result.features:
    print(f"  {feature['shape']}: Area={feature['area']:.1f}")
```

#### Batch Processing
```python
from pathlib import Path
from src.analysis import DeepAnalyzer

# Process multiple images
image_dir = Path('images/')
analyzer = DeepAnalyzer()

for image_file in image_dir.glob('*.jpg'):
    result = analyzer.analyze(str(image_file))
    print(f"{image_file.name}: {result.num_detections} particles")
```

---

## 📊 API Reference

### Main Classes

#### QuickAnalyzer
```python
from src.analysis import QuickAnalyzer

analyzer = QuickAnalyzer()
result = analyzer.analyze(image, preprocessing_params)
```

**Returns:**
- `num_detections` - Number of particles found
- `features` - List of detected particles with properties
- `processing_time` - Time taken in seconds

#### DeepAnalyzer
```python
from src.analysis import DeepAnalyzer

analyzer = DeepAnalyzer()
result = analyzer.analyze(image, preprocessing_params)
```

**Returns:**
- All QuickAnalyzer results plus:
- `fiber_count` - Number of detected fibers
- `avg_processing_per_object` - Time per particle

#### SyntheticDataGenerator
```python
from src.data_generation import SyntheticDataGenerator
from config.settings import SyntheticImageParams

generator = SyntheticDataGenerator()
params = SyntheticImageParams(
    shape_type='Mixed',
    color_type='Fluorescent',
    num_particles=15
)
image, ground_truth = generator.generate(params)
```

---

## 💡 Examples

### Example 1: Analyze Single Image
```bash
# Windows
python main.py --deep-analyze sample.jpg --output result.json

# macOS/Linux
python3 main.py --deep-analyze sample.jpg --output result.json
```

### Example 2: Generate Training Dataset
```bash
# Create 500 synthetic images for training
python main.py --generate-data 500 --output-dir data/training --num-particles 20
```

### Example 3: Batch Analysis with Python
```python
import json
from pathlib import Path
from src.analysis import DeepAnalyzer
from config.settings import PreprocessingParams

analyzer = DeepAnalyzer()
params = PreprocessingParams(method='advanced', min_area=5)

results = {}
for image_path in Path('images').glob('*.jpg'):
    result = analyzer.analyze(str(image_path), params)
    results[image_path.name] = {
        'num_particles': result.num_detections,
        'processing_time': result.processing_time,
        'particles': [
            {
                'id': f['id'],
                'shape': f['shape'],
                'area': f['area']
            }
            for f in result.features
        ]
    }

# Save results
with open('batch_results.json', 'w') as f:
    json.dump(results, f, indent=2)
```

---

## 🐛 Troubleshooting

### Common Issues

#### Issue: "ModuleNotFoundError: No module named 'PyQt5'"
**Solution:**
```bash
pip install PyQt5
# or use conda
conda install pyqt
```

#### Issue: "ImportError: libGL.so.1" (Linux)
**Solution:**
```bash
sudo apt-get install libgl1-mesa-glx
```

#### Issue: "ImportError: No module named 'torch'" (ML features)
**Solution:**
```bash
# CPU version
pip install torch torchvision

# GPU version (NVIDIA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### Issue: Application runs slowly
**Solution:**
1. Use Quick Analysis instead of Deep Analysis
2. Reduce image resolution
3. Decrease `min_area` parameter
4. Use GPU acceleration if available

### Getting Help

- Check `requirements.txt` for dependency versions
- Review error messages in console output
- See `docs/` folder for detailed guides
- Open an issue on GitHub with:
  - Python version
  - OS and OS version
  - Full error message
  - Steps to reproduce

---

## 📝 Command Line Reference

```bash
# Launch GUI
python main.py --gui

# Quick analysis
python main.py --quick-analyze IMAGE.jpg --output results.json

# Deep analysis
python main.py --deep-analyze IMAGE.jpg --output results.json

# Generate synthetic data
python main.py --generate-data 100 --output-dir data/synthetic

# Show shape thresholds
python main.py --show-thresholds

# Display system information
python main.py --system-info

# Help
python main.py --help
```

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

```
MircrosPlastic_Software/
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
├── calibration.json        # Camera calibration data (created after first calibration)
├── config/
│   ├── constants.py        # Shape thresholds, color definitions
│   └── settings.py         # Preprocessing parameters
├── src/
│   ├── analysis/           # Quick, Deep, and ML Benchmark analyzers
│   ├── core/               # Image processing, shape analysis
│   │   └── calibration.py  # Camera calibration module
│   ├── data_generation/    # Synthetic image generator
│   ├── gui/                # PyQt5 interface
│   └── ml/                 # YOLO integration, incl. src/ml/<version>/best.pt (pre-trained weights)
├── desktop_app.py          # Desktop interface (recommended)
├── web/                    # Page shown by the desktop interface
├── raspberry_pi/           # Camera service that runs on a Raspberry Pi
├── api/                    # FastAPI backend for frontend integration (run_api.py)
├── examples/               # Runnable demo scripts (not pytest tests)
├── docs/                   # Documentation
│   ├── README.md           # Documentation index
│   ├── camera_calibration_guide.md
│   ├── calibration_tutorial.md
│   ├── calibration_quick_reference.md
│   └── calibration_math_reference.md
└── benchmark_results/      # Generated reports
```

---

## � Contributors
- **Sang Truong** - Contributor - [sangtruong92](https://github.com/sangtruong92)
- **CV Son** - Contributor - cvson@utexas.edu

---

## �📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 📬 Contact & Support

- **GitHub:** [github.com/sangtruong92/SoftWare_MicroPlastic_Detection](https://github.com/sangtruong92/SoftWare_MicroPlastic_Detection)
- **Issues:** Report bugs and request features via [GitHub Issues](https://github.com/sangtruong92/SoftWare_MicroPlastic_Detection/issues)

---

## 📚 References

- OpenCV Documentation: https://docs.opencv.org/
- YOLOv8 Documentation: https://docs.ultralytics.com/
- PyQt5 Documentation: https://www.riverbankcomputing.com/static/Docs/PyQt5/
- Scientific Papers on Microplastic Analysis: See `docs/` folder

---

## ✨ Acknowledgments

Built with contributions from the microplastic research community.

**Last Updated:** March 24, 2026

## Configuration

Key settings in `config/constants.py`:

```python
# Shape classification thresholds
SHAPE_THRESHOLDS = {
    'Microbead': {'circularity_min': 0.60, 'eccentricity_max': 0.60},
    'Fiber': {'aspect_ratio_min': 2.5, 'eccentricity_min': 0.70},
    'Fragment': {'circularity_min': 0.38, 'circularity_max': 0.72},
    'Irregular': {'circularity_max': 0.50}
}

# Background detection
BG_WHITE_THRESHOLD = 200  # Brightfield detection
BG_BLACK_THRESHOLD = 50   # Fluorescent detection
```

## Documentation

| Document | Description |
|----------|-------------|
| [docs/INSTALL.md](docs/INSTALL.md) | Detailed installation guide |
| [docs/USAGE.md](docs/USAGE.md) | Complete usage reference |
| [docs/PREPROCESSING_GUIDE.md](docs/PREPROCESSING_GUIDE.md) | Preprocessing method details |
| [BUILD_MACOS_GUIDE.md](BUILD_MACOS_GUIDE.md) | Building macOS .app and .dmg |
| [BUILD_EXE_GUIDE_VI.md](BUILD_EXE_GUIDE_VI.md) | Building Windows .exe |
| [FLUORESCENT_MICROSCOPY_GUIDE.md](FLUORESCENT_MICROSCOPY_GUIDE.md) | Fluorescent image optimization |
| [YOLO_TRAINING_GUIDE.md](YOLO_TRAINING_GUIDE.md) | Custom model training |
| [MORPHOMETRIC_PARAMETERS_REFERENCE.md](MORPHOMETRIC_PARAMETERS_REFERENCE.md) | Shape classification formulas |

## Requirements

- Python 3.8+
- OpenCV 4.x
- NumPy, SciPy, scikit-image
- PyQt5 (GUI)
- Ultralytics (optional, for YOLO)

See `requirements.txt` for complete list.

## License

MIT License

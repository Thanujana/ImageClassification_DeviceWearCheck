# Video to Image Dataset Conversion

This project converts videos from "correctly worn" and "incorrectly worn" folders into comprehensive image datasets for machine learning.

## 📊 Generated Datasets

### Dataset Summary
| Dataset | Total Images | Correctly Worn | Incorrectly Worn | Resolution | Use Case |
|---------|-------------|----------------|------------------|------------|----------|
| **image_dataset_xl** | 1,515 | 774 (51.1%) | 741 (48.9%) | 224x224 | **Main training dataset** |
| **image_dataset_large** | 615 | 314 (51.1%) | 301 (48.9%) | 224x224 | Quick testing/validation |
| **image_dataset_high_res** | 615 | 314 (51.1%) | 301 (48.9%) | 512x512 | High-quality analysis |

## 🚀 Quick Start

### Option 1: Use Pre-generated Datasets
The datasets are ready to use:
- **For ML training**: Use `image_dataset_xl/` (1,515 images)
- **For testing**: Use `image_dataset_large/` (615 images)  
- **For detailed analysis**: Use `image_dataset_high_res/` (512x512 resolution)

### Option 2: Generate Custom Datasets
```bash
# Interactive dataset creator
python create_datasets.py

# Manual conversion with custom parameters
python video_to_images.py --output my_dataset --interval 3 --size 256 256
```

## 📁 Dataset Structure
```
image_dataset_xl/
├── correctly_worn/
│   ├── 16_frame_0000.jpg
│   ├── 16_frame_0002.jpg
│   └── ... (774 images)
└── incorrectly_worn/
    ├── 1_frame_0000.jpg
    ├── 1_frame_0002.jpg
    └── ... (741 images)
```

## 🛠️ Available Scripts

### 1. `video_to_images.py` - Main Conversion Script
```bash
python video_to_images.py [options]

Options:
  --output, -o      Output directory (default: image_dataset)
  --interval, -i    Extract every Nth frame (default: 5)
  --size, -s        Resize to WIDTH HEIGHT (e.g., --size 224 224)
  --quality, -q     JPEG quality 0-100 (default: 95)
```

### 2. `create_datasets.py` - Interactive Dataset Creator
Provides preset configurations:
- Small Dataset (~100-200 images)
- Medium Dataset (~300-600 images)  
- Large Dataset (~600-1200 images)
- Extra Large Dataset (~1200+ images)
- High Resolution Dataset (512x512)
- Original Resolution Dataset

### 3. `analyze_videos.py` - Video Analysis
Analyzes source videos and provides statistics about duration, FPS, resolution, etc.

### 4. `validate_datasets.py` - Dataset Validation
Validates generated datasets, checks for corruption, and provides comprehensive statistics.

## 📈 Dataset Statistics

### Source Videos
- **Total videos**: 21 (9 correctly worn, 12 incorrectly worn)
- **Total duration**: ~85 seconds
- **Resolutions**: 848x478, 478x850, 1280x720
- **Frame rates**: 30-60 FPS
- **Total frames available**: 3,021

### Generated Images
- **Duplicate detection**: Automatic removal of identical frames
- **Quality**: High-quality JPEG (95% quality)
- **Standardized sizes**: 224x224 for ML compatibility
- **Perfect balance**: ~51% correctly worn, ~49% incorrectly worn

## 🎯 Machine Learning Ready

The datasets are optimized for machine learning:
- ✅ **Balanced classes** (50/50 split)
- ✅ **Standardized dimensions** (224x224 or 512x512)
- ✅ **High quality** (95% JPEG quality)
- ✅ **No duplicates** (automatic detection)
- ✅ **Proper structure** (separate class folders)
- ✅ **Multiple sizes** (for different use cases)

## 💡 Usage Examples

### For TensorFlow/Keras
```python
import tensorflow as tf

# Load dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    'image_dataset_xl',
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)
```

### For PyTorch
```python
from torchvision import datasets, transforms

# Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load dataset
dataset = datasets.ImageFolder('image_dataset_xl', transform=transform)
```

## 🔧 Customization

### Create Custom Dataset
```bash
# Extract every 3rd frame, resize to 256x256
python video_to_images.py --output custom_dataset --interval 3 --size 256 256

# High quality, original resolution
python video_to_images.py --output original_dataset --interval 2 --quality 100
```

### Batch Processing
Use `create_datasets.py` to generate multiple datasets with different configurations automatically.

## 📊 Quality Assurance

All datasets have been validated:
- ✅ No corrupted images
- ✅ Consistent dimensions
- ✅ Proper file naming
- ✅ Balanced class distribution
- ✅ Optimal file sizes

## 🎉 Ready for Training!

Your image datasets are now ready for machine learning model training. The largest dataset (`image_dataset_xl`) with 1,515 images provides excellent data diversity for training robust classification models.

# 🎯 neuro-deblur Quick Reference

## Installation
```bash
cd D:\aidtm\neuro_deblur
pip install -e .
```

## Basic Usage (3 lines!)
```python
from neuro_deblur import DeblurModel
model = DeblurModel(device="cuda")
model.deblur_image("input.jpg", "output.jpg")
```

## All Features
```python
# Image deblurring
model.deblur_image("blurry.jpg", "sharp.jpg")

# Video deblurring
model.deblur_video("blurry.mp4", "sharp.mp4")

# Batch processing
model.deblur_folder("input_folder/", "output_folder/")

# Direct tensor
output = model.process_tensor(input_tensor)
```

## Command Line
```bash
cd examples
python run_image.py input.jpg output.jpg
python run_video.py input.mp4 output.mp4
```

## Test
```bash
python test_installation.py
```

## Build for PyPI
```bash
python -m build
twine upload dist/*
```

## Key Files
- `neuro_deblur/__init__.py` - Public API
- `neuro_deblur/inference.py` - DeblurModel class
- `neuro_deblur/model.py` - NAFNet architecture
- `neuro_deblur/weights/best_model.pth` - Trained model
- `setup.py` - Package config
- `README.md` - Full documentation

## Model Info
- **Epoch**: 151
- **PSNR**: 30.33 dB
- **Size**: 110 MB
- **Device**: CUDA/CPU auto-detect

## Status: ✅ Production Ready

"""
Test auto-download functionality
"""

import sys
import shutil
from pathlib import Path

print("Testing neuro-deblur auto-download...")
print("=" * 60)

# Remove cached model if exists (for testing)
try:
    from neuro_deblur.download import get_cache_dir
    cache_dir = get_cache_dir()
    model_file = cache_dir / "best_model.pth"
    
    if model_file.exists():
        print(f"Removing cached model for testing: {model_file}")
        model_file.unlink()
        print("✓ Cache cleared")
    else:
        print("No cached model found (first run)")
except Exception as e:
    print(f"Note: {e}")

print("\n" + "=" * 60)
print("Attempting to initialize model (will trigger download)...")
print("=" * 60 + "\n")

try:
    from neuro_deblur import DeblurModel
    
    # This should trigger the download
    model = DeblurModel(device="cpu")
    
    print("\n" + "=" * 60)
    print("✅ SUCCESS! Auto-download working!")
    print("=" * 60)
    
    # Verify model works
    import torch
    test_tensor = torch.rand(1, 3, 256, 256)
    output = model.process_tensor(test_tensor)
    
    print(f"\nModel test:")
    print(f"  Input:  {test_tensor.shape}")
    print(f"  Output: {output.shape}")
    print(f"  Range:  [{output.min():.3f}, {output.max():.3f}]")
    print("\n✅ Model is working correctly!")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

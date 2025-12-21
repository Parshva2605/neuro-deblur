"""
Quick test script to verify neuro-deblur package installation
"""

import sys
import torch

try:
    # Test import
    print("Testing neuro-deblur installation...")
    print("=" * 60)
    
    from neuro_deblur import DeblurModel
    print("✓ Package imported successfully")
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✓ Device available: {device}")
    
    # Initialize model
    print("\nInitializing model...")
    model = DeblurModel(device=device)
    print("✓ Model initialized successfully")
    
    # Test tensor processing
    print("\nTesting tensor processing...")
    test_tensor = torch.rand(1, 3, 256, 256)
    output = model.process_tensor(test_tensor)
    print(f"✓ Input shape: {test_tensor.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Verify output is clamped
    assert output.min() >= 0.0 and output.max() <= 1.0, "Output not properly clamped!"
    print("✓ Output properly clamped to [0, 1]")
    
    print("\n" + "=" * 60)
    print("✅ All tests passed! Package is working correctly.")
    print("=" * 60)
    
    print("\n📦 Package Info:")
    print(f"  Device: {model.device}")
    print(f"  Epoch: {model.epoch}")
    if isinstance(model.psnr, float):
        print(f"  PSNR: {model.psnr:.2f} dB")
    
    print("\n🚀 Ready to use!")
    print("\nExample usage:")
    print('  model.deblur_image("input.jpg", "output.jpg")')
    print('  model.deblur_video("input.mp4", "output.mp4")')
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

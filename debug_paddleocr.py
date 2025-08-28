#!/usr/bin/env python3
"""
Simple PaddleOCR debug script to understand what's going wrong
"""
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR


def debug_paddleocr():
    """Debug PaddleOCR initialization and basic functionality"""

    print("🔧 Debugging PaddleOCR...")
    print("=" * 50)

    # Initialize OCR
    try:
        print("📝 Initializing PaddleOCR...")
        ocr = PaddleOCR(lang="japan")
        print("✅ PaddleOCR initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return

    # Create a simple test image with text
    print("\n📝 Creating test image...")
    try:
        # Create a simple white image with black text
        img = Image.new('RGB', (200, 100), color='white')

        # Convert to numpy array
        img_array = np.array(img)
        print(f"✅ Test image created: shape={img_array.shape}, dtype={img_array.dtype}")

        # Try OCR on the test image
        print("\n📝 Testing OCR methods...")

        # Method 1: predict()
        try:
            print("🔧 Trying predict()...")
            result = ocr.predict(img_array)
            print(f"✅ predict() worked! Result type: {type(result)}")
            if hasattr(result, '__len__'):
                print(f"   Result length: {len(result)}")
            print(f"   Result: {result}")
        except Exception as e:
            print(f"❌ predict() failed: {e}")

        # Method 2: ocr()
        try:
            print("\n🔧 Trying ocr()...")
            result = ocr.ocr(img_array)
            print(f"✅ ocr() worked! Result type: {type(result)}")
            if hasattr(result, '__len__'):
                print(f"   Result length: {len(result)}")
            print(f"   Result: {result}")
        except Exception as e:
            print(f"❌ ocr() failed: {e}")

    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


def test_with_real_image(image_path):
    """Test with a real image file"""
    print(f"\n🖼️  Testing with real image: {image_path}")
    print("=" * 50)

    try:
        # Initialize OCR
        ocr = PaddleOCR(lang="japan")

        # Load image
        img = Image.open(image_path)
        print(f"📊 Image loaded: {img.size}, mode: {img.mode}")

        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
            print(f"📊 Converted to RGB")

        # Convert to numpy
        img_array = np.array(img)
        print(f"📊 Numpy array: shape={img_array.shape}, dtype={img_array.dtype}")

        # Test different sizes
        sizes_to_test = [
            (img_array.shape[1], img_array.shape[0]),  # Original
            (800, 600),  # Medium
            (400, 300),  # Small
        ]

        for w, h in sizes_to_test:
            try:
                print(f"\n🔧 Testing size {w}x{h}...")

                # Resize if needed
                if (w, h) != (img_array.shape[1], img_array.shape[0]):
                    test_img = img.resize((w, h))
                    test_array = np.array(test_img)
                else:
                    test_array = img_array

                print(f"📊 Test array: shape={test_array.shape}, dtype={test_array.dtype}")

                # Try predict
                result = ocr.predict(test_array)
                print(f"✅ Size {w}x{h} worked!")

                # Analyze result
                if result and len(result) > 0:
                    print(f"   Found {len(result)} page results")
                    if len(result[0]) > 0:
                        print(f"   First page has {len(result[0])} text detections")
                        for i, detection in enumerate(result[0][:3]):  # Show first 3
                            if len(detection) >= 2:
                                text = detection[1][0] if len(detection[1]) > 0 else "?"
                                conf = detection[1][1] if len(detection[1]) > 1 else 0
                                print(f"   Detection {i + 1}: '{text}' (conf: {conf})")
                    break  # Success, no need to try other sizes
                else:
                    print(f"   No text detected")

            except Exception as e:
                print(f"❌ Size {w}x{h} failed: {e}")
                continue

    except Exception as e:
        print(f"❌ Real image test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_paddleocr()

    # Test with real image if available
    import os

    test_images = ["invoices/000.jpg", "invoices/【BKC】2024年12月請求書_コンパス株式会社様_小野分.pdf"]

    for img_path in test_images:
        if os.path.exists(img_path) and img_path.lower().endswith(('.jpg', '.jpeg', '.png')):
            test_with_real_image(img_path)
            break
    else:
        print("\n📝 No test images found. Place an image in invoices/ folder to test with real data.")
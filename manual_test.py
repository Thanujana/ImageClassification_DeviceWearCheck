#!/usr/bin/env python3
"""
Manual Test Script - Simple Model Testing

This script provides the simplest way to manually test your device classification model.
Just run: python manual_test.py

"""

import os
import sys
from pathlib import Path

def main():
    print("🎯 MANUAL MODEL TEST")
    print("=" * 50)
    
    # Step 1: Check if model exists
    print("Step 1: Checking for trained model...")
    model_file = "quick_demo_model.pth"
    
    if os.path.exists(model_file):
        size_mb = os.path.getsize(model_file) / (1024 * 1024)
        print(f"✅ Found model: {model_file} ({size_mb:.1f} MB)")
    else:
        print(f"❌ Model not found: {model_file}")
        print("Please run: python quick_demo.py first")
        return
    
    # Step 2: Check dataset
    print("\nStep 2: Checking dataset...")
    dataset_path = Path("Converrt Videos to Image Datastes/image_dataset_high_res")
    
    if not dataset_path.exists():
        print("❌ Dataset not found")
        return
    
    correct_path = dataset_path / "correctly_worn"
    incorrect_path = dataset_path / "incorrectly_worn"
    
    if correct_path.exists() and incorrect_path.exists():
        correct_count = len(list(correct_path.glob("*.jpg")))
        incorrect_count = len(list(incorrect_path.glob("*.jpg")))
        print(f"✅ Dataset found:")
        print(f"   Correctly worn: {correct_count} images")
        print(f"   Incorrectly worn: {incorrect_count} images")
    else:
        print("❌ Dataset folders not found")
        return
    
    # Step 3: Load model
    print("\nStep 3: Loading model...")
    try:
        from device_classification_model import DeviceClassificationInference
        classifier = DeviceClassificationInference(model_file)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Step 4: Test predictions
    print("\nStep 4: Testing predictions...")
    
    # Get sample images
    sample_images = []
    
    # Get 2 correctly worn images
    correct_images = list(correct_path.glob("*.jpg"))[:2]
    sample_images.extend([(img, "correctly_worn") for img in correct_images])
    
    # Get 2 incorrectly worn images
    incorrect_images = list(incorrect_path.glob("*.jpg"))[:2]
    sample_images.extend([(img, "incorrectly_worn") for img in incorrect_images])
    
    if not sample_images:
        print("❌ No sample images found")
        return
    
    print(f"Testing {len(sample_images)} sample images:")
    print("-" * 50)
    
    correct_predictions = 0
    total_predictions = len(sample_images)
    
    for i, (image_path, actual_class) in enumerate(sample_images, 1):
        try:
            result = classifier.predict_single_image(str(image_path))
            predicted_class = result['predicted_class']
            confidence = result['confidence']
            
            # Check if prediction is correct
            is_correct = predicted_class == actual_class
            status = "✅" if is_correct else "❌"
            
            if is_correct:
                correct_predictions += 1
            
            print(f"{i}. {status} {image_path.name}")
            print(f"   Predicted: {predicted_class}")
            print(f"   Actual: {actual_class}")
            print(f"   Confidence: {confidence:.3f}")
            print(f"   Probabilities:")
            for class_name, prob in result['class_probabilities'].items():
                print(f"     {class_name}: {prob:.3f}")
            print()
            
        except Exception as e:
            print(f"❌ Error testing {image_path.name}: {e}")
    
    # Step 5: Results summary
    print("=" * 50)
    print("🎯 MANUAL TEST RESULTS")
    print("=" * 50)
    
    accuracy = correct_predictions / total_predictions
    print(f"Accuracy: {correct_predictions}/{total_predictions} ({accuracy:.1%})")
    
    if accuracy >= 0.8:
        print("✅ EXCELLENT: Model is working very well!")
    elif accuracy >= 0.6:
        print("⚠️  GOOD: Model is working but could be improved")
    else:
        print("❌ POOR: Model needs more training")
    
    print("\n🚀 NEXT STEPS:")
    print("1. To test your own image:")
    print(f'   python test_device_model.py --model {model_file} --image "path/to/your/image.jpg"')
    print("\n2. To test a folder of images:")
    print(f'   python test_device_model.py --model {model_file} --folder "path/to/your/folder"')
    print("\n3. To train a better model:")
    print("   python train_device_model.py")
    
    print("\n✅ Manual test completed!")

if __name__ == "__main__":
    main()

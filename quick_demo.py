#!/usr/bin/env python3
"""
Quick Demo Script for Device Classification Model

This script provides a simple way to quickly test the model and see results.
It will train a small model and test it on sample data.

Usage:
    python quick_demo.py

"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def check_dataset():
    """Check if dataset exists"""
    dataset_path = Path("Converrt Videos to Image Datastes/image_dataset_high_res")
    
    if not dataset_path.exists():
        print("❌ Dataset not found!")
        print(f"Expected path: {dataset_path}")
        print("\nPlease ensure your dataset is in the correct location:")
        print("Converrt Videos to Image Datastes/image_dataset_high_res/")
        print("  ├── correctly_worn/")
        print("  │   ├── image1.jpg")
        print("  │   └── image2.jpg")
        print("  └── incorrectly_worn/")
        print("      ├── image1.jpg")
        print("      └── image2.jpg")
        return False
    
    # Check for class folders
    correctly_worn = dataset_path / "correctly_worn"
    incorrectly_worn = dataset_path / "incorrectly_worn"
    
    if not correctly_worn.exists() or not incorrectly_worn.exists():
        print("❌ Class folders not found!")
        print(f"Expected: {correctly_worn}")
        print(f"Expected: {incorrectly_worn}")
        return False
    
    # Count images
    correct_images = len(list(correctly_worn.glob("*.jpg")))
    incorrect_images = len(list(incorrectly_worn.glob("*.jpg")))
    
    if correct_images == 0 or incorrect_images == 0:
        print("❌ No images found in class folders!")
        print(f"Correctly worn images: {correct_images}")
        print(f"Incorrectly worn images: {incorrect_images}")
        return False
    
    print(f"✅ Dataset found!")
    print(f"   Correctly worn images: {correct_images}")
    print(f"   Incorrectly worn images: {incorrect_images}")
    print(f"   Total images: {correct_images + incorrect_images}")
    
    return True

def quick_train():
    """Quick training with reduced parameters"""
    print("\n🚀 Starting quick training (reduced parameters for demo)...")
    
    try:
        from device_classification_model import (
            DeviceDatasetAnalyzer, DeviceClassificationModel, ModelTrainer, 
            create_data_loaders, save_model_info
        )
        
        # Quick config for demo
        config = {
            'dataset_path': "Converrt Videos to Image Datastes/image_dataset_high_res",
            'batch_size': 8,  # Smaller batch size
            'input_size': 224,
            'num_epochs': 10,  # Fewer epochs for demo
            'learning_rate': 0.001,
            'patience': 5,  # Less patience
            'model_name': 'resnet50',
            'num_workers': 2  # Fewer workers
        }
        
        print("📊 Creating data loaders...")
        train_loader, val_loader, test_loader = create_data_loaders(
            config['dataset_path'], 
            batch_size=config['batch_size'],
            input_size=config['input_size'],
            num_workers=config['num_workers']
        )
        
        print("🏗️ Creating model...")
        model = DeviceClassificationModel(num_classes=2, model_name=config['model_name'])
        
        print("🚀 Training model (this may take a few minutes)...")
        trainer = ModelTrainer(model)
        best_acc = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=config['num_epochs'],
            learning_rate=config['learning_rate'],
            patience=config['patience'],
            save_best=True,
            model_save_path='quick_demo_model.pth'
        )
        
        print(f"✅ Quick training completed!")
        print(f"   Best validation accuracy: {best_acc:.2f}%")
        
        return True, model, test_loader
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        return False, None, None

def quick_test(model, test_loader):
    """Quick testing"""
    print("\n📈 Testing model...")
    
    try:
        from device_classification_model import ModelEvaluator
        
        evaluator = ModelEvaluator(model)
        results = evaluator.evaluate_model(test_loader)
        
        print(f"🎯 Test Results:")
        print(f"   Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
        print(f"   Precision: {results['precision']:.4f}")
        print(f"   Recall: {results['recall']:.4f}")
        print(f"   F1-Score: {results['f1_score']:.4f}")
        
        # Show confusion matrix
        evaluator.plot_confusion_matrix(results['confusion_matrix'], 'quick_demo_confusion_matrix.png')
        print(f"   Confusion matrix saved: quick_demo_confusion_matrix.png")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        return False

def demo_inference():
    """Demo inference on sample images"""
    print("\n🔍 Testing inference on sample images...")
    
    try:
        from device_classification_model import DeviceClassificationInference
        import random
        
        # Get sample images
        dataset_path = Path("Converrt Videos to Image Datastes/image_dataset_high_res")
        sample_images = []
        
        for class_name in ['correctly_worn', 'incorrectly_worn']:
            class_folder = dataset_path / class_name
            images = list(class_folder.glob("*.jpg"))[:2]  # Take 2 from each class
            sample_images.extend(images)
        
        if not sample_images:
            print("❌ No sample images found for inference demo")
            return False
        
        # Load model and test
        inference = DeviceClassificationInference('quick_demo_model.pth')
        
        print(f"Testing {len(sample_images)} sample images:")
        correct_predictions = 0
        
        for i, image_path in enumerate(sample_images, 1):
            result = inference.predict_single_image(str(image_path))
            
            # Determine actual class from path
            actual_class = 'correctly_worn' if 'correctly_worn' in str(image_path) else 'incorrectly_worn'
            predicted_class = result['predicted_class']
            confidence = result['confidence']
            
            status = "✅" if predicted_class == actual_class else "❌"
            if predicted_class == actual_class:
                correct_predictions += 1
            
            print(f"   {i}. {status} {image_path.name}")
            print(f"      Predicted: {predicted_class} (confidence: {confidence:.3f})")
            print(f"      Actual: {actual_class}")
        
        accuracy = correct_predictions / len(sample_images)
        print(f"\n📊 Sample Inference Accuracy: {correct_predictions}/{len(sample_images)} ({accuracy:.2%})")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during inference demo: {str(e)}")
        return False

def main():
    """Main demo function"""
    
    print("🎯 QUICK DEMO - DEVICE CLASSIFICATION MODEL")
    print("=" * 60)
    print("This demo will:")
    print("1. Check if dataset exists")
    print("2. Train a model with reduced parameters (quick)")
    print("3. Test the model")
    print("4. Demo inference on sample images")
    print("=" * 60)
    
    # Step 1: Check dataset
    print("\n📁 STEP 1: Checking dataset...")
    if not check_dataset():
        return
    
    # Step 2: Quick training
    print("\n🚀 STEP 2: Quick training...")
    success, model, test_loader = quick_train()
    if not success:
        return
    
    # Step 3: Testing
    print("\n📈 STEP 3: Testing model...")
    if not quick_test(model, test_loader):
        return
    
    # Step 4: Inference demo
    print("\n🔍 STEP 4: Inference demo...")
    if not demo_inference():
        return
    
    # Success message
    print("\n🎉 DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Files created:")
    print("  - quick_demo_model.pth (trained model)")
    print("  - quick_demo_confusion_matrix.png (evaluation plot)")
    print("\nNext steps:")
    print("  - Run 'python train_device_model.py' for full training")
    print("  - Use 'python test_device_model.py' for comprehensive testing")
    print("  - Check README.md for detailed instructions")
    print("=" * 60)

if __name__ == "__main__":
    main()

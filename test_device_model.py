#!/usr/bin/env python3
"""
Testing Script for Stroke Rehabilitation Device Classification Model

This script allows you to test the trained model on new images to classify
whether the device is correctly or incorrectly worn.

Usage:
    python test_device_model.py --image path/to/image.jpg
    python test_device_model.py --folder path/to/images/
    python test_device_model.py --demo

"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Dict
import matplotlib.pyplot as plt
from PIL import Image

# Import our custom modules
from device_classification_model import DeviceClassificationInference

def test_single_image(model_path: str, image_path: str) -> Dict:
    """Test model on a single image"""
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    print(f"🔍 Testing image: {image_path}")
    
    # Load model and make prediction
    inference = DeviceClassificationInference(model_path)
    result = inference.predict_single_image(image_path)
    
    return result

def test_folder(model_path: str, folder_path: str) -> List[Dict]:
    """Test model on all images in a folder"""
    
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(folder.glob(f'*{ext}'))
        image_paths.extend(folder.glob(f'*{ext.upper()}'))
    
    if not image_paths:
        print(f"❌ No image files found in {folder_path}")
        return []
    
    print(f"🔍 Testing {len(image_paths)} images in folder: {folder_path}")
    
    # Load model and make predictions
    inference = DeviceClassificationInference(model_path)
    results = inference.predict_batch([str(path) for path in image_paths])
    
    return results

def run_demo(model_path: str, dataset_path: str) -> List[Dict]:
    """Run demo with sample images from dataset"""
    
    dataset = Path(dataset_path)
    if not dataset.exists():
        print(f"❌ Dataset path not found: {dataset_path}")
        return []
    
    # Get sample images from each class
    sample_images = []
    
    for class_name in ['correctly_worn', 'incorrectly_worn']:
        class_folder = dataset / class_name
        if class_folder.exists():
            images = list(class_folder.glob('*.jpg'))[:3]  # Take first 3 images
            sample_images.extend(images)
    
    if not sample_images:
        print(f"❌ No sample images found in dataset")
        return []
    
    print(f"🎯 Running demo with {len(sample_images)} sample images")
    
    # Test sample images
    inference = DeviceClassificationInference(model_path)
    results = inference.predict_batch([str(path) for path in sample_images])
    
    return results

def display_results(results: List[Dict], show_images: bool = False):
    """Display prediction results"""
    
    if not results:
        print("❌ No results to display")
        return
    
    print(f"\n📊 PREDICTION RESULTS")
    print("=" * 80)
    
    correct_predictions = 0
    total_predictions = len(results)
    
    for i, result in enumerate(results, 1):
        if 'error' in result:
            print(f"{i:2d}. ❌ ERROR: {result['image_path']}")
            print(f"     Error: {result['error']}")
            continue
        
        image_path = Path(result['image_path'])
        predicted_class = result['predicted_class']
        confidence = result['confidence']
        
        # Determine if prediction is correct (based on folder name)
        actual_class = None
        if 'correctly_worn' in str(image_path):
            actual_class = 'correctly_worn'
        elif 'incorrectly_worn' in str(image_path):
            actual_class = 'incorrectly_worn'
        
        # Status indicator
        status = ""
        if actual_class:
            if predicted_class == actual_class:
                status = "✅"
                correct_predictions += 1
            else:
                status = "❌"
        else:
            status = "🔍"
        
        print(f"{i:2d}. {status} {image_path.name}")
        print(f"     Predicted: {predicted_class} (confidence: {confidence:.3f})")
        
        if actual_class:
            print(f"     Actual: {actual_class}")
        
        # Show class probabilities
        probs = result['class_probabilities']
        print(f"     Probabilities:")
        for class_name, prob in probs.items():
            print(f"       {class_name}: {prob:.3f}")
        print()
    
    # Summary
    if any('correctly_worn' in str(r['image_path']) or 'incorrectly_worn' in str(r['image_path']) 
           for r in results if 'error' not in r):
        accuracy = correct_predictions / total_predictions
        print(f"📈 ACCURACY: {correct_predictions}/{total_predictions} ({accuracy:.2%})")
    
    # Show images if requested
    if show_images and len(results) <= 6:
        show_prediction_images(results)

def show_prediction_images(results: List[Dict]):
    """Display images with predictions"""
    
    valid_results = [r for r in results if 'error' not in r]
    if not valid_results:
        return
    
    n_images = min(len(valid_results), 6)
    cols = 3
    rows = (n_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if rows == 1:
        axes = [axes] if cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i in range(n_images):
        result = valid_results[i]
        
        # Load and display image
        try:
            image = Image.open(result['image_path'])
            axes[i].imshow(image)
            axes[i].axis('off')
            
            # Title with prediction
            predicted = result['predicted_class']
            confidence = result['confidence']
            title = f"{predicted}\n(conf: {confidence:.3f})"
            
            # Color based on prediction
            color = 'green' if predicted == 'correctly_worn' else 'red'
            axes[i].set_title(title, fontsize=12, color=color, fontweight='bold')
            
        except Exception as e:
            axes[i].text(0.5, 0.5, f"Error loading\n{result['image_path']}", 
                        ha='center', va='center', transform=axes[i].transAxes)
            axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('prediction_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function"""
    
    parser = argparse.ArgumentParser(description='Test Device Classification Model')
    parser.add_argument('--model', default='device_classification_best_model.pth',
                       help='Path to trained model file')
    parser.add_argument('--image', help='Path to single image to test')
    parser.add_argument('--folder', help='Path to folder containing images to test')
    parser.add_argument('--demo', action='store_true', 
                       help='Run demo with sample images from dataset')
    parser.add_argument('--dataset', default='Converrt Videos to Image Datastes/image_dataset_high_res',
                       help='Path to dataset (for demo mode)')
    parser.add_argument('--show-images', action='store_true',
                       help='Display images with predictions')
    
    args = parser.parse_args()
    
    print("🎯 DEVICE CLASSIFICATION MODEL TESTING")
    print("=" * 60)
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Model file not found: {args.model}")
        print("Please train the model first using: python train_device_model.py")
        return
    
    try:
        results = []
        
        if args.image:
            # Test single image
            result = test_single_image(args.model, args.image)
            results = [result]
            
        elif args.folder:
            # Test folder of images
            results = test_folder(args.model, args.folder)
            
        elif args.demo:
            # Run demo
            results = run_demo(args.model, args.dataset)
            
        else:
            print("❌ Please specify --image, --folder, or --demo")
            parser.print_help()
            return
        
        # Display results
        display_results(results, show_images=args.show_images)
        
        # Save results to file
        if results:
            with open('test_results.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"💾 Results saved to: test_results.json")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return
    
    print("\n✅ Testing completed!")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Training Script for Stroke Rehabilitation Device Classification Model

This script provides an easy-to-use interface for training the device placement 
classification model with optimal settings.

Usage:
    python train_device_model.py

"""

import os
import sys
import argparse
from pathlib import Path

# Import our custom modules
from device_classification_model import (
    DeviceDatasetAnalyzer, DeviceClassificationModel, ModelTrainer, 
    ModelEvaluator, create_data_loaders, save_model_info
)

def main():
    """Main training function"""
    
    # Configuration
    config = {
        'dataset_path': "Converrt Videos to Image Datastes/image_dataset_high_res",
        'batch_size': 16,
        'input_size': 224,
        'num_epochs': 50,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'patience': 15,
        'model_name': 'resnet50',  # Options: 'resnet50', 'efficientnet_b0', 'mobilenet_v3'
        'dropout_rate': 0.5,
        'train_split': 0.8,
        'num_workers': 4
    }
    
    print("🎯 STROKE REHABILITATION DEVICE CLASSIFICATION")
    print("=" * 60)
    print("Training a model to detect correct vs incorrect device placement")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = Path(config['dataset_path'])
    if not dataset_path.exists():
        print(f"❌ Error: Dataset path '{dataset_path}' not found!")
        print("Please ensure the dataset is in the correct location.")
        return
    
    # Step 1: Dataset Analysis
    print("\n🔍 STEP 1: ANALYZING DATASET")
    print("-" * 40)
    analyzer = DeviceDatasetAnalyzer(config['dataset_path'])
    analysis = analyzer.analyze_dataset()
    
    if analysis['total_images'] == 0:
        print("❌ Error: No images found in dataset!")
        return
    
    analyzer.visualize_dataset_distribution(analysis)
    
    # Step 2: Create Data Loaders
    print("\n📊 STEP 2: PREPARING DATA LOADERS")
    print("-" * 40)
    try:
        train_loader, val_loader, test_loader = create_data_loaders(
            config['dataset_path'], 
            batch_size=config['batch_size'],
            input_size=config['input_size'],
            train_split=config['train_split'],
            num_workers=config['num_workers']
        )
        
        print(f"✅ Data loaders created successfully!")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Validation batches: {len(val_loader)}")
        print(f"   Test batches: {len(test_loader)}")
        
    except Exception as e:
        print(f"❌ Error creating data loaders: {str(e)}")
        return
    
    # Step 3: Create Model
    print(f"\n🏗️ STEP 3: CREATING MODEL ({config['model_name'].upper()})")
    print("-" * 40)
    try:
        model = DeviceClassificationModel(
            num_classes=2,
            model_name=config['model_name'],
            pretrained=True,
            dropout_rate=config['dropout_rate']
        )
        
        model_info = save_model_info(model, 'device_model_info.json')
        print(f"✅ Model created successfully!")
        print(f"   Parameters: {model_info['num_parameters']:,}")
        print(f"   Model size: {model_info['model_size_mb']:.1f} MB")
        
    except Exception as e:
        print(f"❌ Error creating model: {str(e)}")
        return
    
    # Step 4: Training
    print(f"\n🚀 STEP 4: TRAINING MODEL")
    print("-" * 40)
    print(f"Configuration:")
    print(f"   Epochs: {config['num_epochs']}")
    print(f"   Learning Rate: {config['learning_rate']}")
    print(f"   Batch Size: {config['batch_size']}")
    print(f"   Patience: {config['patience']}")
    print(f"   Weight Decay: {config['weight_decay']}")
    
    try:
        trainer = ModelTrainer(model)
        best_acc = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=config['num_epochs'],
            learning_rate=config['learning_rate'],
            weight_decay=config['weight_decay'],
            patience=config['patience'],
            save_best=True,
            model_save_path='device_classification_best_model.pth'
        )
        
        print(f"✅ Training completed!")
        print(f"   Best validation accuracy: {best_acc:.2f}%")
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        return
    
    # Step 5: Evaluation
    print(f"\n📈 STEP 5: EVALUATING MODEL")
    print("-" * 40)
    try:
        evaluator = ModelEvaluator(model)
        results = evaluator.evaluate_model(test_loader)
        
        print(f"🎯 FINAL TEST RESULTS:")
        print(f"   Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
        print(f"   Precision: {results['precision']:.4f}")
        print(f"   Recall: {results['recall']:.4f}")
        print(f"   F1-Score: {results['f1_score']:.4f}")
        
        # Detailed classification report
        print(f"\n📊 DETAILED CLASSIFICATION REPORT:")
        for class_name in ['correctly_worn', 'incorrectly_worn']:
            class_metrics = results['classification_report'][class_name]
            print(f"   {class_name}:")
            print(f"      Precision: {class_metrics['precision']:.3f}")
            print(f"      Recall: {class_metrics['recall']:.3f}")
            print(f"      F1-Score: {class_metrics['f1-score']:.3f}")
            print(f"      Support: {class_metrics['support']}")
        
        # Generate plots
        print(f"\n📊 Generating evaluation plots...")
        evaluator.plot_confusion_matrix(results['confusion_matrix'], 'confusion_matrix.png')
        evaluator.plot_training_history(trainer, 'training_history.png')
        
        print(f"✅ Evaluation completed!")
        print(f"   Plots saved: confusion_matrix.png, training_history.png")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {str(e)}")
        return
    
    # Step 6: Save Final Results
    print(f"\n💾 STEP 6: SAVING RESULTS")
    print("-" * 40)
    
    # Save training summary
    summary = {
        'config': config,
        'dataset_analysis': analysis,
        'model_info': model_info,
        'best_validation_accuracy': best_acc,
        'test_results': {
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        },
        'files_created': [
            'device_classification_best_model.pth',
            'device_model_info.json',
            'confusion_matrix.png',
            'training_history.png',
            'dataset_analysis.png'
        ]
    }
    
    import json
    with open('training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"✅ Training summary saved to: training_summary.json")
    print(f"✅ Best model saved to: device_classification_best_model.pth")
    
    # Final success message
    print(f"\n🎉 SUCCESS! MODEL TRAINING COMPLETED")
    print("=" * 60)
    print(f"Your device classification model is ready!")
    print(f"Test Accuracy: {results['accuracy']*100:.2f}%")
    print(f"Model can distinguish between correctly and incorrectly worn devices.")
    print("\nNext steps:")
    print("1. Use 'test_device_model.py' to test on new images")
    print("2. Integrate the model into your stroke rehabilitation system")
    print("3. Monitor performance and retrain if needed")
    print("=" * 60)

if __name__ == "__main__":
    main()

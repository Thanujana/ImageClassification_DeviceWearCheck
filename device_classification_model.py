"""
Stroke Rehabilitation Device Placement Classification Model

This module provides a complete ML pipeline for classifying whether a stroke rehabilitation 
device is correctly or incorrectly worn based on image data.

"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision
from torchvision import transforms, models
from torchvision.datasets import ImageFolder

# Metrics and Evaluation
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
import time
from datetime import datetime

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class DeviceDatasetAnalyzer:
    """Analyze and prepare the device placement dataset"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.classes = ['correctly_worn', 'incorrectly_worn']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
    def analyze_dataset(self) -> Dict:
        """Analyze dataset structure and statistics"""
        analysis = {
            'dataset_path': str(self.dataset_path),
            'classes': self.classes,
            'class_distribution': {},
            'total_images': 0,
            'sample_images': {}
        }
        
        for class_name in self.classes:
            class_path = self.dataset_path / class_name
            if class_path.exists():
                images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
                analysis['class_distribution'][class_name] = len(images)
                analysis['total_images'] += len(images)
                
                # Store sample image paths
                analysis['sample_images'][class_name] = [str(img) for img in images[:5]]
            else:
                print(f"Warning: Class directory {class_path} not found")
                analysis['class_distribution'][class_name] = 0
        
        return analysis
    
    def visualize_dataset_distribution(self, analysis: Dict):
        """Visualize dataset class distribution"""
        plt.figure(figsize=(10, 6))
        
        # Class distribution bar plot
        plt.subplot(1, 2, 1)
        classes = list(analysis['class_distribution'].keys())
        counts = list(analysis['class_distribution'].values())
        colors = ['#2E8B57', '#DC143C']  # Green for correct, Red for incorrect
        
        bars = plt.bar(classes, counts, color=colors, alpha=0.7, edgecolor='black')
        plt.title('Dataset Class Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Device Placement Status')
        plt.ylabel('Number of Images')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(counts, labels=classes, colors=colors, autopct='%1.1f%%', 
                startangle=90, explode=(0.05, 0.05))
        plt.title('Class Distribution Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print statistics
        print("\n" + "="*60)
        print("DATASET ANALYSIS SUMMARY")
        print("="*60)
        print(f"Total Images: {analysis['total_images']}")
        print(f"Number of Classes: {len(classes)}")
        print("\nClass Distribution:")
        for class_name, count in analysis['class_distribution'].items():
            percentage = (count / analysis['total_images']) * 100
            print(f"  {class_name}: {count} images ({percentage:.1f}%)")
        
        # Check for class imbalance
        if len(set(counts)) > 1:
            imbalance_ratio = max(counts) / min(counts)
            print(f"\nClass Imbalance Ratio: {imbalance_ratio:.2f}")
            if imbalance_ratio > 1.5:
                print("⚠️  Dataset shows class imbalance. Consider using weighted loss or data augmentation.")
            else:
                print("✅ Dataset is relatively balanced.")

class DeviceDataset(Dataset):
    """Custom Dataset class for device placement images"""
    
    def __init__(self, dataset_path: str, transform=None, split='train'):
        self.dataset_path = Path(dataset_path)
        self.transform = transform
        self.split = split
        
        # Load all image paths and labels
        self.images = []
        self.labels = []
        self.classes = ['correctly_worn', 'incorrectly_worn']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        for class_idx, class_name in enumerate(self.classes):
            class_path = self.dataset_path / class_name
            if class_path.exists():
                for img_path in class_path.glob('*.jpg'):
                    self.images.append(str(img_path))
                    self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        from PIL import Image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_data_transforms(input_size: int = 224, augment: bool = True) -> Dict:
    """Get data transformation pipelines"""
    
    # Basic transforms for all datasets
    basic_transforms = [
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ]
    
    # Training transforms with augmentation
    train_transforms = []
    if augment:
        train_transforms.extend([
            transforms.Resize((input_size + 32, input_size + 32)),  # Slightly larger for random crop
            transforms.RandomCrop((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ])
    else:
        train_transforms.append(transforms.Resize((input_size, input_size)))
    
    train_transforms.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return {
        'train': transforms.Compose(train_transforms),
        'val': transforms.Compose(basic_transforms),
        'test': transforms.Compose(basic_transforms)
    }

def create_data_loaders(dataset_path: str, batch_size: int = 32, 
                       input_size: int = 224, train_split: float = 0.8,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders"""
    
    # Get transforms
    transforms_dict = get_data_transforms(input_size=input_size, augment=True)
    
    # Create full dataset
    full_dataset = DeviceDataset(dataset_path, transform=transforms_dict['train'])
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int((total_size - train_size) * 0.5)  # Half of remaining for validation
    test_size = total_size - train_size - val_size
    
    print(f"Dataset splits: Train={train_size}, Val={val_size}, Test={test_size}")
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply different transforms to validation and test sets
    val_dataset.dataset.transform = transforms_dict['val']
    test_dataset.dataset.transform = transforms_dict['test']
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader

class DeviceClassificationModel(nn.Module):
    """CNN-based classification model using transfer learning"""

    def __init__(self, num_classes: int = 2, model_name: str = 'resnet50',
                 pretrained: bool = True, dropout_rate: float = 0.5):
        super(DeviceClassificationModel, self).__init__()

        self.num_classes = num_classes
        self.model_name = model_name

        # Load pre-trained model
        if model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove final layer

        elif model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()

        elif model_name == 'mobilenet_v3':
            self.backbone = models.mobilenet_v3_large(pretrained=pretrained)
            num_features = self.backbone.classifier[0].in_features
            self.backbone.classifier = nn.Identity()

        else:
            raise ValueError(f"Unsupported model: {model_name}")

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

        # Initialize classifier weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

class ModelTrainer:
    """Training pipeline for device classification model"""

    def __init__(self, model: nn.Module, device: str = 'auto'):
        self.model = model
        self.device = self._get_device(device)
        self.model.to(self.device)

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []

    def _get_device(self, device: str) -> str:
        """Get appropriate device for training"""
        if device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            elif torch.backends.mps.is_available():  # Apple Silicon
                return 'mps'
            else:
                return 'cpu'
        return device

    def train_epoch(self, train_loader: DataLoader, optimizer: optim.Optimizer,
                   criterion: nn.Module, epoch: int) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)

            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

            if batch_idx % 10 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate_epoch(self, val_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """Validate for one epoch"""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                val_loss += criterion(output, target).item()

                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = 50, learning_rate: float = 0.001,
              weight_decay: float = 1e-4, patience: int = 10,
              save_best: bool = True, model_save_path: str = 'best_model.pth'):
        """Complete training pipeline"""

        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Loss function with class weights for imbalanced data
        criterion = nn.CrossEntropyLoss()

        # Optimizer with weight decay
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate,
                               weight_decay=weight_decay)

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        best_val_acc = 0.0
        patience_counter = 0
        start_time = time.time()

        print("\n" + "="*80)
        print("STARTING TRAINING")
        print("="*80)

        for epoch in range(num_epochs):
            epoch_start = time.time()

            # Training
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, epoch + 1)

            # Validation
            val_loss, val_acc = self.validate_epoch(val_loader, criterion)

            # Update learning rate
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(current_lr)

            epoch_time = time.time() - epoch_start

            print(f'\nEpoch [{epoch+1}/{num_epochs}] ({epoch_time:.1f}s)')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Learning Rate: {current_lr:.6f}')
            print('-' * 60)

            # Early stopping and model saving
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                if save_best:
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_val_acc': best_val_acc,
                        'train_losses': self.train_losses,
                        'val_losses': self.val_losses,
                        'train_accuracies': self.train_accuracies,
                        'val_accuracies': self.val_accuracies
                    }, model_save_path)
                    print(f'✅ New best model saved! Val Acc: {val_acc:.2f}%')
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f'\n⏹️  Early stopping triggered after {patience} epochs without improvement')
                break

        total_time = time.time() - start_time
        print(f'\n🎉 Training completed in {total_time/60:.1f} minutes')
        print(f'Best validation accuracy: {best_val_acc:.2f}%')

        return best_val_acc

class ModelEvaluator:
    """Comprehensive model evaluation utilities"""

    def __init__(self, model: nn.Module, device: str = 'auto'):
        self.model = model
        self.device = device if device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.classes = ['correctly_worn', 'incorrectly_worn']

    def evaluate_model(self, test_loader: DataLoader) -> Dict:
        """Comprehensive model evaluation"""
        self.model.eval()

        all_predictions = []
        all_targets = []
        all_probabilities = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                probabilities = F.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='weighted'
        )

        # Classification report
        class_report = classification_report(
            all_targets, all_predictions,
            target_names=self.classes, output_dict=True
        )

        # Confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': class_report,
            'confusion_matrix': cm,
            'predictions': all_predictions,
            'targets': all_targets,
            'probabilities': all_probabilities
        }

        return results

    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = 'confusion_matrix.png'):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.classes, yticklabels=self.classes)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_training_history(self, trainer: ModelTrainer, save_path: str = 'training_history.png'):
        """Plot training history"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        epochs = range(1, len(trainer.train_losses) + 1)

        # Loss plot
        ax1.plot(epochs, trainer.train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, trainer.val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_title('Training and Validation Loss', fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy plot
        ax2.plot(epochs, trainer.train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, trainer.val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_title('Training and Validation Accuracy', fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Learning rate plot
        ax3.plot(epochs, trainer.learning_rates, 'g-', linewidth=2)
        ax3.set_title('Learning Rate Schedule', fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)

        # Best metrics summary
        ax4.axis('off')
        best_train_acc = max(trainer.train_accuracies)
        best_val_acc = max(trainer.val_accuracies)
        final_train_loss = trainer.train_losses[-1]
        final_val_loss = trainer.val_losses[-1]

        summary_text = f"""
        Training Summary:

        Best Training Accuracy: {best_train_acc:.2f}%
        Best Validation Accuracy: {best_val_acc:.2f}%

        Final Training Loss: {final_train_loss:.4f}
        Final Validation Loss: {final_val_loss:.4f}

        Total Epochs: {len(epochs)}
        """

        ax4.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

class DeviceClassificationInference:
    """Inference utilities for device classification"""

    def __init__(self, model_path: str, device: str = 'auto'):
        self.device = device if device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = ['correctly_worn', 'incorrectly_worn']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        # Load model
        self.model = self._load_model(model_path)
        self.transform = self._get_inference_transform()

    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model"""
        # Create model architecture
        model = DeviceClassificationModel(num_classes=2, model_name='resnet50')

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()

        print(f"Model loaded from {model_path}")
        print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A'):.2f}%")

        return model

    def _get_inference_transform(self):
        """Get transformation for inference"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def predict_single_image(self, image_path: str) -> Dict:
        """Predict on a single image"""
        from PIL import Image

        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

        predicted_label = self.idx_to_class[predicted_class.item()]
        confidence_score = confidence.item()

        # Get probabilities for both classes
        class_probabilities = {
            self.classes[i]: probabilities[0][i].item()
            for i in range(len(self.classes))
        }

        return {
            'predicted_class': predicted_label,
            'confidence': confidence_score,
            'class_probabilities': class_probabilities,
            'image_path': image_path
        }

    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """Predict on a batch of images"""
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                results.append({
                    'predicted_class': 'error',
                    'confidence': 0.0,
                    'class_probabilities': {},
                    'image_path': image_path,
                    'error': str(e)
                })
        return results

def save_model_info(model: nn.Module, save_path: str = 'model_info.json'):
    """Save model architecture information"""
    info = {
        'model_name': model.__class__.__name__,
        'num_parameters': sum(p.numel() for p in model.parameters()),
        'num_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024),
        'classes': ['correctly_worn', 'incorrectly_worn'],
        'input_size': [3, 224, 224],
        'created_date': datetime.now().isoformat()
    }

    with open(save_path, 'w') as f:
        json.dump(info, f, indent=2)

    print(f"Model information saved to {save_path}")
    return info

if __name__ == "__main__":
    # Example usage
    dataset_path = "Converrt Videos to Image Datastes/image_dataset_high_res"

    print("🔍 Analyzing dataset...")
    analyzer = DeviceDatasetAnalyzer(dataset_path)
    analysis = analyzer.analyze_dataset()
    analyzer.visualize_dataset_distribution(analysis)

    print("\n📊 Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset_path, batch_size=16, input_size=224
    )

    print(f"✅ Data loaders created successfully!")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print("\n🏗️ Creating model...")
    model = DeviceClassificationModel(num_classes=2, model_name='resnet50')
    model_info = save_model_info(model)
    print(f"Model created with {model_info['num_parameters']:,} parameters")

    print("\n🚀 Starting training...")
    trainer = ModelTrainer(model)
    best_acc = trainer.train(
        train_loader, val_loader,
        num_epochs=30, learning_rate=0.001,
        patience=10, save_best=True,
        model_save_path='device_classification_best_model.pth'
    )

    print("\n📈 Evaluating model...")
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate_model(test_loader)

    print(f"\n🎯 Final Test Results:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-Score: {results['f1_score']:.4f}")

    # Plot results
    evaluator.plot_confusion_matrix(results['confusion_matrix'])
    evaluator.plot_training_history(trainer)

    print("\n✅ Training and evaluation completed!")

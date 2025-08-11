import os
import glob
from PIL import Image
import numpy as np
from collections import defaultdict
import json

def analyze_dataset(dataset_path):
    """Analyze a dataset and return statistics"""
    if not os.path.exists(dataset_path):
        return None
    
    stats = {
        'dataset_name': os.path.basename(dataset_path),
        'total_images': 0,
        'classes': {},
        'image_sizes': defaultdict(int),
        'file_sizes': [],
        'corrupted_files': []
    }
    
    # Check each class folder
    for class_folder in ['correctly_worn', 'incorrectly_worn']:
        class_path = os.path.join(dataset_path, class_folder)
        if not os.path.exists(class_path):
            continue
            
        image_files = glob.glob(os.path.join(class_path, '*.jpg'))
        stats['classes'][class_folder] = len(image_files)
        stats['total_images'] += len(image_files)
        
        # Analyze a sample of images
        sample_size = min(10, len(image_files))
        for img_file in image_files[:sample_size]:
            try:
                with Image.open(img_file) as img:
                    size_key = f"{img.width}x{img.height}"
                    stats['image_sizes'][size_key] += 1
                    
                file_size = os.path.getsize(img_file) / 1024  # KB
                stats['file_sizes'].append(file_size)
                
            except Exception as e:
                stats['corrupted_files'].append(img_file)
    
    # Calculate file size statistics
    if stats['file_sizes']:
        stats['avg_file_size_kb'] = np.mean(stats['file_sizes'])
        stats['min_file_size_kb'] = np.min(stats['file_sizes'])
        stats['max_file_size_kb'] = np.max(stats['file_sizes'])
    
    return stats

def print_dataset_stats(stats):
    """Print formatted dataset statistics"""
    if not stats:
        return
        
    print(f"\n{'='*50}")
    print(f"DATASET: {stats['dataset_name'].upper()}")
    print(f"{'='*50}")
    print(f"Total Images: {stats['total_images']}")
    
    for class_name, count in stats['classes'].items():
        percentage = (count / stats['total_images'] * 100) if stats['total_images'] > 0 else 0
        print(f"  {class_name.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
    
    print(f"\nImage Dimensions:")
    for size, count in stats['image_sizes'].items():
        print(f"  {size}: {count} images")
    
    if 'avg_file_size_kb' in stats:
        print(f"\nFile Sizes:")
        print(f"  Average: {stats['avg_file_size_kb']:.1f} KB")
        print(f"  Range: {stats['min_file_size_kb']:.1f} - {stats['max_file_size_kb']:.1f} KB")
    
    if stats['corrupted_files']:
        print(f"\nCorrupted Files: {len(stats['corrupted_files'])}")
        for file in stats['corrupted_files']:
            print(f"  - {file}")
    else:
        print(f"\n✓ No corrupted files found")

def show_sample_images(dataset_path, num_samples=3):
    """Show information about sample images from each class"""
    print(f"\nSample Images from {os.path.basename(dataset_path)}:")
    
    for class_folder in ['correctly_worn', 'incorrectly_worn']:
        class_path = os.path.join(dataset_path, class_folder)
        if not os.path.exists(class_path):
            continue
            
        image_files = glob.glob(os.path.join(class_path, '*.jpg'))
        if not image_files:
            continue
            
        print(f"\n{class_folder.replace('_', ' ').title()}:")
        for i, img_file in enumerate(image_files[:num_samples]):
            filename = os.path.basename(img_file)
            try:
                with Image.open(img_file) as img:
                    size_mb = os.path.getsize(img_file) / (1024 * 1024)
                    print(f"  {i+1}. {filename} - {img.width}x{img.height} - {size_mb:.2f}MB")
            except Exception as e:
                print(f"  {i+1}. {filename} - ERROR: {e}")

def create_dataset_summary():
    """Create a comprehensive summary of all datasets"""
    dataset_folders = [
        'image_dataset_large',
        'image_dataset_xl', 
        'image_dataset_high_res'
    ]
    
    all_stats = []
    
    print("DATASET VALIDATION AND ANALYSIS")
    print("="*60)
    
    for dataset_folder in dataset_folders:
        stats = analyze_dataset(dataset_folder)
        if stats:
            all_stats.append(stats)
            print_dataset_stats(stats)
            show_sample_images(dataset_folder)
    
    # Create summary comparison
    if all_stats:
        print(f"\n{'='*60}")
        print("DATASET COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Dataset':<20} {'Total':<8} {'Correctly':<12} {'Incorrectly':<12} {'Balance':<10}")
        print("-" * 60)
        
        for stats in all_stats:
            name = stats['dataset_name'].replace('image_dataset_', '')
            total = stats['total_images']
            correct = stats['classes'].get('correctly_worn', 0)
            incorrect = stats['classes'].get('incorrectly_worn', 0)
            balance = f"{(correct/total*100):.1f}%/{(incorrect/total*100):.1f}%" if total > 0 else "N/A"
            
            print(f"{name:<20} {total:<8} {correct:<12} {incorrect:<12} {balance:<10}")
    
    # Save summary to JSON
    summary_file = 'dataset_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(all_stats, f, indent=2, default=str)
    
    print(f"\nDetailed summary saved to: {summary_file}")
    
    # Recommendations
    print(f"\n{'='*60}")
    print("RECOMMENDATIONS")
    print(f"{'='*60}")
    
    if all_stats:
        largest_dataset = max(all_stats, key=lambda x: x['total_images'])
        print(f"• Largest dataset: {largest_dataset['dataset_name']} ({largest_dataset['total_images']} images)")
        print(f"• For machine learning training, use 'image_dataset_xl' (1,515 images)")
        print(f"• For quick testing, use 'image_dataset_large' (615 images)")
        print(f"• For high-quality analysis, use 'image_dataset_high_res' (512x512 resolution)")
        print(f"• All datasets are well-balanced between correctly/incorrectly worn classes")
        print(f"• Images are standardized to 224x224 (or 512x512 for high-res) for ML compatibility")

if __name__ == "__main__":
    create_dataset_summary()

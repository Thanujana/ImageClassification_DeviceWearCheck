#!/usr/bin/env python3
"""
Dataset Creation Script
This script provides different presets for creating image datasets from videos
"""

import os
import subprocess
import sys

def run_conversion(output_dir, interval, size=None, quality=95):
    """Run the video conversion with specified parameters"""
    cmd = [
        sys.executable, "video_to_images.py",
        "--output", output_dir,
        "--interval", str(interval),
        "--quality", str(quality)
    ]
    
    if size:
        cmd.extend(["--size", str(size[0]), str(size[1])])
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0

def create_small_dataset():
    """Create a small dataset (~100-200 images) for quick testing"""
    print("Creating SMALL dataset (every 30th frame)...")
    return run_conversion("dataset_small", interval=30, size=(224, 224))

def create_medium_dataset():
    """Create a medium dataset (~300-600 images) for initial training"""
    print("Creating MEDIUM dataset (every 10th frame)...")
    return run_conversion("dataset_medium", interval=10, size=(224, 224))

def create_large_dataset():
    """Create a large dataset (~600-1200 images) for comprehensive training"""
    print("Creating LARGE dataset (every 5th frame)...")
    return run_conversion("dataset_large", interval=5, size=(224, 224))

def create_extra_large_dataset():
    """Create an extra large dataset (~1200+ images) for maximum data"""
    print("Creating EXTRA LARGE dataset (every 2nd frame)...")
    return run_conversion("dataset_xl", interval=2, size=(224, 224))

def create_high_res_dataset():
    """Create a high resolution dataset for detailed analysis"""
    print("Creating HIGH RESOLUTION dataset (every 5th frame, 512x512)...")
    return run_conversion("dataset_high_res", interval=5, size=(512, 512))

def create_original_res_dataset():
    """Create dataset with original video resolution"""
    print("Creating ORIGINAL RESOLUTION dataset (every 5th frame)...")
    return run_conversion("dataset_original", interval=5, size=None)

def main():
    print("Video to Image Dataset Creator")
    print("=" * 40)
    print("Available dataset options:")
    print("1. Small Dataset (~100-200 images) - Quick testing")
    print("2. Medium Dataset (~300-600 images) - Initial training")
    print("3. Large Dataset (~600-1200 images) - Comprehensive training")
    print("4. Extra Large Dataset (~1200+ images) - Maximum data")
    print("5. High Resolution Dataset (512x512) - Detailed analysis")
    print("6. Original Resolution Dataset - Keep original sizes")
    print("7. Create ALL datasets")
    print("0. Exit")
    
    while True:
        try:
            choice = input("\nEnter your choice (0-7): ").strip()
            
            if choice == "0":
                print("Goodbye!")
                break
            elif choice == "1":
                create_small_dataset()
            elif choice == "2":
                create_medium_dataset()
            elif choice == "3":
                create_large_dataset()
            elif choice == "4":
                create_extra_large_dataset()
            elif choice == "5":
                create_high_res_dataset()
            elif choice == "6":
                create_original_res_dataset()
            elif choice == "7":
                print("Creating ALL datasets...")
                datasets = [
                    ("Small", create_small_dataset),
                    ("Medium", create_medium_dataset),
                    ("Large", create_large_dataset),
                    ("Extra Large", create_extra_large_dataset),
                    ("High Resolution", create_high_res_dataset),
                    ("Original Resolution", create_original_res_dataset)
                ]
                
                for name, func in datasets:
                    print(f"\n--- Creating {name} Dataset ---")
                    success = func()
                    if success:
                        print(f"✓ {name} dataset created successfully!")
                    else:
                        print(f"✗ Failed to create {name} dataset")
                
                print("\nAll datasets creation completed!")
            else:
                print("Invalid choice. Please enter 0-7.")
                
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()

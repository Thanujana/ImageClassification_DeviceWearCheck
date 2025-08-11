import cv2
import os
import glob
import argparse
from pathlib import Path
import hashlib

class VideoToImageConverter:
    def __init__(self, output_dir="image_dataset", frame_interval=5, target_size=None, quality=95):
        """
        Initialize the converter
        
        Args:
            output_dir: Directory to save extracted images
            frame_interval: Extract every Nth frame (lower = more images)
            target_size: Resize images to (width, height). None to keep original
            quality: JPEG quality (0-100)
        """
        self.output_dir = output_dir
        self.frame_interval = frame_interval
        self.target_size = target_size
        self.quality = quality
        self.stats = {
            'total_videos': 0,
            'total_frames_extracted': 0,
            'correctly_worn': 0,
            'incorrectly_worn': 0,
            'errors': []
        }
        
    def setup_directories(self):
        """Create output directory structure"""
        base_path = Path(self.output_dir)
        base_path.mkdir(exist_ok=True)
        
        # Create subdirectories for each class
        (base_path / "correctly_worn").mkdir(exist_ok=True)
        (base_path / "incorrectly_worn").mkdir(exist_ok=True)
        
        print(f"Created output directories in: {base_path.absolute()}")
        
    def get_frame_hash(self, frame):
        """Generate hash for frame to detect duplicates"""
        # Convert to grayscale and resize for hashing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))
        return hashlib.md5(resized.tobytes()).hexdigest()
        
    def extract_frames_from_video(self, video_path, class_name):
        """Extract frames from a single video"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            error_msg = f"Could not open video: {video_path}"
            self.stats['errors'].append(error_msg)
            print(f"ERROR: {error_msg}")
            return 0
            
        video_name = Path(video_path).stem
        frame_count = 0
        extracted_count = 0
        frame_hashes = set()  # To avoid duplicate frames
        
        print(f"Processing: {video_name} ({class_name})")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Extract frame at specified intervals
            if frame_count % self.frame_interval == 0:
                # Check for duplicate frames
                frame_hash = self.get_frame_hash(frame)
                if frame_hash not in frame_hashes:
                    frame_hashes.add(frame_hash)
                    
                    # Resize if target size specified
                    if self.target_size:
                        frame = cv2.resize(frame, self.target_size)
                    
                    # Generate filename
                    output_filename = f"{video_name}_frame_{frame_count:04d}.jpg"
                    output_path = os.path.join(self.output_dir, class_name, output_filename)
                    
                    # Save frame
                    cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    extracted_count += 1
                    
            frame_count += 1
            
        cap.release()
        print(f"  Extracted {extracted_count} unique frames from {frame_count} total frames")
        return extracted_count
        
    def process_folder(self, folder_path, class_name):
        """Process all videos in a folder"""
        if not os.path.exists(folder_path):
            print(f"Folder not found: {folder_path}")
            return 0
            
        video_files = glob.glob(os.path.join(folder_path, "*.mp4"))
        total_extracted = 0
        
        print(f"\n=== Processing {class_name.upper()} ===")
        print(f"Found {len(video_files)} videos")
        
        for video_file in sorted(video_files):
            extracted = self.extract_frames_from_video(video_file, class_name)
            total_extracted += extracted
            self.stats['total_videos'] += 1
            
        self.stats[class_name.replace(' ', '_')] = total_extracted
        self.stats['total_frames_extracted'] += total_extracted
        
        return total_extracted
        
    def convert_all_videos(self):
        """Convert all videos to images"""
        print("Starting video to image conversion...")
        print(f"Frame interval: {self.frame_interval} (extracting every {self.frame_interval} frames)")
        print(f"Target size: {self.target_size if self.target_size else 'Original'}")
        print(f"JPEG quality: {self.quality}")
        
        self.setup_directories()
        
        # Process both folders
        folders = [
            ("correctly worn", "correctly_worn"),
            ("incorrectly worn", "incorrectly_worn")
        ]
        
        for folder_name, class_name in folders:
            self.process_folder(folder_name, class_name)
            
        self.print_summary()
        
    def print_summary(self):
        """Print conversion summary"""
        print("\n" + "="*50)
        print("CONVERSION SUMMARY")
        print("="*50)
        print(f"Total videos processed: {self.stats['total_videos']}")
        print(f"Total images extracted: {self.stats['total_frames_extracted']}")
        print(f"Correctly worn images: {self.stats['correctly_worn']}")
        print(f"Incorrectly worn images: {self.stats['incorrectly_worn']}")
        
        if self.stats['errors']:
            print(f"\nErrors encountered: {len(self.stats['errors'])}")
            for error in self.stats['errors']:
                print(f"  - {error}")
                
        print(f"\nImages saved to: {os.path.abspath(self.output_dir)}")
        print("Dataset is ready for machine learning!")

def main():
    parser = argparse.ArgumentParser(description="Convert videos to image dataset")
    parser.add_argument("--output", "-o", default="image_dataset", 
                       help="Output directory for images (default: image_dataset)")
    parser.add_argument("--interval", "-i", type=int, default=5,
                       help="Extract every Nth frame (default: 5)")
    parser.add_argument("--size", "-s", nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'),
                       help="Resize images to WIDTH HEIGHT (e.g., --size 224 224)")
    parser.add_argument("--quality", "-q", type=int, default=95,
                       help="JPEG quality 0-100 (default: 95)")
    
    args = parser.parse_args()
    
    target_size = tuple(args.size) if args.size else None
    
    converter = VideoToImageConverter(
        output_dir=args.output,
        frame_interval=args.interval,
        target_size=target_size,
        quality=args.quality
    )
    
    converter.convert_all_videos()

if __name__ == "__main__":
    main()

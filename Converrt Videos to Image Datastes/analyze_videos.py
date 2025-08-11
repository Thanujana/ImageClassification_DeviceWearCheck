import cv2
import os
import glob

def analyze_video(video_path):
    """Analyze a video file and return its properties"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration': duration,
        'size_mb': os.path.getsize(video_path) / (1024 * 1024)
    }

def analyze_all_videos():
    """Analyze all videos in both folders"""
    folders = ['correctly worn', 'incorrectly worn']
    all_stats = {}
    
    for folder in folders:
        if not os.path.exists(folder):
            print(f"Folder '{folder}' not found!")
            continue
            
        video_files = glob.glob(os.path.join(folder, '*.mp4'))
        print(f"\n=== {folder.upper()} ===")
        print(f"Found {len(video_files)} video files")
        
        folder_stats = []
        
        for video_file in video_files:
            print(f"\nAnalyzing: {os.path.basename(video_file)}")
            stats = analyze_video(video_file)
            
            if stats:
                folder_stats.append(stats)
                print(f"  Duration: {stats['duration']:.2f} seconds")
                print(f"  FPS: {stats['fps']:.2f}")
                print(f"  Resolution: {stats['width']}x{stats['height']}")
                print(f"  Total frames: {stats['frame_count']}")
                print(f"  File size: {stats['size_mb']:.2f} MB")
            else:
                print(f"  ERROR: Could not analyze {video_file}")
        
        all_stats[folder] = folder_stats
        
        # Calculate folder summary
        if folder_stats:
            total_duration = sum(s['duration'] for s in folder_stats)
            avg_fps = sum(s['fps'] for s in folder_stats) / len(folder_stats)
            total_frames = sum(s['frame_count'] for s in folder_stats)
            
            print(f"\n--- {folder} SUMMARY ---")
            print(f"Total videos: {len(folder_stats)}")
            print(f"Total duration: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
            print(f"Average FPS: {avg_fps:.2f}")
            print(f"Total frames available: {total_frames}")
    
    return all_stats

if __name__ == "__main__":
    print("Analyzing video files...")
    stats = analyze_all_videos()
    
    # Calculate overall statistics
    total_videos = sum(len(folder_stats) for folder_stats in stats.values())
    total_frames = sum(sum(s['frame_count'] for s in folder_stats) for folder_stats in stats.values())
    
    print(f"\n=== OVERALL SUMMARY ===")
    print(f"Total videos: {total_videos}")
    print(f"Total frames available: {total_frames}")
    print(f"Estimated images if extracting every 10th frame: {total_frames // 10}")
    print(f"Estimated images if extracting every 30th frame: {total_frames // 30}")
    print(f"Estimated images if extracting 1 frame per second: {sum(sum(s['duration'] for s in folder_stats) for folder_stats in stats.values()):.0f}")

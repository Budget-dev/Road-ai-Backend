import urllib.request
import os
import sys

def download_with_progress(url, filename):
    """Download file with progress bar"""
    print(f"\n{'='*60}")
    print(f"Downloading: {filename}")
    print(f"From: {url}")
    print(f"{'='*60}\n")
    
    def show_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, int((downloaded * 100) / total_size))
            bar_length = 50
            filled = int(bar_length * percent / 100)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            
            sys.stdout.write(f"\r[{bar}] {percent}% ({mb_downloaded:.2f}/{mb_total:.2f} MB)")
            sys.stdout.flush()
    
    try:
        urllib.request.urlretrieve(url, filename, show_progress)
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        
        print(f"\n\n{'='*60}")
        print("✓ DOWNLOAD SUCCESSFUL!")
        print(f"{'='*60}")
        print(f"✓ File: {filename}")
        print(f"✓ Size: {file_size_mb:.2f} MB")
        print(f"✓ Location: {os.path.abspath(filename)}")
        print(f"{'='*60}\n")
        return True
        
    except urllib.error.URLError as e:
        print(f"\n\n✗ Network Error: {e}")
        return False
    except Exception as e:
        print(f"\n\n✗ Download Failed: {e}")
        return False

def try_requests_download(url, filename):
    """Fallback method using requests library"""
    try:
        import requests
        print("\nTrying alternative download method (requests)...")
        
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filename, 'wb') as f:
            if total_size == 0:
                f.write(response.content)
            else:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        percent = int((downloaded * 100) / total_size)
                        sys.stdout.write(f"\rDownloading: {percent}%")
                        sys.stdout.flush()
        
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"\n\n✓ SUCCESS! Downloaded {filename} ({file_size_mb:.2f} MB)")
        return True
        
    except ImportError:
        print("\n✗ 'requests' library not installed.")
        print("Install it with: pip install requests")
        return False
    except Exception as e:
        print(f"\n✗ Failed: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("   RDD2022 ROAD DAMAGE DETECTION MODEL DOWNLOADER")
    print("="*60)
    
    # Model options
    models = {
        "1": {
            "name": "yolov8n-rdd2022.pt",
            "url": "https://github.com/sekilab/RoadDamageDetector/releases/download/v2.0/yolov8n-rdd2022.pt",
            "size": "~6 MB",
            "desc": "Nano - Fast & Lightweight (Recommended for CPU)"
        },
        "2": {
            "name": "yolov8m-rdd2022.pt",
            "url": "https://github.com/sekilab/RoadDamageDetector/releases/download/v2.0/yolov8m-rdd2022.pt",
            "size": "~50 MB",
            "desc": "Medium - More Accurate (Needs more resources)"
        }
    }
    
    print("\nAvailable Models:")
    for key, model in models.items():
        print(f"{key}. {model['name']}")
        print(f"   {model['desc']}")
        print(f"   Size: {model['size']}\n")
    
    # Get user choice
    choice = input("Select model (1 or 2) [default: 1]: ").strip() or "1"
    
    if choice not in models:
        print(f"Invalid choice '{choice}'. Using default (1).")
        choice = "1"
    
    selected = models[choice]
    filename = selected["name"]
    url = selected["url"]
    
    # Check if file already exists
    if os.path.exists(filename):
        print(f"\n⚠ Warning: {filename} already exists!")
        overwrite = input("Overwrite? (y/n) [default: n]: ").strip().lower()
        if overwrite != 'y':
            print("Download cancelled.")
            return
        print(f"Deleting existing file...")
        os.remove(filename)
    
    # Try downloading
    print("\nAttempting download...")
    success = download_with_progress(url, filename)
    
    # If urllib fails, try requests
    if not success:
        print("\nFirst method failed. Trying alternative method...")
        success = try_requests_download(url, filename)
    
    # If both methods fail
    if not success:
        print("\n" + "="*60)
        print("   AUTOMATIC DOWNLOAD FAILED")
        print("="*60)
        print("\nPlease download manually:")
        print(f"\n1. Open your browser")
        print(f"2. Go to: https://github.com/sekilab/RoadDamageDetector/releases/tag/v2.0")
        print(f"3. Click on '{filename}'")
        print(f"4. Save it to: {os.getcwd()}")
        print("\nOR try:")
        print(f"   pip install requests")
        print(f"   py -3.11 download_model.py")
        print("="*60)
    else:
        print("\nNext Steps:")
        print("1. Update main.py to use this model")
        print("2. Restart your FastAPI server")
        print("3. Test with road damage images")
        print("\nRun server with:")
        print("   py -3.11 -m uvicorn main:app --host 127.0.0.1 --port 8000")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDownload cancelled by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        sys.exit(1)
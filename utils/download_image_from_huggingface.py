import os
from datasets import load_dataset
from tqdm import tqdm

# CÔNG CỤ TẢI ẢNH TỪ HUGGINGFACE
# 1. Flux.1 (1000 ảnh):      "LukasT9/Flux-1-Dev-Images-1k"
# 2. Midjourney v6:          "saq1b/midjourney-v6.1"
# 3. DALL-E 3:               "bitmind/Dalle3-1M-Images", "ehristoforu/dalle-3-images"
# 4. Deepfake Mix:           "saakshigupta/deepfake-detection-dataset-v3"
# 5. nano banana:            "bitmind/nano-banana"

TARGET_DATASET = "ehristoforu/dalle-3-images"   
SAVE_FOLDER = "D:/DETECT_AIIMG/fine_tune_data/1_ai/flux_hf" 
LIMIT = 300 

def download_from_huggingface():
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)
    
    print(f"⏳ Đang kết nối tới kho: {TARGET_DATASET}...")
    
    try:
        # streaming=True: Tải đến đâu lưu đến đó, không ngốn RAM
        # split="train": Thường dữ liệu nằm ở nhánh 'train'
        ds = load_dataset(TARGET_DATASET, split="train", streaming=True)
        
        count = 0
        print(f"🚀 Đang tải {LIMIT} ảnh về {SAVE_FOLDER}...")
        
        for item in tqdm(ds):
            if count >= LIMIT: break
            
            # Tìm trường chứa ảnh (thường là 'image', nhưng có khi là 'img')
            if 'image' in item:
                image_data = item['image']
            elif 'img' in item:
                image_data = item['img']
            else:
                continue # Bỏ qua nếu không tìm thấy ảnh
            
            try:
                # Convert sang RGB để tránh lỗi
                if image_data.mode != 'RGB':
                    image_data = image_data.convert('RGB')
                
                # Lưu file
                filename = f"image_{count:04d}.jpg"
                image_data.save(os.path.join(SAVE_FOLDER, filename), "JPEG", quality=95)
                count += 1
            except Exception as e:
                pass # Ảnh lỗi thì bỏ qua

        print(f"\n✅ HOÀN TẤT! Đã tải {count} ảnh.")

    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        print("💡 Gợi ý: Kiểm tra lại tên Dataset hoặc kết nối mạng.")

if __name__ == "__main__":
    download_from_huggingface()
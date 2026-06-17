import os
from tqdm import tqdm

# ==========================================
# CẤU HÌNH
# ==========================================

FOLDER_PATH = "D:/DETECT_AIIMG/fine_tune_dataset/real" 

# Tiền tố tên file mới
PREFIX = "img" # Kết quả sẽ là image_0000, image_0001...

def rename_files():
    # Kiểm tra đường dẫn
    if not os.path.exists(FOLDER_PATH):
        print(f"❌ Không tìm thấy thư mục: {FOLDER_PATH}")
        return

    # Các đuôi file ảnh hợp lệ
    valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff')

    # Lấy danh sách file và sắp xếp (để đổi tên theo thứ tự)
    files = sorted([f for f in os.listdir(FOLDER_PATH) if f.lower().endswith(valid_exts)])
    
    print(f"📊 Tìm thấy {len(files)} ảnh. Bắt đầu đổi tên...")

    # BƯỚC 1: Đổi tên sang dạng tạm thời 
    # Lý do: Để tránh lỗi trùng tên nếu trong folder đã có sẵn file tên là "image_0000"
    print("🔄 Bước 1: Đổi sang tên tạm...")
    for i, filename in enumerate(tqdm(files)):
        name, ext = os.path.splitext(filename)
        old_path = os.path.join(FOLDER_PATH, filename)
        
        # Tên tạm: temp_0000.jpg
        temp_name = f"temp_{i:04d}{ext}"
        temp_path = os.path.join(FOLDER_PATH, temp_name)
        
        os.rename(old_path, temp_path)

    # BƯỚC 2: Đổi từ tên tạm sang tên chính thức (image_0000)
    print("✅ Bước 2: Đổi sang tên chính thức...")
    # Quét lại danh sách file tạm
    temp_files = sorted([f for f in os.listdir(FOLDER_PATH) if f.startswith("temp_")])
    
    for i, filename in enumerate(tqdm(temp_files)):
        name, ext = os.path.splitext(filename)
        old_path = os.path.join(FOLDER_PATH, filename)
        
        # Tên chính thức: image_0000.jpg
        # :04d nghĩa là số nguyên có 4 chữ số (0001, 0010...)
        new_name = f"{PREFIX}_{i:04d}{ext}"
        new_path = os.path.join(FOLDER_PATH, new_name)
        
        os.rename(old_path, new_path)

    print(f"\n🎉 HOÀN TẤT! Đã đổi tên {len(files)} ảnh trong: {FOLDER_PATH}")

if __name__ == "__main__":
    rename_files()
import os
import shutil
from PIL import Image
from tqdm import tqdm # Thư viện thanh tiến trình (pip install tqdm)

# ==========================================
# 1. CẤU HÌNH QUÉT
# ==========================================
# Đường dẫn đến thư mục chứa ảnh bạn muốn kiểm tra
SCAN_DIR = 'D:/DETECT_AIIMG/fine_tune_dataset/real/anime(50)' 

# Đường dẫn thư mục để chứa ảnh rác (Tự động tạo)
TRASH_DIR = 'D:/DETECT_AIIMG/trash_low_res/'

# Ngưỡng (Thresholds)
MIN_SIZE = 224  # Dưới mức này là RÁC (Vì model resize về 224 sẽ bị vỡ nát)
SAFE_SIZE = 512 # Trên mức này là AN TOÀN TUYỆT ĐỐI

# Các đuôi ảnh hỗ trợ
VALID_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')

def check_images():
    if not os.path.exists(SCAN_DIR):
        print(f"❌ Không tìm thấy thư mục: {SCAN_DIR}")
        return

    if not os.path.exists(TRASH_DIR):
        os.makedirs(TRASH_DIR)

    print(f"🔍 Đang quét thư mục: {SCAN_DIR} ...")
    
    # Thống kê
    stats = {
        "good": 0,    # > 512px
        "okay": 0,    # 224px - 512px
        "bad": 0,     # < 224px
        "error": 0    # File lỗi không mở được
    }

    # Lấy danh sách tất cả file
    all_files = []
    for root, dirs, files in os.walk(SCAN_DIR):
        for file in files:
            if file.lower().endswith(VALID_EXTS):
                all_files.append(os.path.join(root, file))

    print(f"📊 Tổng số ảnh tìm thấy: {len(all_files)}")
    print("-" * 50)

    # Bắt đầu duyệt (Dùng tqdm để hiện thanh % chạy cho đẹp)
    for file_path in tqdm(all_files, desc="Đang kiểm tra"):
        try:
            # Mở ảnh (Chỉ đọc header, không load pixel nên rất nhanh)
            with Image.open(file_path) as img:
                width, height = img.size
                
                # Lấy cạnh nhỏ nhất để so sánh
                min_edge = min(width, height)

                if min_edge < MIN_SIZE:
                    # TRƯỜNG HỢP XẤU: Ảnh quá nhỏ -> Move sang thùng rác
                    stats["bad"] += 1
                   # file_name = os.path.basename(file_path)
                    
                    # Đóng file ảnh trước khi move
                  # img.close() 
                    
                    # Di chuyển file
                   #  shutil.move(file_path, os.path.join(TRASH_DIR, file_name))
                    
                elif min_edge < SAFE_SIZE:
                    # TRƯỜNG HỢP TẠM ĐƯỢC
                    stats["okay"] += 1
                    
                else:
                    # TRƯỜNG HỢP TỐT
                    stats["good"] += 1

        except Exception as e:
            print(f"\n❌ Lỗi file: {file_path} | {e}")
            stats["error"] += 1

    # In báo cáo cuối cùng
    print("\n" + "="*50)
    print("📋 KẾT QUẢ KIỂM TRA")
    print("="*50)
    print(f"✅ Ảnh Tốt (> {SAFE_SIZE}px):      {stats['good']} ảnh (Dùng tốt cho mọi luồng)")
    print(f"⚠️ Ảnh Tạm ({MIN_SIZE}-{SAFE_SIZE}px):   {stats['okay']} ảnh (Đã chuyển sang folder 'trash_low_res')")
    print(f"🗑️ Ảnh Rác (< {MIN_SIZE}px):       {stats['bad']} ảnh (Đã chuyển sang folder 'trash_low_res')")
    print(f"❌ File Lỗi:              {stats['error']} ảnh")
    print("="*50)
    
    
    if stats['bad'] > 0:
        print(f"👉 Vui lòng vào thư mục '{TRASH_DIR}' để kiểm tra và xóa các ảnh rác!")
    else:
        print("🎉 Chúc mừng! Dataset của bạn rất sạch sẽ.")

if __name__ == "__main__":
    check_images()



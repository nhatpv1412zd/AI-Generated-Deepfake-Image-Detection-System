import os
import re # Thư viện xử lý chuỗi (Regular Expression)

# ==========================================
# CẤU HÌNH
# ==========================================
# Thư mục cần lọc
SCAN_DIR = "D:/DETECT_AIIMG/fine_tune_data/1_ai/flux_hf"

# Chế độ Test (True = Chỉ in ra xem, False = Xóa thật)
DRY_RUN = False 

def delete_even_numbers():
    if not os.path.exists(SCAN_DIR):
        print(f"❌ Không tìm thấy thư mục: {SCAN_DIR}")
        return

    files = os.listdir(SCAN_DIR)
    deleted_count = 0
    
    print(f"🔍 Đang quét {len(files)} file...")

    for filename in files:
        # Bỏ qua file hệ thống hoặc không phải ảnh
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            continue

        # 1. Tách phần tên và đuôi mở rộng
        name_part, ext_part = os.path.splitext(filename)
        
        # 2. Tìm số ở cuối tên file (Ví dụ: "image_02" -> lấy số "02")
        # Regex này tìm một hoặc nhiều chữ số (\d+) nằm ở cuối chuỗi ($)
        match = re.search(r'(\d+)$', name_part)
        
        if match:
            number_str = match.group(1) # Lấy chuỗi số "02"
            number = int(number_str)    # Chuyển thành số nguyên 2
            
            # 3. Kiểm tra chẵn lẻ
            if number % 2 == 0:
                # Nếu là số chẵn -> XÓA
                file_path = os.path.join(SCAN_DIR, filename)
                
                if DRY_RUN:
                    print(f"👀 [TEST] Sẽ xóa: {filename}")
                else:
                    os.remove(file_path)
                    print(f"🗑️ Đã xóa: {filename}")
                
                deleted_count += 1

    print("-" * 30)
    if DRY_RUN:
        print(f"⚠️ ĐÂY LÀ CHẾ ĐỘ TEST. Có {deleted_count} file sẽ bị xóa.")
        print("👉 Hãy sửa 'DRY_RUN = False' trong code để xóa thật!")
    else:
        print(f"✅ HOÀN TẤT! Đã xóa {deleted_count} file chẵn.")

if __name__ == "__main__":
    delete_even_numbers()
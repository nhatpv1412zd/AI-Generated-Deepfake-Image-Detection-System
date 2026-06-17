import os
import io
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

# IMPORT MODEL
# Đảm bảo model_arch.py nằm cùng thư mục với app.py
from model_arch import FusionModel 

app = FastAPI()

# Cấu hình CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. CẤU HÌNH PATH & DEVICE ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Lấy đường dẫn gốc của dự án (nơi chứa file app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Đường dẫn đến file weights và templates (Dùng os.path.join cho an toàn trên mọi hệ điều hành)
MODEL_PATH = os.path.join(BASE_DIR, "weights", "BEST_FUSION_FINETUNED_ULTIMATE.pth")
TEMPLATE_PATH = os.path.join(BASE_DIR, "templates", "index.html")

# --- 2. LOAD MODEL ---
print("⏳ Đang khởi động Server...")

# Khởi tạo model KHÔNG CẦN THAM SỐ 
# (Vì ta đã cài mặc định trong model_arch.py khớp với Optuna rồi)
model = FusionModel().to(DEVICE)

# Kiểm tra xem file weights có tồn tại không
if os.path.exists(MODEL_PATH):
    try:
        # load_state_dict: map_location để tránh lỗi khi train GPU mà máy thầy chỉ có CPU
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval() # Quan trọng: Chuyển sang chế độ dự đoán (tắt dropout)
        print(f"✅ Đã load Model thành công từ: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Lỗi nghiêm trọng khi load weights: {e}")
else:
    print(f"⚠️ CẢNH BÁO: Không tìm thấy file model tại: {MODEL_PATH}")
    print("   -> Server vẫn chạy nhưng dự đoán sẽ không chính xác!")

# --- 3. BỘ XỬ LÝ ẢNH ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # Chuẩn hóa theo ImageNet (vì dùng MobileNetV2)
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 4. API ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def home():
    if os.path.exists(TEMPLATE_PATH):
        with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Lỗi: Không tìm thấy file index.html trong thư mục templates!</h1>"

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Đọc ảnh
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Tiền xử lý
        img_t = transform(img).unsqueeze(0).to(DEVICE)
        
        # Dự đoán
        with torch.no_grad():
            output = model(img_t)
            probs = F.softmax(output, dim=1)
            score_fake = probs[0][1].item() 
            
        # Logic kết quả
        is_fake = score_fake > 0.5
        label = "Ảnh AI (FAKE)" if is_fake else "Ảnh Thật (REAL)"
        confidence = score_fake if is_fake else (1 - score_fake)
        
        return {
            "filename": file.filename,
            "prediction": label,
            "is_ai": is_fake,
            "confidence": f"{confidence:.2%}",
            "ai_score_raw": score_fake
        }
        
    except Exception as e:
        return {"error": f"Lỗi xử lý ảnh: {str(e)}"}

if __name__ == "__main__":
    print(f"🚀 Server đang chạy tại: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
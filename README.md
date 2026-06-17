

# 🛡️ Hệ Thống Nhận Diện Ảnh Deepfake (Fusion Triple-Branch)

Dự án này sử dụng kiến trúc mạng nơ-ron đa nhánh (Multi-branch) để phân tích và nhận diện các dấu vết của ảnh do trí tuệ nhân tạo (AI) tạo ra. Hệ thống kết hợp thông tin từ ba miền dữ liệu khác nhau để đạt được độ chính xác và tính ổn định cao nhất.

##  1. Kiến trúc Mô hình (Triple-Branch Fusion)

Mô hình **FusionModel** của dự án tích hợp 3 nhánh xử lý song song:

* **Spatial Branch (Nhánh Không Gian):** Sử dụng MobileNetV2 để trích xuất các đặc trưng ngữ nghĩa, hình dạng và chi tiết bề mặt.
* **Noise Branch (Nhánh Nhiễu):** Sử dụng lớp **BayarConv2d** để phát hiện các dấu vết nhiễu nội tại (Internal Noise) phát sinh trong quá trình tái tạo ảnh của thuật toán GAN/Diffusion.
* **Frequency Branch (Nhánh Tần Số):** Sử dụng biến đổi **FFT (Fast Fourier Transform)** để phân tích các sai lệch trong miền tần số, giúp phát hiện các cấu trúc lưới giả tạo mà mắt người không thấy được.

##  2. Kết quả Huấn luyện (Fine-tuning Results)

Mô hình đã được tối ưu hóa thông qua công cụ **Optuna** và thực hiện Fine-tune trên tập dữ liệu thực tế:

* **Độ chính xác (Validation Accuracy):** `88.75%`
* **Tỉ lệ dự đoán Fake (Fake Ratio):** `52.0%` (Đạt trạng thái cân bằng tuyệt đối, không bị thiên kiến).
* **Hàm mất mát (Final Loss):** `0.3370`
* **Phần cứng thử nghiệm:** NVIDIA GeForce RTX 3050 Laptop GPU.
* **Thời gian huấn luyện:** ~112s/epoch.

##  3. Cấu trúc thư mục dự án

```text
D:/DETECT_AIIMG/
├── app.py                   # Chạy giao diện Web (FastAPI)
├── model_arch.py            # Định nghĩa kiến trúc Fusion Model
├── training_scripts/        # Chứa mã nguồn huấn luyện
│   ├── fine_tune.py         # Huấn luyện mô hình chính thức
│   └── optuna_fine_tune.py  # Tìm kiếm siêu tham số tự động
├── weights/                 # Lưu trữ trọng số mô hình (.pth)
│   └── BEST_FUSION_FINETUNED_ULTIMATE.pth
├── logs/                    # Nhật ký quá trình huấn luyện
└── datasets/                # Thư mục chứa dữ liệu hình ảnh

```

##  4. Hướng dẫn sử dụng

### Cài đặt môi trường

```bash
# Tạo môi trường ảo
python -m venv deepfake_env
source deepfake_env/bin/activate

# Cài đặt các thư viện cần thiết
pip install torch torchvision fastapi uvicorn pillow numpy optuna

```

### Chạy ứng dụng Web

1. Đảm bảo file trọng số `BEST_FUSION_FINETUNED_ULTIMATE.pth` đã nằm trong thư mục `weights/`.
2. Khởi chạy server:

```bash
python app.py

```

3. Truy cập trình duyệt tại địa chỉ: `http://127.0.0.1:8000`

##  5. Đặc điểm nổi bật

* **Chống Overfitting:** Áp dụng các kỹ thuật tăng cường dữ liệu mạnh mẽ như *JPEG Compression* và *Moire Pattern Simulation*.
* **Tính ổn định:** Kết quả Fusion luôn cao hơn các nhánh đơn lẻ nhờ khả năng bù trừ sai số giữa các miền đặc trưng.
* **Tối ưu hóa:** Sử dụng **Optuna** để tìm ra bộ tham số (Learning Rate, Weight Decay) tốt nhất cho dữ liệu thực tế.

---

*Dự án được phát triển cho mục đích nghiên cứu về an ninh mạng và xác thực dữ liệu số.*
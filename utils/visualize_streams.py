import os
# 1. FIX LỖI OMP TRÊN WINDOWS (BẮT BUỘC)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import torch.fft

# Thay đường dẫn ảnh bạn muốn soi vào đây
IMAGE_PATH = "D:/DETECT_AIIMG/Real_test_img/real_img_2.jpg" 

# ==========================================
# 1. CÁC LỚP XỬ LÝ (COPY TỪ MODEL)
# ==========================================
class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        super(BayarConv2d, self).__init__()
        self.in_channels = in_channels; self.out_channels = out_channels; self.kernel_size = kernel_size
        self.stride = stride; self.padding = padding
        self.minus1 = (torch.ones(in_channels, out_channels, 1) * -1.000)
        self.kernel = nn.Parameter(torch.rand(in_channels, out_channels, kernel_size ** 2 - 1), requires_grad=False)
        
    def forward(self, x):
        ctr = self.kernel_size ** 2 // 2
        real_kernel = torch.cat([self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]], dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        kernel_sum = real_kernel.sum(dim=(2, 3), keepdim=True)
        real_kernel = real_kernel / kernel_sum 
        real_kernel[:, :, self.kernel_size//2, self.kernel_size//2] = -1
        return F.conv2d(x, real_kernel, stride=self.stride, padding=self.padding)

class FrequencyTransform(nn.Module):
    def __init__(self): super(FrequencyTransform, self).__init__()
    def forward(self, x):
        fft = torch.fft.fft2(x)
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        mag = torch.log(torch.abs(fft) + 1e-8)
        mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-8)
        return mag

# ==========================================
# 2. HÀM TRỰC QUAN HÓA
# ==========================================
def visualize(img_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🔍 Đang xử lý ảnh: {img_path}")

    if not os.path.exists(img_path):
        print(f"❌ Không tìm thấy file: {img_path}")
        return

    # Load ảnh
    try:
        img_raw = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"❌ Lỗi đọc ảnh: {e}")
        return

    # Transform chuẩn
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_t = transform(img_raw).unsqueeze(0).to(device)

    # Khởi tạo bộ lọc
    bayar = BayarConv2d(3, 3, padding=2).to(device)
    freq = FrequencyTransform().to(device)

    # Chạy qua các luồng
    with torch.no_grad():
        # 1. Spatial (Ảnh gốc đã chuẩn hóa)
        # Denormalize để hiển thị màu đúng
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        viz_spatial = img_t.cpu().squeeze(0).permute(1, 2, 0).numpy()
        viz_spatial = std * viz_spatial + mean
        viz_spatial = np.clip(viz_spatial, 0, 1)

        # 2. Noise (Bayar)
        out_noise = bayar(img_t)
        # Lấy trung bình 3 kênh để ra ảnh xám
        viz_noise = out_noise.cpu().squeeze(0).mean(dim=0).numpy()

        # 3. Frequency (FFT)
        out_freq = freq(img_t)
        # Lấy trung bình 3 kênh
        viz_freq = out_freq.cpu().squeeze(0).mean(dim=0).numpy()

    # Vẽ hình
    plt.figure(figsize=(15, 5))

    # Hình 1: Spatial
    plt.subplot(1, 3, 1)
    plt.imshow(viz_spatial)
    plt.title("1. Miền Không Gian (Spatial)\n(Mắt người nhìn thấy)")
    plt.axis('off')

    # Hình 2: Noise
    plt.subplot(1, 3, 2)
    plt.imshow(viz_noise, cmap='gray')
    plt.title("2. Miền Nhiễu (Noise)\n(Qua bộ lọc BayarConv)")
    plt.axis('off')

    # Hình 3: Frequency
    plt.subplot(1, 3, 3)
    plt.imshow(viz_freq, cmap='inferno') # Màu nhiệt
    plt.title("3. Miền Tần Số (Frequency)\n(Phổ năng lượng Fourier)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()
    print("✅ Đã hiển thị biểu đồ!")

if __name__ == "__main__":
    visualize(IMAGE_PATH)
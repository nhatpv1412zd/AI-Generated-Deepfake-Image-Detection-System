import torch
import torch.nn as nn
import torch.nn.functional as F  # <--- Đã thêm dòng này để dùng F.conv2d
from torchvision import models
import torch.fft

# ==========================================
# 1. SPATIAL BRANCH
# ==========================================
class SpatialBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(SpatialBranchModel, self).__init__()
        # weights=None vì chúng ta sẽ load weights sau hoặc train từ đầu
        self.backbone = models.mobilenet_v2(weights=None) 
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        
    def forward_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ==========================================
# 2. NOISE BRANCH (BayarConv)
# ==========================================
class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        super(BayarConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = (torch.ones(in_channels, out_channels, 1) * -1.000)
        self.kernel = nn.Parameter(torch.rand(in_channels, out_channels, kernel_size ** 2 - 1), requires_grad=True)
        
    def forward(self, x):
        ctr = self.kernel_size ** 2 // 2
        real_kernel = torch.cat([self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]], dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        kernel_sum = real_kernel.sum(dim=(2, 3), keepdim=True)
        real_kernel = real_kernel / kernel_sum 
        real_kernel[:, :, self.kernel_size//2, self.kernel_size//2] = -1
        return F.conv2d(x, real_kernel, stride=self.stride, padding=self.padding)

class NoiseBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(NoiseBranchModel, self).__init__()
        self.bayar_conv = BayarConv2d(in_channels=3, out_channels=3, kernel_size=5, padding=2)
        self.backbone = models.mobilenet_v2(weights=None)
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        
    def forward_features(self, x):
        x = self.bayar_conv(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ==========================================
# 3. FREQUENCY BRANCH (FFT)
# ==========================================
class FrequencyTransform(nn.Module):
    def __init__(self): super(FrequencyTransform, self).__init__()
    def forward(self, x):
        fft = torch.fft.fft2(x)
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        mag = torch.log(torch.abs(fft) + 1e-8)
        mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-8)
        return mag

class FrequencyBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(FrequencyBranchModel, self).__init__()
        self.freq_transform = FrequencyTransform()
        self.backbone = models.mobilenet_v2(weights=None)
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        
    def forward_features(self, x):
        x = self.freq_transform(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ==========================================
# 4. FUSION MODEL (Kết hợp 3 nhánh)
# ==========================================
class FusionModel(nn.Module):
    # Đã thêm giá trị mặc định (Default Values) để gọi FusionModel() không bị lỗi
    def __init__(self, 
                 params_spatial={'hidden': 256, 'dropout': 0.27}, 
                 params_noise={'hidden': 256, 'dropout': 0.417}, 
                 params_freq={'hidden': 128, 'dropout': 0.525}):
        super(FusionModel, self).__init__()
        
        self.spatial = SpatialBranchModel(feature_dim=256, num_classes=2, **params_spatial)
        self.noise = NoiseBranchModel(feature_dim=256, num_classes=2, **params_noise)
        self.freq = FrequencyBranchModel(feature_dim=256, num_classes=2, **params_freq)
        
        # 256 + 256 + 256 = 768 đầu vào cho lớp Fusion
        self.fusion_fc = nn.Sequential(
            nn.Linear(768, 256), 
            nn.ReLU(), 
            nn.Dropout(0.5),
            nn.Linear(256, 64), 
            nn.ReLU(), 
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        f_s = self.spatial.forward_features(x)
        f_n = self.noise.forward_features(x)
        f_f = self.freq.forward_features(x)
        
        # Nối 3 vector lại
        return self.fusion_fc(torch.cat((f_s, f_n, f_f), dim=1))
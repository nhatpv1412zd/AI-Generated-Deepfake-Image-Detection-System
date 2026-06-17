import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import os
import torch.fft

# ==========================================
# 1. CẤU HÌNH
# ==========================================

PARAMS_SPATIAL = {'hidden': 256, 'dropout':0.27} 
PARAMS_NOISE   = {'hidden': 256, 'dropout':  0.41697026717045543} 
PARAMS_FREQ    = {'hidden': 128, 'dropout': 0.5254568539785482  } 
MODEL_PATH = 'BEST_FUSION_FINETUNED_ULTIMATE.pth'
TEST_FOLDER = "D:/DETECT_AIIMG/Real_test_img" # Thư mục ảnh test khó

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. ĐỊNH NGHĨA LẠI TOÀN BỘ CLASS
# ==========================================

# --- SPATIAL ---
class SpatialBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(SpatialBranchModel, self).__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
    def forward_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        return self.fc(x)

# --- NOISE ---
class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        super(BayarConv2d, self).__init__()
        self.in_channels = in_channels; self.out_channels = out_channels; self.kernel_size = kernel_size
        self.stride = stride; self.padding = padding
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

# --- FREQ ---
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

# --- FUSION ---
class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        self.spatial = SpatialBranchModel(feature_dim=256, num_classes=2, **PARAMS_SPATIAL)
        self.noise = NoiseBranchModel(feature_dim=256, num_classes=2, **PARAMS_NOISE)
        self.freq = FrequencyBranchModel(feature_dim=256, num_classes=2, **PARAMS_FREQ)
        
        # Classifier
        self.fusion_fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        f_s = self.spatial.forward_features(x)
        f_n = self.noise.forward_features(x)
        f_f = self.freq.forward_features(x)
        return self.fusion_fc(torch.cat((f_s, f_n, f_f), dim=1))

# ==========================================
# 3. MAIN TEST
# ==========================================
def run_test():
    print("⏳ Loading Fusion Model...")
    model = FusionModel().to(device)
    
    # Load weights với strict=False để bỏ qua sự khác biệt nhỏ nếu có
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
        print("✅ Load model OK!")
    except Exception as e:
        print(f"❌ Lỗi load: {e}")
        return

    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("\n" + "="*65)
    print(f"{'FILE':<25} | {'DỰ ĐOÁN':<10} | {'ĐỘ TỰ TIN (FAKE)'}")
    print("="*65)

    for fname in os.listdir(TEST_FOLDER):
        if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(TEST_FOLDER, fname)
            try:
                img = Image.open(path).convert('RGB')
                img_t = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    out = model(img_t)
                    prob = F.softmax(out, dim=1)
                    score_ai = prob[0][1].item() # Class 1 = AI
                
                label = "AI (FAKE)" if score_ai > 0.5 else "REAL"
                color = "\033[91m" if score_ai > 0.5 else "\033[92m"
                reset = "\033[0m"
                
                print(f"{fname[:25]:<25} | {color}{label:<10}{reset} | {score_ai:.2%}")
            except: pass

if __name__ == "__main__":
    run_test()
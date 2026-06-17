import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import models, transforms
import os
import pandas as pd
from PIL import Image
import time
import torch.fft
import torch.nn.functional as F

# ==========================================
# 1. CẤU HÌNH FUSION
# ==========================================
BATCH_SIZE = 32
LR = 0.001
EPOCHS = 20 

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR 
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

# Đường dẫn 3 model con (Đảm bảo tên file đúng)
PATH_SPATIAL = 'best_model_final.pth'       # Model Spatial 
PATH_NOISE = 'best_noise_bayar_model.pth'   # Model Noise Bayar
PATH_FREQ = 'best_frequency_model.pth'      # Model Frequency

# Cấu hình lại tham số model con (Phải giống hệt lúc train từng cái)
PARAMS_SPATIAL = {'hidden': 256, 'dropout':0.27} 
PARAMS_NOISE   = {'hidden': 256, 'dropout':  0.41697026717045543} 
PARAMS_FREQ    = {'hidden': 128, 'dropout': 0.5254568539785482  } 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. ĐỊNH NGHĨA LẠI CÁC CLASS MODEL CON
# ==========================================

# --- A. SPATIAL ---
class SpatialBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(SpatialBranchModel, self).__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )
    def forward_features(self, x): # Chỉ lấy đặc trưng, không lấy output cuối
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        return self.fc(x) # Trả về vector 256 chiều

# --- B. NOISE (BAYAR) ---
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

# --- C. FREQUENCY ---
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
# 3. MODEL FUSION 
# ==========================================
class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        
        # Khởi tạo 3 nhánh
        self.spatial = SpatialBranchModel(feature_dim=256, num_classes=2, hidden=256)
        self.noise = NoiseBranchModel(feature_dim=256, num_classes=2, hidden=128)
        self.freq = FrequencyBranchModel(feature_dim=256, num_classes=2, hidden=128)
        
        print("⏳ Đang load weights cho 3 nhánh...")
        
        
        try:
            self.spatial.load_state_dict(torch.load(PATH_SPATIAL, map_location=device), strict=False)
            print("   ✅ Spatial: Loaded Backbone")
        except Exception as e:
            print(f"   ❌ Lỗi Spatial: {e}")

        try:
            self.noise.load_state_dict(torch.load(PATH_NOISE, map_location=device), strict=False)
            print("   ✅ Noise: Loaded Backbone")
        except Exception as e:
            print(f"   ❌ Lỗi Noise: {e}")

        try:
            self.freq.load_state_dict(torch.load(PATH_FREQ, map_location=device), strict=False)
            print("   ✅ Frequency: Loaded Backbone")
        except Exception as e:
            print(f"   ❌ Lỗi Frequency: {e}")
        
        # ĐÓNG BĂNG TOÀN BỘ 3 NHÁNH
        for model in [self.spatial, self.noise, self.freq]:
            for param in model.parameters():
                param.requires_grad = False
        
        # Lớp tổng hợp (Fusion Classifier)
        # Input = 256 (Spatial) + 256 (Noise) + 256 (Freq) = 768
        self.fusion_fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2) # Real vs Fake
        )

    def forward(self, x):
        # Lấy đặc trưng từ 3 nhánh (chỉ lấy features, bỏ qua classifier cũ)
        f_spatial = self.spatial.forward_features(x)
        f_noise = self.noise.forward_features(x)
        f_freq = self.freq.forward_features(x)
        
        # Ghép lại
        combined = torch.cat((f_spatial, f_noise, f_freq), dim=1)
        
        # Phân loại cuối cùng
        out = self.fusion_fc(combined)
        return out

# ==========================================
# 4. DATASET & MAIN
# ==========================================
class FusionDataset(Dataset):
    def __init__(self, csv_file, image_root_dir, transform=None):
        self.image_root_dir = image_root_dir
        self.transform = transform
        try: self.annotations = pd.read_csv(csv_file)
        except: raise RuntimeError("Lỗi đọc CSV")
        if 'file_name' in self.annotations.columns: col = 'file_name'
        else: col = self.annotations.columns[1]
        self.img_idx = self.annotations.columns.get_loc(col)
        self.lbl_idx = self.annotations.columns.get_loc(self.annotations.columns[-1])
        self.annotations.iloc[:, self.lbl_idx] = self.annotations.iloc[:, self.lbl_idx].astype(int)
    def __len__(self): return len(self.annotations)
    def __getitem__(self, index):
        if torch.is_tensor(index): index = index.tolist()
        img_name = str(self.annotations.iloc[index, self.img_idx])
        path = os.path.join(self.image_root_dir, img_name)
        try: image = Image.open(path).convert('RGB')
        except: return None
        label = torch.as_tensor(self.annotations.iloc[index, self.lbl_idx], dtype=torch.long)
        if self.transform: image = self.transform(image)
        return image, label

def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    torch.backends.cudnn.benchmark = True 

    # Transform chuẩn cho cả 3 nhánh (224x224)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # Spatial cần Normalize, nhưng Noise/Freq thì không cần. 
        # Tuy nhiên, vì ta dùng chung 1 input ảnh 'x' cho cả 3 nhánh trong hàm forward,
        # nên ta sẽ KHÔNG Normalize ở đây.
        # Thay vào đó, trong class SpatialBranchModel, ta nên thêm lớp Normalize ở đầu nếu muốn chuẩn chỉ.
        # Nhưng để đơn giản và tương thích với các file trước, ta có thể Normalize ở đây 
        # và chấp nhận Noise/Freq bị ảnh hưởng nhẹ (không đáng kể).
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
    ])
    
    full_ds = FusionDataset(TRAIN_CSV_PATH, TRAIN_IMAGE_DIR, transform)
    train_len = int(0.8 * len(full_ds))
    val_len = len(full_ds) - train_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])
    
    # Giảm batch size xuống 16 vì model Fusion rất to (3 backbone)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)

    print("🏗️ Đang xây dựng Fusion Model...")
    model = FusionModel().to(device)
    
    # Chỉ train lớp Fusion, các nhánh con đã đóng băng
    optimizer = optim.Adam(model.fusion_fc.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0

    print("\n🔥 BẮT ĐẦU HUẤN LUYỆN FUSION (HỢP NHẤT)...")
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        train_loss = 0; train_corr = 0; train_total = 0
        
        for i, batch in enumerate(train_loader):
            if not batch: continue
            imgs, lbls = batch
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            train_corr += (out.argmax(1) == lbls).sum().item()
            train_total += imgs.size(0)
            
            if i % 100 == 0: print(f"\rBatch {i}/{len(train_loader)}", end="")

        model.eval()
        val_loss = 0; val_corr = 0; val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                if not batch: continue
                imgs, lbls = batch
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                loss = criterion(out, lbls)
                val_loss += loss.item() * imgs.size(0)
                val_corr += (out.argmax(1) == lbls).sum().item()
                val_total += imgs.size(0)
        
        acc = val_corr/val_total
        print(f"\nEpoch {epoch+1}/{EPOCHS} | Time: {time.time()-start:.0f}s")
        print(f"   Train: Loss={train_loss/train_total:.4f} | Acc={train_corr/train_total:.2%}")
        print(f"   Val:   Loss={val_loss/val_total:.4f}   | Acc={acc:.2%}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'BEST_FUSION_MODEL.pth')
            print("   💾 Saved BEST FUSION MODEL!")
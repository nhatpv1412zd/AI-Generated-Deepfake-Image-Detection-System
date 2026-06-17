import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import models, transforms
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import pandas as pd
from PIL import Image
import time
import torch.fft

# ==========================================
# 1. CẤU HÌNH 
# ==========================================
BEST_LR = 3.097000476702157e-05            
BEST_OPTIMIZER = 'Adam'     
BEST_BATCH_SIZE = 32       
BEST_DROPOUT = 0.5254568539785482        
BEST_HIDDEN = 128         


NUM_EPOCHS_FROZEN = 5       # Giai đoạn 1: Đóng băng
NUM_EPOCHS_UNFROZEN = 25    # Giai đoạn 2: Rã đông
TOTAL_EPOCHS = NUM_EPOCHS_FROZEN + NUM_EPOCHS_UNFROZEN

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR 
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. MODEL FREQUENCY (KÈM UNFREEZE XỊN)
# ==========================================
class FrequencyTransform(nn.Module):
    def __init__(self): 
        super(FrequencyTransform, self).__init__()

    def forward(self, x):
        # 1. Biến đổi Fourier (FFT)
        fft = torch.fft.fft2(x)
        
        # 2. Đưa tần số thấp vào giữa
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        
        # 3. Lấy biên độ (Magnitude) + Log scale
        mag = torch.log(torch.abs(fft) + 1e-8)
        
        # 4. Chuẩn hóa cục bộ (Instance Normalization)
        mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-8)
        
        return mag

class FrequencyBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(FrequencyBranchModel, self).__init__()
        
        self.freq_transform = FrequencyTransform()
        
        # Backbone
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Mặc định đóng băng toàn bộ lúc đầu
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        x = self.freq_transform(x) # Biến ảnh RGB thành ảnh Phổ
        x = self.features(x)       # MobileNet trích xuất đặc trưng phổ
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return self.classifier(x)
    
    # --- HÀM RÃ ĐÔNG THÔNG MINH  ---
    def unfreeze_backbone(self, percent=0.3):
        """
        Chỉ rã đông 'percent' % số block cuối cùng của mạng.
        Các block đầu (học nét cơ bản) vẫn được đóng băng để tránh mất kiến thức.
        """
        # Lấy danh sách các lớp con trong backbone
        children = list(self.backbone.features.children())
        total_layers = len(children)
        unfreeze_count = int(total_layers * percent)
        start_index = total_layers - unfreeze_count
        
        print(f"🔓 Đang rã đông {unfreeze_count}/{total_layers} block cuối cùng của MobileNet...")
        
        for i, child in enumerate(children):
            if i >= start_index:
                for param in child.parameters():
                    param.requires_grad = True
            else:
                # Đảm bảo các lớp đầu vẫn đóng băng
                for param in child.parameters():
                    param.requires_grad = False

# ==========================================
# 3. DATASET
# ==========================================
class SpatialDataset(Dataset):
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

# ==========================================
# 4. MAIN
# ==========================================
if __name__ == "__main__":

    print(f"✅ Đang chạy trên thiết bị: {device}")
    # Tăng tốc phần cứng
    torch.backends.cudnn.benchmark = True 

    # --- TRANSFORMS CHO FREQUENCY ---
    # Lưu ý: Frequency cần chi tiết pixel gốc, KHÔNG normalize theo ImageNet
    transform = transforms.Compose([
        transforms.Resize((224, 224)), # Ảnh to để FFT chi tiết
        transforms.ToTensor(),         # Chuyển thành Tensor [0, 1]
    ])
    
    full_ds = SpatialDataset(TRAIN_CSV_PATH, TRAIN_IMAGE_DIR, transform)
    train_len = int(0.8 * len(full_ds))
    val_len = len(full_ds) - train_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])
    
    print(f"📊 Train: {len(train_ds)} | Val: {len(val_ds)}")
    
    # Dùng num_workers=4 cho nhanh (nếu Windows lỗi thì về 0)
    train_loader = DataLoader(train_ds, batch_size=BEST_BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BEST_BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)

    # Setup Model & Optimizer
    model = FrequencyBranchModel(num_classes=2, dropout=BEST_DROPOUT, hidden=BEST_HIDDEN).to(device)
    criterion = nn.CrossEntropyLoss()
    
    if BEST_OPTIMIZER == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=BEST_LR)
    else:
        optimizer = optim.SGD(model.parameters(), lr=BEST_LR, momentum=0.9)
        
    # Scheduler: SGDR (Cosine Restart)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
    best_acc = 0.0

    print("\n🔥 BẮT ĐẦU HUẤN LUYỆN FREQUENCY (FFT)...")
    
    for epoch in range(TOTAL_EPOCHS):
        start = time.time()
        
        # --- CHUYỂN GIAI ĐOẠN ---
        if epoch == NUM_EPOCHS_FROZEN:
            print("\n" + "="*40)
            print("❄️  GIAI ĐOẠN 2: RÃ ĐÔNG FREQUENCY STREAM  ❄️")
            print("="*40)
            
            # 1. Rã đông 30% lớp cuối
            model.unfreeze_backbone(percent=0.3)
            
            # 2. Giảm LR 10 lần để tinh chỉnh nhẹ nhàng
            new_lr = BEST_LR / 10
            print(f"📉 Giảm Learning Rate: {BEST_LR} -> {new_lr}")
            for g in optimizer.param_groups: g['lr'] = new_lr
            
            # 3. Reset Scheduler
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)

        # --- TRAIN ---
        model.train()
        train_loss = 0.0; train_corr = 0; train_total = 0
        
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
            
            # Step scheduler theo batch
            scheduler.step(epoch + i / len(train_loader))

        # --- VALIDATE ---
        model.eval()
        val_loss = 0.0; val_corr = 0; val_total = 0
        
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
        
        # Thống kê
        t_loss = train_loss / train_total
        t_acc = train_corr / train_total
        v_loss = val_loss / val_total
        v_acc = val_corr / val_total
        
        print(f"Epoch {epoch+1}/{TOTAL_EPOCHS} | Time: {time.time()-start:.0f}s")
        print(f"   Train: Loss={t_loss:.4f} | Acc={t_acc:.2%}")
        print(f"   Val:   Loss={v_loss:.4f}   | Acc={v_acc:.2%}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), 'best_frequency_model.pth')
            print(f"   💾 Saved Best Model: {best_acc:.2%}")

    print("\n🎉 HOÀN TẤT!")
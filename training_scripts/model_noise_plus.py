import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import models, transforms
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import os
import pandas as pd
from PIL import Image
import time

# ==========================================
# 1. CẤU HÌNH (Dùng ảnh gốc, không cần ảnh noise)
# ==========================================
BEST_LR =  0.0008751221063297386/2          # giam 1/2 size_batch de toi uu vram nen giam 1/2 lr
BEST_BATCH_SIZE = 32
BEST_DROPOUT = 0.41697026717045543
BEST_HIDDEN = 256

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR # <--- DÙNG LUÔN THƯ MỤC GỐC (RGB)
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

NUM_EPOCHS_FROZEN = 5
NUM_EPOCHS_UNFROZEN = 25
TOTAL_EPOCHS = NUM_EPOCHS_FROZEN + NUM_EPOCHS_UNFROZEN

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. LỚP BAYAR CONV (SOTA FILTER)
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
        real_kernel = torch.cat([
            self.kernel[:, :, :ctr],
            self.minus1.to(self.kernel.device),
            self.kernel[:, :, ctr:]
        ], dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        kernel_sum = real_kernel.sum(dim=(2, 3), keepdim=True)
        real_kernel = real_kernel / kernel_sum 
        real_kernel[:, :, self.kernel_size//2, self.kernel_size//2] = -1
        return F.conv2d(x, real_kernel, stride=self.stride, padding=self.padding)

# ==========================================
# 3. MODEL NOISE (BAYAR -> MOBILENET)
# ==========================================
class NoiseBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(NoiseBranchModel, self).__init__()
        
        # Input RGB -> Bayar Conv (Ra 3 kênh nhiễu)
        self.bayar_conv = BayarConv2d(in_channels=3, out_channels=3, kernel_size=5, padding=2)
        
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # MobileNet nhận đầu vào là output của Bayar
        # Ta đóng băng backbone như thường lệ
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
        # 1. Trích xuất nhiễu từ ảnh gốc
        x = self.bayar_conv(x)
        # 2. Đưa nhiễu vào MobileNet
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return self.classifier(x)

    def unfreeze_backbone(self, percent=0.3):
        total = len(list(self.backbone.features.children()))
        unfreeze = int(total * percent)
        print(f"🔓 Rã đông {unfreeze} blocks cho Noise Stream...")
        for i, child in enumerate(self.backbone.features.children()):
            if i >= total - unfreeze:
                for param in child.parameters(): param.requires_grad = True

# ==========================================
# 4. MAIN & DATASET (Giống hệt Spatial)
# ==========================================
# (Phần Dataset code y hệt SpatialDataset vì dùng chung ảnh gốc và CSV gốc)
class SpatialDataset(Dataset):
    def __init__(self, csv_file, image_root_dir, transform=None):
        self.image_root_dir = image_root_dir
        self.transform = transform
        try: self.annotations = pd.read_csv(csv_file)
        except: raise RuntimeError("Lỗi đọc CSV")
        if 'file_name' in self.annotations.columns: col_name = 'file_name'
        else: col_name = self.annotations.columns[1]
        self.img_idx = self.annotations.columns.get_loc(col_name)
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
    
    # Transform chuẩn
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),      
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    full_ds = SpatialDataset(TRAIN_CSV_PATH, TRAIN_IMAGE_DIR, transform)
    train_len = int(0.8 * len(full_ds))
    val_len = len(full_ds) - train_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])
    
    # Lưu ý: num_workers=4 cho nhanh
    train_loader = DataLoader(train_ds, batch_size=BEST_BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BEST_BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)

    model = NoiseBranchModel(num_classes=2, dropout=BEST_DROPOUT, hidden=BEST_HIDDEN).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=BEST_LR) # Thường Adam tốt cho Noise hơn SGD
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    best_acc = 0.0

    print("\n🔥 TRAIN NOISE STREAM (RGB -> BAYAR -> MOBILENET)...")
    
    for epoch in range(TOTAL_EPOCHS):
        start = time.time()
        
        # --- GIAI ĐOẠN 2: RÃ ĐÔNG ---
        if epoch == NUM_EPOCHS_FROZEN:
            print("\n" + "="*40)
            print("❄️  GIAI ĐOẠN 2: RÃ ĐÔNG NOISE STREAM  ❄️")
            print("="*40)
            model.unfreeze_backbone(0.3)
            # Giảm LR
            for g in optimizer.param_groups: g['lr'] = BEST_LR / 10
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)

        # ==========================
        # 1. HUẤN LUYỆN (TRAIN)
        # ==========================
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for i, batch in enumerate(train_loader):
            if not batch: continue
            imgs, lbls = batch
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            optimizer.zero_grad()
            
            # Tính toán output một lần để dùng cho cả Loss và Acc
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            
            loss.backward()
            optimizer.step()
            
            # Cộng dồn Loss và Số câu đúng
            train_loss += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(1) == lbls).sum().item()
            train_total += imgs.size(0)
            
            scheduler.step(epoch + i / len(train_loader))

        # Tính trung bình Train
        avg_train_loss = train_loss / train_total
        avg_train_acc = train_correct / train_total

        # ==========================
        # 2. KIỂM THỬ (VALIDATION)
        # ==========================
        model.eval()
        val_correct = 0
        val_total_loss = 0.0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if not batch: continue
                imgs, lbls = batch
                imgs, lbls = imgs.to(device), lbls.to(device)
                
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                
                val_total_loss += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == lbls).sum().item()
                val_total += imgs.size(0)
        
        # Tính trung bình Val
        avg_val_loss = val_total_loss / val_total
        avg_val_acc = val_correct / val_total
        
        dur = time.time() - start
        
        # IN RA ĐẦY ĐỦ 5 CHỈ SỐ
        print(f"Epoch {epoch+1}/{TOTAL_EPOCHS} | Time: {dur:.0f}s")
        print(f"   Train: Loss={avg_train_loss:.4f} | Acc={avg_train_acc:.2%}")
        print(f"   Val:   Loss={avg_val_loss:.4f}   | Acc={avg_val_acc:.2%}")
        
        # Lưu model
        if avg_val_acc > best_acc:
            best_acc = avg_val_acc
            torch.save(model.state_dict(), 'best_noise_bayar_model.pth')
            print(f"   💾 Đã lưu model tốt nhất: {best_acc:.2%}")
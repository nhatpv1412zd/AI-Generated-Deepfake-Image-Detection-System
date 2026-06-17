import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import models, transforms
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import os
import pandas as pd
from PIL import Image
import time

# ==========================================
# 1. CẤU HÌNH 
# ==========================================
# các thông số đã tìm được 
BEST_LR = 0.00816          
BEST_OPTIMIZER = 'SGD'     
BEST_BATCH_SIZE = 32       
BEST_DROPOUT = 0.27        
BEST_HIDDEN = 256          

# Cấu hình huấn luyện
NUM_EPOCHS_FROZEN = 5      # Giai đoạn 1: Đóng băng (Học nhanh)
NUM_EPOCHS_UNFROZEN = 25   # Giai đoạn 2: Rã đông (Tinh chỉnh sâu)
TOTAL_EPOCHS = NUM_EPOCHS_FROZEN + NUM_EPOCHS_UNFROZEN

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR 
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. DATASET & MODEL
# ==========================================
class SpatialDataset(Dataset):
    def __init__(self, csv_file, image_root_dir, transform=None):
        self.image_root_dir = image_root_dir
        self.transform = transform
        try:
            self.annotations = pd.read_csv(csv_file)
        except:
            raise RuntimeError("Lỗi đọc CSV")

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
        try:
            image = Image.open(path).convert('RGB')
        except:
            return None
        
        label = torch.as_tensor(self.annotations.iloc[index, self.lbl_idx], dtype=torch.long)
        if self.transform: image = self.transform(image)
        return image, label

def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

class SpatialBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout=0.5, hidden=128):
        super(SpatialBranchModel, self).__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Đóng băng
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
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return self.classifier(x)
    
    def unfreeze_backbone(self, percent=0.3):
        total_layers = len(list(self.backbone.features.children()))
        unfreeze_layers = int(total_layers * percent)
        print(f" Đang rã đông {unfreeze_layers}/{total_layers} block cuối cùng...")
        for i, child in enumerate(self.backbone.features.children()):
            if i >= total_layers - unfreeze_layers:
                for param in child.parameters():
                    param.requires_grad = True

# ==========================================
# 3. CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    print(f" Đang chạy trên thiết bị: {device}")
    # Load Data (Ảnh 224x224 chuẩn)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),      
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    full_dataset = SpatialDataset(TRAIN_CSV_PATH, TRAIN_IMAGE_DIR, transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    # num_workers=6 để chạy nhanh (nếu lỗi Windows thì sửa thành 0)
    train_loader = DataLoader(train_ds, batch_size=BEST_BATCH_SIZE, shuffle=True, num_workers=6, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BEST_BATCH_SIZE, shuffle=False, num_workers=6, pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    
    print(f" Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Setup Model
    model = SpatialBranchModel(num_classes=2, dropout=BEST_DROPOUT, hidden=BEST_HIDDEN).to(device)
    criterion = nn.CrossEntropyLoss()
    
    if BEST_OPTIMIZER == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=BEST_LR)
    else:
        optimizer = optim.SGD(model.parameters(), lr=BEST_LR, momentum=0.9)

    # Scheduler SGDR
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    best_acc = 0.0

    print("\n BẮT ĐẦU HUẤN LUYỆN FINAL...")
    
    for epoch in range(TOTAL_EPOCHS):
        start = time.time()
        
        # --- GIAI ĐOẠN 2: RÃ ĐÔNG ---
        if epoch == NUM_EPOCHS_FROZEN:
            print("\n" + "="*40)
            print("  GIAI ĐOẠN 2: RÃ ĐÔNG & FINE-TUNING  ")
            print("="*40)
            model.unfreeze_backbone(percent=0.3)
            
            # Giảm LR đi 10 lần
            new_lr = BEST_LR / 10
            print(f" Giảm Learning Rate từ {BEST_LR} -> {new_lr}")
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)

        # --- TRAIN ---
        model.train()
        train_loss = 0
        
        # --- DÙNG ENUMERATE ĐỂ LẤY INDEX (batch_idx) ---
        for batch_idx, batch in enumerate(train_loader):
            if not batch: continue
            imgs, lbls = batch
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            
            # Cập nhật Scheduler theo từng batch
            # epoch + (batch_idx / tổng số batch) = epoch dạng thập phân (VD: 1.5)
            scheduler.step(epoch + batch_idx / len(train_loader))

        # --- VALIDATE ---
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for batch in val_loader:
                if not batch: continue
                imgs, lbls = batch
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                val_correct += (outputs.argmax(1) == lbls).sum().item()
        
        acc = val_correct / len(val_ds)
        duration = time.time() - start
        cur_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch+1}/{TOTAL_EPOCHS} | LR: {cur_lr:.6f} | Time: {duration:.0f}s | Train Loss: {train_loss/len(train_ds):.4f} | Val Acc: {acc:.2%}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'best_spatial_model.pth')
            print(f"    Lưu model tốt nhất: {best_acc:.2%}")

    print("\n HOÀN TẤT! Model tốt nhất lưu tại 'best_spatial_model.pth'")
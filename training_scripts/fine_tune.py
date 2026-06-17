
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
import time
import random
from io import BytesIO
import numpy as np
from model_arch import FusionModel 

# ==========================================
# 1. CẤU HÌNH
# ==========================================
BATCH_SIZE = 8
LR = 4.797866990967518e-05
EPOCHS = 10
WEIGHT_DECAY = 0.000489006703920878

DATA_DIR = 'datasets/fine_tune_dataset' 

# Đường dẫn file weights (tính từ thư mục chạy script hoặc tuyệt đối)
# Nếu script nằm trong training_scripts, ta nên trỏ ra ngoài
MODEL_PATH = os.path.join(parent_dir, 'weights', 'BEST_FUSION_MODEL.pth')
SAVE_PATH = os.path.join(parent_dir, 'weights', 'BEST_FUSION_FINETUNED_ULTIMATE.pth')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. BỘ AUGMENTATION & DATASET WRAPPER
# ==========================================
class RandomJPEGCompression(object):
    def __init__(self, quality_range=(50, 90), p=0.5):
        self.quality_range = quality_range; self.p = p
    def __call__(self, img):
        if random.random() < self.p:
            img = img.convert('RGB')
            q = random.randint(*self.quality_range)
            buffer = BytesIO(); img.save(buffer, 'JPEG', quality=q); buffer.seek(0)
            return Image.open(buffer)
        return img

class SimulateMoirePattern(object):
    def __init__(self, p=0.5): self.p = p
    def __call__(self, img):
        if random.random() < self.p:
            img = img.convert('RGB')
            img_np = np.array(img).astype(np.float32)
            h, w, c = img_np.shape
            x = np.arange(w); y = np.arange(h); X, Y = np.meshgrid(x, y)
            freq = random.uniform(0.2, 0.6); angle = random.uniform(0, 3.14)
            sine_wave = np.sin(X * np.cos(angle) * freq + Y * np.sin(angle) * freq)
            alpha = random.uniform(0.05, 0.15)
            img_moire = img_np * (1 - alpha) + (sine_wave[:, :, None] * 255 * alpha)
            return Image.fromarray(np.clip(img_moire, 0, 255).astype(np.uint8))
        return img

class TransformSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform: x = self.transform(x)
        return x, y
    def __len__(self): return len(self.subset)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    RandomJPEGCompression(quality_range=(55, 90), p=0.2),
    SimulateMoirePattern(p=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True 

    print("🚀 ĐANG CHUẨN BỊ FINE-TUNE FUSION (ULTIMATE)...")
    print(f"📂 Working Directory: {os.getcwd()}")
    print(f"🔗 Import model từ: {os.path.join(parent_dir, 'model_arch.py')}")
    
    # 1. Load Data
    try:
        full_dataset_raw = ImageFolder(root=DATA_DIR)
        print(f"🔍 Tìm thấy Classes: {full_dataset_raw.classes}")
        print(f"📊 Tổng ảnh: {len(full_dataset_raw)}")
        
        train_len = int(0.8 * len(full_dataset_raw))
        val_len = len(full_dataset_raw) - train_len
        train_subset, val_subset = random_split(full_dataset_raw, [train_len, val_len])
        
        train_ds = TransformSubset(train_subset, transform=train_transform)
        val_ds = TransformSubset(val_subset, transform=val_transform)
        
    except Exception as e:
        print(f"❌ Lỗi đọc dữ liệu: {e}")
        sys.exit()
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_fn)
    
    print(f"✅ Dữ liệu sẵn sàng: {len(full_dataset_raw)} ảnh")

    # 2. Load Model (Từ class đã import)
    # Lưu ý: FusionModel() sẽ lấy tham số mặc định được định nghĩa trong model_arch.py
    model = FusionModel().to(device)
    
    try:
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
            print(f"✅ Đã load weights từ: {MODEL_PATH}")
        else:
            print(f"⚠️ Cảnh báo: Không tìm thấy file {MODEL_PATH}, sẽ train từ đầu.")
    except Exception as e:
        print(f"⚠️ Lỗi load model cũ: {e}")

    # 3. UNFREEZE
    print("🔓 Mở khóa toàn bộ model để fine-tune...")
    for param in model.parameters():
        param.requires_grad = True

    # 4. Optimizer & Loop
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0

    print("\n🔥 BẮT ĐẦU HUẤN LUYỆN...")
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        train_loss = 0; train_corr = 0; train_total = 0
        
        for i, (imgs, lbls) in enumerate(train_loader):
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            train_corr += (out.argmax(1) == lbls).sum().item()
            train_total += imgs.size(0)
            
            if i % 20 == 0: print(f"\rEpoch {epoch+1} | Batch {i}/{len(train_loader)}", end="")
        
        scheduler.step() 

        # Validate
        model.eval()
        val_correct = 0; val_total = 0
        pred_fake_count = 0
        
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                val_correct += (out.argmax(1) == lbls).sum().item()
                val_total += imgs.size(0)
                pred_fake_count += (out.argmax(1) == 1).sum().item()
        
        acc = val_correct / val_total
        ratio_fake = pred_fake_count / val_total
        
        cur_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{EPOCHS} | Time: {time.time()-start:.0f}s | LR: {cur_lr:.8f}")
        print(f"   Train: Loss={train_loss/train_total:.4f} | Acc={train_corr/train_total:.2%}")
        print(f"   Val:   Acc={acc:.2%} | Fake Ratio: {ratio_fake:.1%}")
        
        if acc > best_acc:
            best_acc = acc
            # Lưu model vào thư mục weights ở cha
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"   💾 Saved NEW BEST Model tại: {SAVE_PATH}")

    print("\n🎉 FINE-TUNE HOÀN TẤT!")
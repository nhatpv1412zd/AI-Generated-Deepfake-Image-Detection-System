import sys
import os
import random
import numpy as np
from io import BytesIO
from PIL import Image

# ==========================================
# 1. SETUP ĐƯỜNG DẪN & MÔI TRƯỜNG
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

# Fix lỗi OMP trên Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
import optuna

# Import Model
from model_arch import FusionModel

# ==========================================
# 2. CẤU HÌNH (HARDCODE ĐỂ TRÁNH LỖI)
# ==========================================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Đường dẫn tuyệt đối (Sửa lại nếu cần)
DATA_DIR = r"D:\DETECT_AIIMG\datasets\fine_tune_dataset"
PRETRAINED_PATH = r"D:\DETECT_AIIMG\weights\BEST_FUSION_MODEL.pth"

BATCH_SIZE = 8
N_TRIALS = 1
EPOCHS_PER_TRIAL = 3 

# ==========================================
# 3. CLASS AUGMENTATION & DATASET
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

def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

# ==========================================
# 4. HÀM MỤC TIÊU OPTUNA
# (Nhận loader từ bên ngoài truyền vào)
# ==========================================
def objective(trial, train_loader, val_loader):
    # A. Hyperparameters
    lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD"])

    # B. Model
    model = FusionModel().to(DEVICE)
    
    # Load weights
    if os.path.exists(PRETRAINED_PATH):
        try:
            model.load_state_dict(torch.load(PRETRAINED_PATH, map_location=DEVICE), strict=False)
        except Exception:
            pass # Bỏ qua lỗi lệch device nếu có
    else:
        # Nếu không thấy file thì báo lỗi ngay ở trial đầu tiên
        if trial.number == 0:
            raise FileNotFoundError(f"Không tìm thấy file: {PRETRAINED_PATH}")

    # Unfreeze
    for param in model.parameters():
        param.requires_grad = True

    # C. Optimizer
    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()

    # D. Train Loop
    for epoch in range(EPOCHS_PER_TRIAL):
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            optimizer.zero_grad()
            output = model(imgs)
            loss = criterion(output, lbls)
            loss.backward()
            optimizer.step()
        
        # E. Validate
        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                output = model(imgs)
                _, predicted = torch.max(output.data, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()
        
        accuracy = correct / total
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return accuracy

# ==========================================
# 5. MAIN EXECUTION (VÙNG AN TOÀN)
# ==========================================
if __name__ == "__main__":
    # Toàn bộ việc Load dữ liệu nằm trong này -> Fix lỗi Windows
    print(f"🔧 Device: {DEVICE}")
    print(f"📂 Data: {DATA_DIR}")
    print(f"📂 Weight: {PRETRAINED_PATH}")

    # --- 1. Load Data ---
    print("⏳ Đang load dữ liệu...")
    if not os.path.exists(DATA_DIR):
        print(f"❌ LỖI: Không tìm thấy thư mục {DATA_DIR}")
        sys.exit()

    full_dataset = ImageFolder(root=DATA_DIR)
    train_len = int(0.8 * len(full_dataset))
    val_len = len(full_dataset) - train_len
    train_subset, val_subset = random_split(full_dataset, [train_len, val_len])
    
    # Transform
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

    train_ds = TransformSubset(train_subset, transform=train_transform)
    val_ds = TransformSubset(val_subset, transform=val_transform)
    
    # ✅ DÙNG NUM_WORKERS=4 THOẢI MÁI VÌ ĐÃ NẰM TRONG MAIN
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    
    print(f"✅ Đã load xong: {len(full_dataset)} ảnh.")
    print(f"🚀 Bắt đầu tìm kiếm tham số ({N_TRIALS} lần thử)...")
    
    # --- 2. Chạy Optuna ---
    # Dùng lambda để truyền loader vào hàm objective
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    
    try:
        study.optimize(lambda trial: objective(trial, train_loader, val_loader), n_trials=N_TRIALS)
    except KeyboardInterrupt:
        print("\n🛑 Đã dừng thủ công!")

    # --- 3. Lưu kết quả ---
    if len(study.trials) > 0:
        print("\n=========================================")
        print(f"Best Accuracy: {study.best_value:.2%}")
        print("Best Parameters:", study.best_params)
        
        log_path = os.path.join(parent_dir, 'logs', 'optuna_finetune_results.txt')
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"Best Accuracy: {study.best_value:.2%}\nParams: {study.best_params}\n")
        print(f"💾 Đã lưu kết quả vào: {log_path}")
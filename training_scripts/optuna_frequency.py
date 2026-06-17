import os
# 1. Fix lỗi OMP (Bắt buộc trên Windows)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import models, transforms
import pandas as pd
from PIL import Image
import sys
import torch.fft # Thư viện Fourier

# ==========================================
# 1. CẤU HÌNH
# ==========================================
N_TRIALS = 20      
EPOCHS_PER_TRIAL = 4  # Chạy 1 epoch cho nhanh
SUBSET_SIZE = 10000   # Lấy 10k ảnh

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR 
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

if not torch.cuda.is_available():
    raise RuntimeError("❌ Cần GPU để chạy!")
device = torch.device("cuda:0")

# Tăng tốc phần cứng
torch.backends.cudnn.benchmark = True 

# ==========================================
# 2. MODEL FREQUENCY (FFT + MOBILENET)
# ==========================================
class FrequencyTransform(nn.Module):
    def __init__(self):
        super(FrequencyTransform, self).__init__()

    def forward(self, x):
        # 1. Biến đổi Fourier (FFT)
        fft = torch.fft.fft2(x)
        
        # 2. Dịch chuyển tần số thấp vào giữa
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        
        # 3. Lấy biên độ (Magnitude) và Log
        mag = torch.log(torch.abs(fft) + 1e-8)
        
        # 4. Chuẩn hóa cục bộ (Instance Normalization)
        mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-8)
        
        return mag

class FrequencyBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout_rate=0.5, hidden_dim=128):
        super(FrequencyBranchModel, self).__init__()
        
        self.freq_transform = FrequencyTransform()
        
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Đóng băng backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate), 
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = self.freq_transform(x) # Biến ảnh RGB thành ảnh Phổ
        x = self.features(x)       # MobileNet trích xuất đặc trưng phổ
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return self.classifier(x)

# ==========================================
# 3. DATASET CLASS (Global)
# ==========================================
class SpatialDataset(Dataset):
    def __init__(self, csv_file, image_root_dir, transform=None):
        self.image_root_dir = image_root_dir
        self.transform = transform
        try: self.annotations = pd.read_csv(csv_file)
        except: raise RuntimeError(f"Lỗi đọc CSV")
        
        if 'file_name' in self.annotations.columns: image_col_name = 'file_name'
        else: image_col_name = self.annotations.columns[1] 
        label_col_name = self.annotations.columns[-1]

        self.image_col_idx = self.annotations.columns.get_loc(image_col_name)
        self.label_col_idx = self.annotations.columns.get_loc(label_col_name)
        self.annotations.iloc[:, self.label_col_idx] = self.annotations.iloc[:, self.label_col_idx].astype(int)

    def __len__(self): return len(self.annotations)

    def __getitem__(self, index):
        if torch.is_tensor(index): index = index.tolist()
        img_name = str(self.annotations.iloc[index, self.image_col_idx])
        path = os.path.join(self.image_root_dir, img_name)
        try: image = Image.open(path).convert('RGB')
        except: return None
        
        label = self.annotations.iloc[index, self.label_col_idx]
        label_tensor = torch.as_tensor(label, dtype=torch.long)
        
        if self.transform: image_tensor = self.transform(image)
        else: image_tensor = image
        return image_tensor, label_tensor

def collate_fn_freq(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

# ==========================================
# 4. HÀM OPTUNA (Nhận data từ tham số)
# ==========================================
def objective(trial, train_subset, val_subset):
    # Gợi ý tham số
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD"])
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    dropout_rate = trial.suggest_float("dropout_rate", 0.2, 0.6)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256])

    # Setup Model Frequency
    model = FrequencyBranchModel(num_classes=2, dropout_rate=dropout_rate, hidden_dim=hidden_dim).to(device)
    
    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        
    criterion = nn.CrossEntropyLoss()
    
    # DataLoader dùng dữ liệu truyền vào
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn_freq, persistent_workers=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn_freq, persistent_workers=True)

    for epoch in range(EPOCHS_PER_TRIAL):
        model.train()
        for batch in train_loader:
            if batch is None: continue
            inputs, labels = batch
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                inputs, labels = batch
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        trial.report(accuracy, epoch)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return accuracy

# ==========================================
# 5. MAIN (Load Data Ở Đây)
# ==========================================
if __name__ == "__main__":
    print("⏳ Đang tải dữ liệu Frequency (10,000 ảnh)...")

    # LƯU Ý QUAN TRỌNG: Frequency KHÔNG DÙNG Normalize ImageNet
    transform = transforms.Compose([
        transforms.Resize((224, 224)), # 128px để tune nhanh
        transforms.ToTensor(),         # Chỉ chuyển thành Tensor
    ])

    full_dataset = SpatialDataset(csv_file=TRAIN_CSV_PATH, image_root_dir=TRAIN_IMAGE_DIR, transform=transform)

    subset_indices = torch.randperm(len(full_dataset))[:SUBSET_SIZE]
    subset_data = Subset(full_dataset, subset_indices)

    train_size = int(0.8 * len(subset_data))
    val_size = len(subset_data) - train_size
    train_subset, val_subset = random_split(subset_data, [train_size, val_size])

    print(f"📊 Dữ liệu sẵn sàng: {len(subset_data)} ảnh")
    
    print("\n🚀 BẮT ĐẦU TÌM KIẾM THAM SỐ FREQUENCY TỐI ƯU...")
    
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    
    # Kỹ thuật Lambda để truyền data vào
    study.optimize(lambda trial: objective(trial, train_subset, val_subset), n_trials=N_TRIALS)

    print("\n" + "="*40)
    print("🎉 KẾT QUẢ TỐI ƯU NHẤT (FREQUENCY):")
    print(f"🏆 Best Val Accuracy: {study.best_value:.2%}")
    print("🛠️  Params:", study.best_params)
    
    with open("optuna_freq_results.txt", "w") as f:
        f.write(f"Best Accuracy: {study.best_value:.4f}\n")
        for key, value in study.best_params.items():
            f.write(f"{key}: {value}\n")
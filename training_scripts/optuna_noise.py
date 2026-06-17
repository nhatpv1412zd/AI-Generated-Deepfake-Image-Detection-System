import os
# 1. Fix lỗi OMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import models, transforms
import pandas as pd
from PIL import Image
import sys

# ==========================================
# 1. CẤU HÌNH
# ==========================================
N_TRIALS = 20      
EPOCHS_PER_TRIAL = 1  
SUBSET_SIZE = 10000   # 10k ảnh

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR # Dùng ảnh gốc RGB (BayarConv tự xử lý)
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

if not torch.cuda.is_available():
    raise RuntimeError("❌ Cần GPU để chạy!")
device = torch.device("cuda:0")

torch.backends.cudnn.benchmark = True 

# ==========================================
# 2. MODEL NOISE (BAYAR + MOBILENET)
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

class NoiseBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout_rate=0.5, hidden_dim=128):
        super(NoiseBranchModel, self).__init__()
        self.bayar_conv = BayarConv2d(in_channels=3, out_channels=3, kernel_size=5, padding=2)
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.features = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(self.backbone.last_channel, feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(), nn.Dropout(dropout_rate), 
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        x = self.bayar_conv(x)
        x = self.features(x)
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
    dropout_rate = trial.suggest_float("dropout_rate", 0.3, 0.6)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256])

    # Setup Model Noise
    model = NoiseBranchModel(num_classes=2, dropout_rate=dropout_rate, hidden_dim=hidden_dim).to(device)
    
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
    print("⏳ Đang tải dữ liệu Noise Bayar (10,000 ảnh)...")

    # Dùng ảnh 128x128 để Tune cho nhanh
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),      
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_dataset = SpatialDataset(csv_file=TRAIN_CSV_PATH, image_root_dir=TRAIN_IMAGE_DIR, transform=transform)

    subset_indices = torch.randperm(len(full_dataset))[:SUBSET_SIZE]
    subset_data = Subset(full_dataset, subset_indices)

    train_size = int(0.8 * len(subset_data))
    val_size = len(subset_data) - train_size
    train_subset, val_subset = random_split(subset_data, [train_size, val_size])

    print(f"📊 Dữ liệu sẵn sàng: {len(subset_data)} ảnh")
    
    print("\n🚀 BẮT ĐẦU TÌM KIẾM THAM SỐ NOISE TỐI ƯU...")
    
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    
    # Kỹ thuật Lambda để truyền data vào
    study.optimize(lambda trial: objective(trial, train_subset, val_subset), n_trials=N_TRIALS)

    print("\n" + "="*40)
    print("🎉 KẾT QUẢ TỐI ƯU NHẤT (NOISE):")
    print(f"🏆 Best Val Accuracy: {study.best_value:.2%}")
    print("🛠️  Params:", study.best_params)
    
    with open("optuna_noise_results.txt", "w") as f:
        f.write(f"Best Accuracy: {study.best_value:.4f}\n")
        for key, value in study.best_params.items():
            f.write(f"{key}: {value}\n")
import os
# 1. Fix lỗi OMP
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

# ==========================================
# 1. CẤU HÌNH
# ==========================================
N_TRIALS = 20      
EPOCHS_PER_TRIAL = 1  
SUBSET_SIZE = 10000   

DATA_DIR = 'D:/DETECT_AI_IMG/datasets/base_dataset/'
TRAIN_IMAGE_DIR = DATA_DIR 
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train.csv')

if not torch.cuda.is_available():
    raise RuntimeError("❌ Cần GPU để chạy!")
device = torch.device("cuda:0")

torch.backends.cudnn.benchmark = True 

# ==========================================
# 2. MODEL & DATASET CLASSES (Giữ nguyên Global)
# ==========================================
class SpatialTransferBranch(nn.Module):
    def __init__(self, output_features=256):
        super(SpatialTransferBranch, self).__init__()
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        for param in mobilenet.parameters():
            param.requires_grad = False 
        self.features = mobilenet.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(mobilenet.last_channel, output_features)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.fc(x)
        return x

class SpatialBranchModel(nn.Module):
    def __init__(self, feature_dim=256, num_classes=2, dropout_rate=0.5, hidden_dim=128):
        super(SpatialBranchModel, self).__init__()
        self.spatial_feature_extractor = SpatialTransferBranch(output_features=feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate), 
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, spatial_input):
        features = self.spatial_feature_extractor(spatial_input)
        output = self.classifier(features)
        return output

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
# 3. HÀM OPTUNA (Sửa để nhận data từ tham số)
# ==========================================
# Thêm train_subset, val_subset vào tham số hàm
def objective(trial, train_subset, val_subset):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD"])
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    dropout_rate = trial.suggest_float("dropout_rate", 0.2, 0.5)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256])

    model = SpatialBranchModel(num_classes=2, dropout_rate=dropout_rate, hidden_dim=hidden_dim).to(device)
    
    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        
    criterion = nn.CrossEntropyLoss()
    
    # DataLoader dùng dữ liệu được truyền vào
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
# 4. MAIN (CHUYỂN LOAD DATA VÀO ĐÂY)
# ==========================================
if __name__ == "__main__":
    # --- LOAD DATA Ở ĐÂY ĐỂ TRÁNH BỊ WORKER LOAD LẠI ---
    print("⏳ Đang tải dữ liệu (10,000 ảnh)...")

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

    print(f"📊 Dữ liệu sẵn sàng: {len(subset_data)} ảnh (Train: {len(train_subset)}, Val: {len(val_subset)})")
    
    print("\n🚀 BẮT ĐẦU TÌM KIẾM THAM SỐ SPATIAL TỐI ƯU...")
    
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    
    # --- KỸ THUẬT LAMBDA: Truyền dữ liệu vào hàm objective ---
    study.optimize(lambda trial: objective(trial, train_subset, val_subset), n_trials=N_TRIALS)

    print("\n" + "="*40)
    print("🎉 KẾT QUẢ TỐI ƯU NHẤT (SPATIAL):")
    print(f"🏆 Best Val Accuracy: {study.best_value:.2%}")
    print("🛠️  Params:", study.best_params)
    
    with open("optuna_spatial_results.txt", "w") as f:
        f.write(f"Best Accuracy: {study.best_value:.4f}\n")
        for key, value in study.best_params.items():
            f.write(f"{key}: {value}\n")
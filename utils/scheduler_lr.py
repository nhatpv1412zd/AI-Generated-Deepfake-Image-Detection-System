import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision.models import resnet18
import math

# --- CẤU HÌNH CHUNG ---
TOTAL_EPOCHS = 100
START_LR = 0.1

model = resnet18()

# ==========================================
# 1. CHIẾN THUẬT: COSINE ANNEALING (Cơ bản)
# ==========================================
optimizer_1 = optim.SGD(model.parameters(), lr=START_LR)
# Giảm từ từ về 0 trong suốt 100 epoch
scheduler_1 = optim.lr_scheduler.CosineAnnealingLR(optimizer_1, T_max=TOTAL_EPOCHS)
history_1 = []

# ==========================================
# 2. CHIẾN THUẬT: WARM RESTARTS (SGDR - Sóng biển)
# ==========================================
optimizer_2 = optim.SGD(model.parameters(), lr=START_LR)
# Chu kỳ đầu 20 epoch, chu kỳ sau gấp đôi (20 -> 40 -> 80...)
scheduler_2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_2, T_0=20, T_mult=2)
history_2 = []

# ==========================================
# 3. CHIẾN THUẬT: REDUCE ON PLATEAU (Bậc thang)
# ==========================================
optimizer_3 = optim.SGD(model.parameters(), lr=START_LR)
# Nếu Loss không giảm trong 10 epoch, chia LR cho 10
scheduler_3 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_3, mode='min', factor=0.1, patience=10)
history_3 = []

# --- TẠO DỮ LIỆU LOSS GIẢ (Để test cái Plateau) ---
# Giả vờ Loss giảm nhanh lúc đầu, rồi bị kẹt (không giảm) từ epoch 30 trở đi
# Để ép Scheduler phải giảm LR
mock_loss = [0.9 * (0.95 ** i) for i in range(30)] + [0.2] * 70

# ==========================================
# VÒNG LẶP MÔ PHỎNG (SIMULATION LOOP)
# ==========================================
print("⏳ Đang vẽ biểu đồ...")
for epoch in range(TOTAL_EPOCHS):
    
    # --- Ghi lại LR hiện tại ---
    history_1.append(optimizer_1.param_groups[0]['lr'])
    history_2.append(optimizer_2.param_groups[0]['lr'])
    history_3.append(optimizer_3.param_groups[0]['lr'])
    
    # --- Bước nhảy Optimizer (Giả vờ train) ---
    optimizer_1.step()
    optimizer_2.step()
    optimizer_3.step()
    
    # --- Cập nhật Scheduler ---
    scheduler_1.step()          # Cosine thường
    scheduler_2.step()          # Warm Restarts
    scheduler_3.step(mock_loss[epoch]) # Plateau (Cần Loss để quyết định)

# ==========================================
# VẼ BIỂU ĐỒ (VISUALIZATION)
# ==========================================
plt.figure(figsize=(12, 10))
plt.suptitle(f'So sánh 3 Chiến Thuật Learning Rate (Trong {TOTAL_EPOCHS} Epochs)', fontsize=16, fontweight='bold')

# --- Biểu đồ 1: Cosine Annealing ---
plt.subplot(3, 1, 1)
plt.plot(history_1, color='blue', linewidth=2)
plt.title('1. Cosine Annealing (Cầu trượt êm ái)', fontsize=12, loc='left', fontweight='bold')
plt.ylabel('Learning Rate')
plt.grid(True, alpha=0.3)
plt.text(50, START_LR/2, 'Giảm mượt mà về 0', color='blue')

# --- Biểu đồ 2: Warm Restarts (SGDR) ---
plt.subplot(3, 1, 2)
plt.plot(history_2, color='purple', linewidth=2)
plt.title('2. Cosine with Warm Restarts (Sóng biển - Tái khởi động)', fontsize=12, loc='left', fontweight='bold')
plt.ylabel('Learning Rate')
plt.grid(True, alpha=0.3)
# Đánh dấu điểm restart
plt.axvline(x=20, color='red', linestyle='--', alpha=0.5)
plt.text(21, START_LR*0.8, 'Restart 1', color='red')
plt.axvline(x=60, color='red', linestyle='--', alpha=0.5) # 20 + 40 = 60
plt.text(61, START_LR*0.8, 'Restart 2', color='red')

# --- Biểu đồ 3: Reduce On Plateau ---
plt.subplot(3, 1, 3)
plt.plot(history_3, color='green', linewidth=2)
plt.title('3. ReduceLROnPlateau (Bậc thang - Phản ứng theo Loss)', fontsize=12, loc='left', fontweight='bold')
plt.xlabel('Epochs')
plt.ylabel('Learning Rate')
plt.grid(True, alpha=0.3)
plt.text(45, 0.015, 'Loss bị kẹt -> Giảm LR gấp', color='green')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
print("✅ Đã xong! Cửa sổ biểu đồ sẽ hiện lên ngay bây giờ.")
plt.show()
import torch
from torch.utils.data import Dataset, DataLoader
import time
import os
import sys
import torch.multiprocessing as mp
import queue

# =========================================================
# 1. ĐỊNH NGHĨA DATASET ĐƠN GIẢN
# =========================================================

class SimpleDelayDataset(Dataset):
    def __init__(self, size, delay=0.1):
        self.size = size
        self.delay = delay

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Simulate I/O latency
        time.sleep(self.delay) 
        
        # Return a dummy tensor and label
        data = torch.ones(1).float() * idx
        label = 0
        return data, label

# =========================================================
# 2. HÀM CHẠY KIỂM TRA TỐC ĐỘ
# =========================================================

def run_test_loader(workers, batch_size=64):
    
    dataset = SimpleDelayDataset(size=1000) # 1000 samples
    
    # KHI WORKERS > 0, LỖI SE XAY RA O DAY (TRUOC KHI LAP)
    try:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=False)
    except RuntimeError as e:
        print(f"\n ERROR: DataLoader setup failed for workers={workers}.")
        return 999 

    start_time = time.time()
    
    # 2. Loop through the entire DataLoader
    try:
        for i, (data, label) in enumerate(loader):
            pass # Load data without computation
    except RuntimeError as e:
        # Catch multiprocessing crash during the loop
        print(f"\n RUNTIME ERROR: Worker crashed during iteration for workers={workers}.")
        print("Vui long thu lai hoac giam workers.")
        return 999
    
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"Workers={workers}: Finished in {total_time:.2f} seconds")
    return total_time

# =========================================================
# 3. LOGIC CHÍNH VÀ BẢO VỆ TIẾN TRÌNH
# =========================================================

if __name__ == "__main__":
    
    print("--- MULTIPROCESSING STABILITY TEST ---")

    # FIX: Set start method for stability on Windows
    try:
        mp.set_start_method('spawn', force=True) 
        print(" Set start method to 'spawn'.")
    except RuntimeError:
        pass 

    print("---------------------------------------")

    # TEST 1: Sequential (Stable but Slow baseline)
    time_slow = run_test_loader(workers=0) 

    print("\n---------------------------------------")

    # TEST 2: Multiprocessing (Speed Test)
    # If the system is stable, this should be much faster than time_slow.
    time_fast = run_test_loader(workers=4)
    
    if time_fast != 999:
        print(f"\n RESULT: Speedup is {time_slow / time_fast:.1f} times faster!")
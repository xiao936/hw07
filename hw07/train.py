# =====================================
# 1. 环境与数据准备
# =====================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# 数据集路径（Kaggle上直接挂载即可）
data_dir = "/kaggle/input/chest-xray-pneumonia/chest_xray"
train_dir = os.path.join(data_dir, "train")
test_dir = os.path.join(data_dir, "test")
val_dir = os.path.join(data_dir, "val")

# 忽略原始val集，从train中重新划分训练/验证集
def load_data_paths(root_dir):
    paths = []
    labels = []
    for label, class_name in enumerate(["NORMAL", "PNEUMONIA"]):
        class_dir = os.path.join(root_dir, class_name)
        for img_name in os.listdir(class_dir):
            if img_name.endswith((".jpeg", ".jpg", ".png")):
                paths.append(os.path.join(class_dir, img_name))
                labels.append(label)
    return paths, labels

# 加载所有train数据
all_train_paths, all_train_labels = load_data_paths(train_dir)
# 按8:2划分新的训练/验证集
train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_train_paths, all_train_labels, test_size=0.2, random_state=42, stratify=all_train_labels
)
# 加载测试集
test_paths, test_labels = load_data_paths(test_dir)

# 统计样本分布
print("=== 数据集分布 ===")
print(f"训练集: {len(train_paths)} 张 (NORMAL: {train_labels.count(0)}, PNEUMONIA: {train_labels.count(1)})")
print(f"验证集: {len(val_paths)} 张 (NORMAL: {val_labels.count(0)}, PNEUMONIA: {val_labels.count(1)})")
print(f"测试集: {len(test_paths)} 张 (NORMAL: {test_labels.count(0)}, PNEUMONIA: {test_labels.count(1)})")

# 数据增强与预处理
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 自定义数据集类
class ChestXRayDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        img_path = self.paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# 创建DataLoader
batch_size = 32
train_dataset = ChestXRayDataset(train_paths, train_labels, train_transform)
val_dataset = ChestXRayDataset(val_paths, val_labels, val_test_transform)
test_dataset = ChestXRayDataset(test_paths, test_labels, val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

# =====================================
# 2. 模型构建（迁移学习ResNet50，推荐进阶方案）
# =====================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 加载预训练ResNet50
model = models.resnet50(pretrained=True)
# 冻结底层参数
for param in model.parameters():
    param.requires_grad = False
# 替换顶层分类器
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 1)  # 二分类，输出1个logit
model = model.to(device)

# 损失函数与优化器（处理类别不平衡，可设置pos_weight）
pos_weight = torch.tensor([len(train_labels)/(2*train_labels.count(1))]).to(device)  # 正类权重
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.fc.parameters(), lr=1e-4)

# =====================================
# 3. 训练与验证
# =====================================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc

def val_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc, all_preds, all_labels

# 训练循环
epochs = 10
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, _, _ = val_epoch(model, val_loader, criterion, device)
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
    print("-" * 50)

# 保存训练曲线
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.legend()
plt.savefig("figures/training_curves.png", bbox_inches="tight", dpi=300)
plt.close()

# =====================================
# 4. 测试集评估
# =====================================
test_loss, test_acc, test_preds, test_labels = val_epoch(model, test_loader, criterion, device)
precision = precision_score(test_labels, test_preds)
recall = recall_score(test_labels, test_preds)
f1 = f1_score(test_labels, test_preds)

print("=== 测试集指标 ===")
print(f"Accuracy: {test_acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\n分类报告:")
print(classification_report(test_labels, test_preds, target_names=["NORMAL", "PNEUMONIA"]))

# 混淆矩阵
cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["NORMAL", "PNEUMONIA"], 
            yticklabels=["NORMAL", "PNEUMONIA"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.savefig("figures/confusion_matrix.png", bbox_inches="tight", dpi=300)
plt.close()
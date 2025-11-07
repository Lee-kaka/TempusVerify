# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
#
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, random_split
# import matplotlib.pyplot as plt
# from sklearn.metrics import classification_report
# from wrist_dataset_augmented import AugmentedWristDataset, collate_fn
#
# from timesnet_classifier import TimesNetClassifier
#
# # # === 1. 加载数据（含增强） ===
# # dataset = AugmentedWristDataset("processed_data_2/", augment=True, augment_times=20)
# #
# # train_size = int(0.8 * len(dataset))
# # val_size = len(dataset) - train_size
# # train_set, val_set = random_split(dataset, [train_size, val_size])
# #
# # train_loader = DataLoader(train_set, batch_size=16, shuffle=True, collate_fn=collate_fn)
# # val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=collate_fn)
#
# from torch.utils.data import random_split
#
#
# full_dataset = AugmentedWristDataset("processed_data_2/", augment=True, augment_times=20)
#
# total_size = len(full_dataset)
# train_size = int(0.7 * total_size)
# val_size = int(0.15 * total_size)
# test_size = total_size - train_size - val_size
#
# torch.manual_seed(42)  # 任意固定种子都可以
# train_set, val_set, test_set = random_split(full_dataset, [train_size, val_size, test_size])
#
# train_loader = DataLoader(train_set, batch_size=16, shuffle=True, collate_fn=collate_fn)
# val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=collate_fn)
# test_loader = DataLoader(test_set, batch_size=16, shuffle=False, collate_fn=collate_fn)
#
# from collections import Counter
#
# # 统计每个子集中的用户分布（label 就是 user_id）
# train_labels = [item[1] for item in train_set]
# val_labels = [item[1] for item in val_set]
# test_labels = [item[1] for item in test_set]
#
#
# print("📊 User Distribution:")
# print("  Train:", Counter(train_labels))
# print("  Val:  ", Counter(val_labels))
# print("  Test: ", Counter(test_labels))
#
#
# # === 2. 初始化模型与训练参数 ===
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = TimesNetClassifier(input_dim=6, d_model=64, n_classes=5, n_blocks=2).to(device)
# optimizer = optim.Adam(model.parameters(), lr=1e-3)
# criterion = nn.CrossEntropyLoss()
#
# # === 3. 验证函数 ===
# def evaluate(model, loader, criterion, device):
#     model.eval()
#     total_loss, total_correct = 0, 0
#     with torch.no_grad():
#         for x, y, _ in loader:
#             x, y = x.to(device), y.to(device)
#             pred = model(x)
#             total_loss += criterion(pred, y).item() * x.size(0)
#             total_correct += (pred.argmax(1) == y).sum().item()
#     avg_loss = total_loss / len(loader.dataset)
#     avg_acc = total_correct / len(loader.dataset)
#     return avg_loss, avg_acc
#
# # === 4. 日志记录容器 ===
# train_loss_log = []
# val_loss_log = []
# val_acc_log = []
#
# # === 5. 训练循环 ===
# for epoch in range(1, 51):
#     model.train()
#     total_loss = 0
#     for x, y, _ in train_loader:
#         x, y = x.to(device), y.to(device)
#         optimizer.zero_grad()
#         loss = criterion(model(x), y)
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item() * x.size(0)
#
#     train_loss = total_loss / len(train_loader.dataset)
#     val_loss, val_acc = evaluate(model, val_loader, criterion, device)
#
#     train_loss_log.append(train_loss)
#     val_loss_log.append(val_loss)
#     val_acc_log.append(val_acc)
#
#     print(f"Epoch {epoch:02d}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
#
# # === 6. 保存模型 ===
# torch.save(model.state_dict(), "timesnet_identity.pth")
# print("✅ 模型已保存为 timesnet_identity.pth")
#
# # === 7. 绘制训练曲线 ===
# epochs = list(range(1, 51))
# plt.figure(figsize=(10, 4))
#
# plt.subplot(1, 2, 1)
# plt.plot(epochs, train_loss_log, label='Train Loss')
# plt.plot(epochs, val_loss_log, label='Val Loss')
# plt.title("Loss Curve")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend()
#
# plt.subplot(1, 2, 2)
# plt.plot(epochs, val_acc_log, label='Val Accuracy', color='green')
# plt.title("Validation Accuracy")
# plt.xlabel("Epoch")
# plt.ylabel("Accuracy")
# plt.ylim(0, 1)
# plt.legend()
#
# plt.tight_layout()
# plt.savefig("training_curves.png")
# plt.show()
#
# # 收集所有预测和真实标签
# model.eval()
# all_preds = []
# all_labels = []
#
# test_loss, test_acc = evaluate(model, test_loader, criterion, device)
# with torch.no_grad():
#     for x, y, _ in test_loader:
#         x = x.to(device)
#         pred = model(x)
#         all_preds.extend(pred.argmax(dim=1).cpu().numpy())
#         all_labels.extend(y.cpu().numpy())
#
# # 输出分类报告
# print("\n🧾 Final Classification Report:")
# print(f"Test Loss: {test_loss:.4f}")
# print(f"Test Accuracy: {test_acc:.4f}")
# report = classification_report(all_labels, all_preds, digits=2)
# print(report)
#
# with open("test_classification_report.txt", "w") as f:
#     f.write(report)


#

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from collections import Counter

from wrist_dataset_augmented import AugmentedWristDataset, collate_fn
from timesnet_classifier import TimesNetClassifier

# === 1. 加载增强后的数据集（所有样本都已增强）===
full_dataset = AugmentedWristDataset("processed_data_2/", augment=True, augment_times=20)

# === 2. 随机划分数据集（不再基于 event_id）===
total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

torch.manual_seed(42)
train_set, val_set, test_set = random_split(full_dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_set, batch_size=16, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False, collate_fn=collate_fn)

# === 3. 查看用户分布 ===
def get_label_distribution(subset):
    labels = [y for _, y, _, _ in subset]
    return Counter(labels)

print("📊 User Distribution:")
print("  Train:", get_label_distribution(train_set))
print("  Val:  ", get_label_distribution(val_set))
print("  Test: ", get_label_distribution(test_set))

# === 4. 初始化模型与训练参数 ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TimesNetClassifier(input_dim=7, d_model=64, n_classes=5, n_blocks=2).to(device)
optimizer = optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# === 5. 验证函数 ===
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct = 0, 0
    with torch.no_grad():
        for x, y, timestamps, _ in loader:
            x, y, timestamps = x.to(device), y.to(device), timestamps.to(device)
            pred = model(x, timestamps)
            total_loss += criterion(pred, y).item() * x.size(0)
            total_correct += (pred.argmax(1) == y).sum().item()
    avg_loss = total_loss / len(loader.dataset)
    avg_acc = total_correct / len(loader.dataset)
    return avg_loss, avg_acc

# === 6. 日志记录容器 ===
train_loss_log, train_acc_log = [], []
val_loss_log, val_acc_log = [], []

# === 7. 训练循环 ===
for epoch in range(1, 71):
    model.train()
    total_loss, total_correct = 0, 0
    for x, y, timestamps, _ in train_loader:
        x, y, timestamps = x.to(device), y.to(device), timestamps.to(device)
        optimizer.zero_grad()
        preds = model(x, timestamps)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_correct += (preds.argmax(1) == y).sum().item()

    train_loss = total_loss / len(train_loader.dataset)
    train_acc = total_correct / len(train_loader.dataset)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    train_loss_log.append(train_loss)
    train_acc_log.append(train_acc)
    val_loss_log.append(val_loss)
    val_acc_log.append(val_acc)

    print(f"Epoch {epoch:02d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
          f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

# === 8. 保存模型 ===
torch.save(model.state_dict(), "timesnet_identity.pth")
print("✅ 模型已保存为 timesnet_identity.pth")

# === 9. 绘制训练曲线 ===
epochs = list(range(1, 71))
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss_log, label='Train Loss')
plt.plot(epochs, val_loss_log, label='Val Loss')
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc_log, label='Train Acc', linestyle='--', color='blue')
plt.plot(epochs, val_acc_log, label='Val Acc', color='green')
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()

# === 10. 测试集评估 ===
model.eval()
all_preds, all_labels = [], []

test_loss, test_acc = evaluate(model, test_loader, criterion, device)
with torch.no_grad():
    for x, y, timestamps, _ in test_loader:
        x = x.to(device)
        timestamps = timestamps.to(device)
        pred = model(x, timestamps)
        all_preds.extend(pred.argmax(dim=1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())

print("\n🧾 Final Classification Report:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
report = classification_report(all_labels, all_preds, digits=2)
print(report)

# cm = confusion_matrix(all_labels, all_preds)
# disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# disp.plot()
# plt.savefig("confusion_matrix.png")
# plt.show()


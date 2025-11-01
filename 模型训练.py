import torch
import math
import time
import torch.nn as nn
from MyDataset import MyDataset
from torchvision.transforms import ToTensor,Compose,Resize,RandomHorizontalFlip,RandomRotation,ColorJitter,RandomResizedCrop,Normalize
from torch.utils.data import random_split, DataLoader
from ResNet18 import ResNet18
from MobileNetV3 import MobileNetV3
from torch.optim.lr_scheduler import CosineAnnealingLR


EPOCH = 5
LR = 1e-3
BATCH_SIZE = 32
val_rate = 0.2
test_rate = 0.2

weiht = 1e-4 # 权重衰减系数
dir_path = './archive/Dataset_1_12' # 数据集位置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # 判断环境加载设备

t = time.perf_counter()

transform = Compose([
    Resize((550,550)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
ds = MyDataset(dir_path,transform=transform)

total_ds_len = len(ds)
train_ds_len = int((1 - (val_rate + test_rate)) * total_ds_len)
val_ds_len = int(total_ds_len * val_rate)
test_ds_len = int(total_ds_len * test_rate)

train_ds, val_ds, test_ds = random_split(ds, [train_ds_len, val_ds_len, test_ds_len])

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

train_batch_len = math.ceil(len(train_ds) / BATCH_SIZE)
val_batch_len = math.ceil(len(val_ds) / BATCH_SIZE)
test_batch_len = math.ceil(len(test_ds) / BATCH_SIZE)

print(f"数据集大小：{total_ds_len}")
print(f"训练集大小{len(train_ds)}")
print(f"测试集大小{len(val_ds)}")
print(f"训练批次:{train_batch_len}")
print(f"验证批次:{val_batch_len}")
print(f"测试批次:{test_batch_len}")

# model = ResNet18()
model = MobileNetV3()
try:
    # model.load_state_dict(torch.load('./weights/ResNet18.pth', map_location=device, weights_only=True))
    model.load_state_dict(torch.load('./weights/MobileNetV3.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")

model.to(device) # 模型放在设备上

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR,weight_decay=weiht)

# 余弦退火
lr_scheduler = CosineAnnealingLR(
    optimizer=optimizer,
    T_max=EPOCH,
    eta_min=1e-6,
)

def train():
    train_loss = 0
    count = 0
    model.train()
    for i,(images,labels) in enumerate(train_dl):
        images, labels = images.to(device), labels.to(device) # 数据放在设备上
        optimizer.zero_grad()
        y = model(images)
        loss = loss_fn(y, labels)
        train_loss += loss.item()
        count += 1
        loss.backward()
        optimizer.step()
        if (i + 1) % 10 == 0:
            # print(f"当前梯度：{optimizer}")
            print(f"训练批次:[{i + 1}/{train_batch_len}] loss: {train_loss / count}")
    return train_loss / count

def valid():
    model.eval()
    val_loss = 0
    count = 0
    with torch.no_grad():
        for images, labels in val_dl:
            images, labels = images.to(device), labels.to(device)
            y = model(images)
            loss = loss_fn(y, labels)
            val_loss += loss.item()
            count += 1
    return val_loss / count


for epoch in range(EPOCH):
    print(f"当前lr:{lr_scheduler.get_last_lr()}")
    train_loss = train()
    val_loss = valid()
    print(f"EPOCH:{epoch+1}/{EPOCH},Train loss:{train_loss},Validation loss:{val_loss}")
    lr_scheduler.step()

torch.save(model.state_dict(), './weights/MobileNetV3.pth')
print("模型保存成功！")
total_seconds = time.perf_counter() - t
minutes = int(total_seconds // 60)
seconds = total_seconds % 60
f"整个模型训练共花费{minutes}分{seconds:.2f}秒"

print("模型评价")
print("--"*30)

try:
    # model.load_state_dict(torch.load('./weights/ResNet18.pth', map_location=device, weights_only=True))
    model.load_state_dict(torch.load('./weights/MobileNetV3.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()

model.eval()
correct = 0
count = len(test_ds)
# 分类种数
C = 12

# 使用一个张量保存所有分类的混淆矩阵
TP = torch.zeros(C,device=device)
FP = torch.zeros(C,device=device)
TN = torch.zeros(C,device=device)
FN = torch.zeros(C,device=device)
P = 0
with torch.no_grad():
    for img, label in test_dl:
        img, label = img.to(device), label.to(device)
        y = model(img)
        max_idx = y.softmax(-1).argmax(-1)
        correct += torch.count_nonzero(max_idx == label).item()


        for i in range(C):
            # 寻找正例
            # mask 对应位置代表实际应该是正例的位置
            mask = label == i
            # 判断AI预测结果和实际结果一不一样
            tmp = max_idx[mask] == i
            # 计算真正例
            _TP = torch.count_nonzero(tmp)
            # 计算假正例，用总共的正例 - 真正例
            _FP = torch.count_nonzero(mask) - _TP
            # 寻找负例
            mask = label != i
            # 计算真负例
            _TN = torch.count_nonzero(max_idx[mask] != i)
            # 计算假负例，用总共的负例 - 真负例
            _FN = torch.count_nonzero(mask) - _TN

            # 统计结果
            TP[i] += _TP
            FP[i] += _FP
            TN[i] += _TN
            FN[i] += _FN
# 计算准确率
P = correct/count
print(f"准确率：{P*100:.2f}")

# 计算精确率
precision = TP / (TP + FP)

print(f'平均精确率: {precision.mean()*100:.2f}')

# 召回率
recall = TP / (TP + FN)

print(f'平均召回率: {recall.mean()*100:.2f}')

# F1 分数
f1_score = 2 * precision * recall / (precision + recall)

print(f'平均f1分数: {f1_score.mean()*100:.2f}')



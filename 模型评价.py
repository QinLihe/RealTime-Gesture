import torch
import time
from MyDataset import MyDataset
from torchvision.transforms import ToTensor,Compose,Resize,Normalize
from torch.utils.data import random_split, DataLoader
from ResNet18 import ResNet18
from MobileNetV3 import MobileNetV3

BATCH_SIZE = 1
dir_path = './img' # 数据集位置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
label_names = ['0','1','2','3','4','5','6','7','8','9','del','space']


transform = Compose([
    Resize((550,550)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

ds = MyDataset(dir_path,transform=transform)




dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"数据集大小：{len(ds)}")

# model = ResNet18()
model = MobileNetV3()
try:
    model.load_state_dict(torch.load('./weights/MobileNetV3.pth', map_location='cuda' if torch.cuda.is_available() else 'cpu', weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()

model.to(device)
model.eval()

correct = 0
count = len(ds)
# 分类种数
C = 12

# 使用一个张量保存所有分类的混淆矩阵
TP = torch.zeros(C,device=device)
FP = torch.zeros(C,device=device)
TN = torch.zeros(C,device=device)
FN = torch.zeros(C,device=device)
P = 0
with torch.no_grad():
    for img, label in dl:
        img, label = img.to(device), label.to(device)
        y = model(img)
        # print(y)
        max_idx = y.argmax(-1)

        correct += torch.count_nonzero(max_idx == label).item()

        for i in range(C):
            # 寻找正例
            # mask 对应位置代表实际应该是正例的位置
            TP_mask = (label == i) & (max_idx == i)
            # 计算真正例
            _TP = torch.count_nonzero(TP_mask)
            # 计算假正例，
            FP_mask = (label == i) & (max_idx != i)
            _FP = torch.count_nonzero(FP_mask)
            # 寻找真负例(TN)
            TN_mask = (label != i) & (max_idx != i)
            # 计算真负例
            _TN = torch.count_nonzero(TN_mask)

            # 计算假负例
            FN_mask = (label == i) & (max_idx != i)
            _FN = torch.count_nonzero(FN_mask)

            # 统计结果
            TP[i] += _TP
            FP[i] += _FP
            TN[i] += _TN
            FN[i] += _FN
# 计算准确率
P = correct / count
print(f"准确率：{P*100:.2f}%")

# 计算精确率
precision = TP / (TP + FP + 1e-7)

print(f'平均精确率: {precision.mean()*100:.2f}%')

# 召回率
recall = TP / (TP + FN + 1e-7)

print(f'平均召回率: {recall.mean()*100:.2f}%')

# F1 分数
f1_score = 2 * precision * recall / (precision + recall + 1e-7)

print(f'平均f1分数: {f1_score.mean()*100:.2f}%')
# 数据集大小：6000
# 模型加载成功
# 准确率：99.24
# 平均精确率: 98.45%
# 平均召回率: 98.45
# 平均f1分数: 98.45
# 模型加载成功
# 准确率：82.48
# 平均精确率: 99.30
# 平均召回率: 99.24
# 平均f1分数: 99.26

# 模型加载成功
# 准确率：98.08
# 平均精确率: 98.10
# 平均召回率: 98.10
# 平均f1分数: 98.

# loss:0.007977184659817763,Validation loss:0.10415481070154592
# 准确率：96.83
# 平均精确率: 96.58
# 平均召回率: 97.10
# 平均f1分数: 96.78
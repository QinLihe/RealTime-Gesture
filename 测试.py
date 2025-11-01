import torch
import cv2 as cv
from PIL import Image
from ResNet18 import ResNet18
from torchvision.transforms import ToTensor,Compose,Resize,Normalize
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
label_names = ['0','1','2','3','4','5','6','7','8','9','del','space'] # delete(删除) and space（空格）

transform = Compose([
    Resize((550, 550)),
    ToTensor(),
    # Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

model = ResNet18().to(device)

try:
    model.load_state_dict(torch.load('./weights/ResNet18.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()

model.eval()
img = Image.open(r'D:\python\pydata\华清学习\卷积神经网络\新项目\archive\Dataset_1_12\0\0.0bba7620-65e7-11f0-86b5-be2b8da3355f.jpg')
# img = Image.open(r'D:\python\pydata\华清学习\卷积神经网络\新项目\archive\Dataset_1_12\space\space.7a18fe2c-661c-11f0-a106-be2b8da3355f.jpg')
# img = Image.open(r'D:\python\pydata\华清学习\卷积神经网络\新项目\archive\Dataset_1_12\del\del.0a30a8c6-661c-11f0-960d-be2b8da3355f.jpg')
img = Image.open(r'D:\python\pydata\华清学习\卷积神经网络\新项目\img\1.jpg')


img = transform(img).unsqueeze(0)

with torch.no_grad():
    y = model(img)
    print(y.shape)
    idex = y.argmax(dim=1)

    print(label_names[idex])
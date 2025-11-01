from PIL import Image
import torch
import cv2 as cv
import numpy as np
from ResNet18 import ResNet18
from MobileNetV3 import MobileNetV3
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
label_names = ['0','1','2','3','4','5','6','7','8','9','del','space'] # delete(删除) and space（空格）
tranform = Compose([
    Resize((550,550)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

zhrn = 0 # 帧数

# 创建视频捕获器
# 参数有两种写法
# 1. 填文件路径: 加载视频文件
# 2. 填入设备索引: 加载摄像头
# cap = cv.VideoCapture('img/output_video.mp4')
cap = cv.VideoCapture(0)
# model = ResNet18().to(device)
model = MobileNetV3().to(device)


try:
    model.load_state_dict(torch.load('./weights/MobileNetV3.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()
model.eval()
# 判断视频流是否打开成功
if not cap.isOpened():
    raise Exception('摄像头无法打开')

# 获取视频或摄像头的帧率 fps，帧率: 1 秒播放多少张图片
fps = cap.get(cv.CAP_PROP_FPS)
# print(fps)
# 使用背景减除提高识别准确率
# fgbg = cv.createBackgroundSubtractorMOG2(
#     history=100, # 历史帧数，默认500 场景变换 快，调小值。慢，调大值
#     varThreshold=25, # 像素与模型的方差阈值，默认16 值越小对变化越敏感（容易误检），值越大越稳定（可能漏检）。效果不好时可尝试 10-30 之间调整
#     detectShadows=False #  是否检测阴影，默认True 若阴影干扰大，设为False（阴影会被当作前景）
# )

while 1:
    # 读取视频帧
    # ret: 是否读取成功
    # frame: 读取到的帧
    ret, frame = cap.read()
    if not ret:
        print('视频播放结束')
        break

    # 反转画面
    # 第二个参数是一个标志，用于指定如何翻转数组；0 表示绕 x 轴翻转，正值（例如 1）表示绕 y 轴翻转。负值（例如 -1）表示绕两个轴翻转。
    frame = cv.flip(frame, 1)
    # print(frame.shape) #(720, 1280, 3)
    # 调整图片显示大小
    # frame = cv.resize(frame, (600,600), cv.INTER_NEAREST)
    # 添加RIo区域
    x,y,w,h = 100,100,550,550
    cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    roi = frame[y:y+h,x:x+w]
    # fgmask = fgbg.apply(roi)
    # # 将背景设为黑色，只保留前景（手势）
    # # 后处理
    # roi = cv.bitwise_and(roi, roi, mask=fgmask)
    cv.imshow('frame1', roi)

    # 处理感兴趣区域
    if roi.shape[0] > 0:
        roi_rgb = cv.cvtColor(roi, cv.COLOR_BGR2RGB)
        cv.imshow('img1', roi_rgb)
        pil_img = Image.fromarray(roi_rgb)
        with torch.no_grad():
            torsor_frame = tranform(pil_img).unsqueeze(0)
            # 查看图片
            # img = torsor_frame.squeeze(0)
            # numpy_img = img.cpu().numpy().transpose(1, 2, 0)
            # numpy_img = numpy_img * 0.5 + 0.5
            # numpy_img = (numpy_img * 255).astype(np.uint8)
            # opencv_img = cv.cvtColor(numpy_img, cv.COLOR_RGB2BGR)
            # cv.imshow('img2', opencv_img)

            torsor_frame = torsor_frame.to(device)

            # print(torsor_frame.shape)
            y = model(torsor_frame)
            y = y.softmax(-1)
            conf_value,max_idex = y.max(dim=1) # conf_value 预测值概率，置信度
            out = label_names[int(max_idex.item())]
            conf_value = conf_value.item()
            if conf_value > 0.7:
                cv.putText(frame, f'cross: {out},conf_value:{conf_value}', (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                # print(out)
            else:
                continue
    # print(frame.shape)
    # 显示视频帧
    cv.imshow('video', frame)

    # waitKey 的单位是 毫秒
    key = cv.waitKey(int(1000 / fps))
    # ESC: 27
    # Enter: 13
    if key == 27 or key == ord('q'):
        print('退出播放')
        break
    if key == ord('s'):
        cv.imwrite('./img/1.jpg', roi)
        print("已经保存！")

# 释放视频捕获器
cap.release()
# 关闭所有窗口
cv.destroyAllWindows()

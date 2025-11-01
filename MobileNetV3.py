import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation
from torchsummary import summary


# 序列激发
class SqueezeAndExcite(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 自适应平均池化（序列）
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 1x1 的卷积就是全连接
        # norm_layer 设置为 None，则去掉了归一化层
        self.fc1 = Conv2dNormActivation(in_channels, in_channels // 4, 1, activation_layer=nn.ReLU6, norm_layer=None)
        self.fc2 = Conv2dNormActivation(in_channels // 4, in_channels, 1, activation_layer=nn.Hardsigmoid,
                                        norm_layer=None)

    def forward(self, x):
        # 恒等映射，保存输入数据用于后续的乘法
        identity = x
        # 序列过程，缩小图片变成一维数据
        x = self.avg_pool(x)
        # 求通道权重
        x = self.fc1(x)
        # weights 通道权重
        weights = self.fc2(x)
        # 乘法
        y = identity * weights
        return y


# 倒置残差
class Bottleneck(nn.Module):
    # exp_size: 扩展卷积输出通道
    # out: 输出通道
    # SE: 是否使用序列激发
    # NL: 非线性激活函数
    # kernel_size: 深度卷积的卷积核大小
    # s: 下采样的步长
    def __init__(self, in_channels, kernel_size, exp_size, out, SE, NL, s):
        super().__init__()
        # 扩展卷积
        self.exp_conv = Conv2dNormActivation(in_channels, exp_size, 1, activation_layer=NL, stride=s)
        # 深度卷积
        self.depthwise = Conv2dNormActivation(exp_size, exp_size, kernel_size, groups=exp_size, activation_layer=NL)
        # 逐点卷积
        self.pointwise = Conv2dNormActivation(exp_size, out, 1, activation_layer=nn.Identity)
        # 序列激发模块
        self.se = SqueezeAndExcite(exp_size) if SE else nn.Identity()
        self.is_res = in_channels == out and s == 1

    def forward(self, x):
        # 恒等映射
        identity = x
        # 扩展卷积
        x = self.exp_conv(x)
        # 深度卷积
        x = self.depthwise(x)
        # 序列激发模块
        x = self.se(x)
        # 逐点卷积
        x = self.pointwise(x)
        # 残差
        if self.is_res:
            x = x + identity
        # 线性激活，什么都不做
        return x


class MobileNetV3(nn.Module):
    def __init__(self, C=12):
        super().__init__()
        self.c1 = Conv2dNormActivation(3, 16, 3, stride=2, activation_layer=nn.Hardswish)
        self.bneck2 = Bottleneck(16, 3, 16, 16, True, nn.ReLU6, 2)
        self.bneck3 = Bottleneck(16, 3, 72, 24, False, nn.ReLU6, 2)
        self.bneck4 = Bottleneck(24, 3, 88, 24, False, nn.ReLU6, 1)
        self.bneck5 = Bottleneck(24, 5, 96, 40, True, nn.Hardswish, 2)
        self.bneck6 = Bottleneck(40, 5, 240, 40, True, nn.Hardswish, 1)
        self.bneck7 = Bottleneck(40, 5, 240, 40, True, nn.Hardswish, 1)
        self.bneck8 = Bottleneck(40, 5, 120, 48, True, nn.Hardswish, 1)
        self.bneck9 = Bottleneck(48, 5, 144, 48, True, nn.Hardswish, 1)
        self.bneck10 = Bottleneck(48, 5, 288, 96, True, nn.Hardswish, 2)
        self.bneck11 = Bottleneck(96, 5, 576, 96, True, nn.Hardswish, 1)
        self.bneck12 = Bottleneck(96, 5, 576, 96, True, nn.Hardswish, 1)
        self.c13 = nn.Sequential(
            Conv2dNormActivation(96, 576, 1, activation_layer=nn.Hardswish),
            SqueezeAndExcite(576)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 最后的全连接不使用批量归一化
        self.fc14 = Conv2dNormActivation(576, 1024, 1, activation_layer=nn.Hardswish, norm_layer=None)
        self.fc15 = Conv2dNormActivation(1024, C, 1, activation_layer=None, norm_layer=None)

    def forward(self, x):
        x = self.c1(x)
        x = self.bneck2(x)
        x = self.bneck3(x)
        x = self.bneck4(x)
        x = self.bneck5(x)
        x = self.bneck6(x)
        x = self.bneck7(x)
        x = self.bneck8(x)
        x = self.bneck9(x)
        x = self.bneck10(x)
        x = self.bneck11(x)
        x = self.bneck12(x)
        x = self.c13(x)
        x = self.avg_pool(x)
        x = self.fc14(x)
        x = self.fc15(x)
        y = torch.flatten(x, start_dim=1)
        return y


if __name__ == '__main__':
    import torch

    x = torch.rand(5, 3, 550, 550)
    model = MobileNetV3()
    y = model(x)
    print(y.shape)
    summary(model, input_size=(3, 550,550))

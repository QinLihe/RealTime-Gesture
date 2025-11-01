from torch import nn
from torchsummary import summary


# 基本卷积
class ConvNormActivation(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,stride=1,padding=0,activation=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU() if activation else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        y = self.relu(x)
        return y

# 基础残差
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = ConvNormActivation(in_channels, out_channels, 3, padding=1, stride=stride)
        self.conv2 = ConvNormActivation(out_channels, out_channels, 3, padding=1, activation=False)
        self .down_sample_conv = ConvNormActivation(in_channels, out_channels, 3,
                                                    padding=1,stride = stride, activation=False) \
            if in_channels != out_channels else nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.conv2(x)
        identity = self.down_sample_conv(identity)
        x = x + identity
        y = self.relu(x)
        return y

# 瓶颈残差块
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = ConvNormActivation(in_channels, out_channels // 4, 1, stride=stride)
        self.conv2 = ConvNormActivation(out_channels // 4, out_channels // 4, 3, padding=1)
        self.conv3 = ConvNormActivation(out_channels // 4, out_channels , 1,activation=False)
        self.down_sample_conv = ConvNormActivation(in_channels, out_channels, 3,padding=1,stride=stride, activation=False) \
            if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        identity = self.down_sample_conv(identity)
        x = x + identity
        y = self.relu(x)
        return y

class ResNet18(nn.Module):
    def __init__(self,block=BasicBlock,out_channels_list=[64,128,256,512],num_layer_list=[2,2,2,2],C=12):
        super().__init__()
        self.conv1 = ConvNormActivation(3, 64, 7, padding=3,stride=2)
        self.maxpool = nn.MaxPool2d(3, stride=2,padding=1)
        out_channels = [64] + out_channels_list
        self.convs = nn.ModuleList([
            nn.Sequential(
                *[block(out_channels[i] if j == 0 else out_channels[i + 1], out_channels[i + 1],
                        stride=1 if i == 0 else (2 if j == 0 else 1)) for j in range(num_layer_list[i])]
            )
            for i in range(len(out_channels_list))
        ])
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(out_channels_list[-1],C),
            nn.LogSoftmax(-1)
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        for conv in self.convs:
            x = conv(x)
        x = self.avgpool(x)
        y = self.classifier(x)
        return y

if __name__ == "__main__":
    resnet18 = ResNet18()
    summary(resnet18,(3,550,550))
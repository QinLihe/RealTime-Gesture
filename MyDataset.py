import os
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split
from torchvision.transforms import ToTensor,Compose,Resize


class MyDataset(Dataset):
    def __init__(self,dir_path = './archive/Dataset_1_12',transform=None):# dir_path 文件路径， transform:设置图片转换张量
        super().__init__()
        label_names = ['0','1','2','3','4','5','6','7','8','9','del','space'] # 标签类别
        self.labels = []
        self.images = []
        self.transform = transform
        for entry in os.scandir(dir_path): # 循环文件夹
            if entry.is_dir:
                for i in os.scandir(entry.path):
                    if i.is_file():
                        img_path = os.path.join(f'{dir_path}/{entry.name}/{i.name}')
                        self.images.append(img_path)
                        self.labels.append(torch.tensor(label_names.index(entry.name)))
            else:
                continue


    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        img = Image.open(img_path)
        if self.transform:
            img = self.transform(img)
        return  img, label

if __name__ == '__main__':
    dataset = MyDataset()
    # img torch.Size([3, 550, 550])
    dl = [dataset[i] for i in range(10,20)]
    img, label = dataset[0]
    print(len(dataset))
    print(len(dl))
    print(img)
    print(label)
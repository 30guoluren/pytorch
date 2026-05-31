import torch
import torchvision
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10("./../transform/data", train=False, transform=torchvision.transforms.ToTensor(), download=False)

dataloader = DataLoader(dataset, batch_size=64)


class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 3, stride=1, padding=0)
    

    def forward(self, x):
        x = self.conv1(x)
        return x
    
myModule = MyModule()
# print(myModule)

writer = SummaryWriter("logs")
step = 0
for data in dataloader:
    imgs, targets = data
    output = myModule(imgs)
    print(imgs.shape)
    print("***********")
    print(output.shape)
    # torch.Size([64, 3, 32, 32])
    writer.add_images("imput", imgs, step)
    # torch.Size([64, 6, 32, 32]) , 6 个channel 显示的时候会报错，不知到怎么显示
    output = torch.reshape(output, (-1, 3, 30, 30))
    writer.add_images("output", output, step)
    step = step + 1

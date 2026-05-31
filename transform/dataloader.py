import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset_transform = transforms.Compose([transforms.ToTensor()])

test_data = torchvision.datasets.CIFAR10(root="./data", train=False, transform=dataset_transform, download=False)

# batch_size 将数据打包在一起
test_loader = DataLoader(test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=False)

# 测试集中第一张图片
img, target = test_data[0]
print(img.shape)
print(target)


writer = SummaryWriter("dataloaderLogs")
for epoch in range(2):
    step = 0
    for data in test_loader:
        imgs, targets = data
        # print(imgs.shape)
        # print(targets)
        writer.add_images("Epoch:{}".format(epoch), imgs, step)
        step = step + 1

writer.close()
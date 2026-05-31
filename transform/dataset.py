import torchvision
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

dataset_transform = transforms.Compose([transforms.ToTensor()])

train_set = torchvision.datasets.CIFAR10(root="./data", train=True, transform=dataset_transform, download=False)
test_set = torchvision.datasets.CIFAR10(root="./data", train=False, transform=dataset_transform, download=False)

# print(test_set[0])

# print(test_set.classes)

# img, target = test_set[0]
# print(img)
# print(target)
# print(test_set.classes[target])
# img.show()

# print(test_set[0])

writer = SummaryWriter("datasetLogs")
for i in range(10):
    img, taeget = test_set[i]
    writer.add_image("test_set", img, i)

writer.close()
from torchvision import transforms
from PIL import Image
import cv2
from torch.utils.tensorboard import SummaryWriter

# tensor 
# transforms.ToTensor  1. 使用，2.为什么需要tensor数据类型

img_path = "./../data/hymenoptera_data/train/ants/0013035.jpg"
img = Image.open(img_path)

print(img)

# 1.使用
convert_tensor = transforms.ToTensor()
tensor_img = convert_tensor(img)

print(tensor_img.shape)

cv2_img = cv2.imread(img_path)

tensor_cv2 = convert_tensor(cv2_img)

writer = SummaryWriter("logs")
writer.add_image("cv2_numpy", tensor_cv2, dataformats="CHW")



print(tensor_cv2.shape)


# Normalize 使用
# 公式
# input[channel] = (imput[channel] - mean[channel]) / std[channel]
print(tensor_img[0][0][0])
trans_norm = transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
img_norm = trans_norm(tensor_img)
print(img_norm[0][0][0])

writer.add_image("norm image", img_norm)


# Resize
print(img.size)
trans_resize = transforms.Resize((512,512))
img_resize = trans_resize(img) # PIL
print(img_resize)


img_resize = convert_tensor(img_resize) # tensor
writer.add_image("Resize", img_resize)

# Compose -resize
trans_resize_2 = transforms.Resize(512)
trans_compose = transforms.Compose([trans_resize_2, convert_tensor])
img_resize_2 = trans_compose(img)
writer.add_image("img_resize_2", img_resize_2, 1)


# RandomCrop
trans_random = transforms.RandomCrop((200,300))
trans_compose_2 = transforms.Compose([trans_random, convert_tensor])
for i in range(10):
    img_crop = trans_compose_2(img)
    writer.add_image("RandomCrop", img_crop, i)


writer.close()


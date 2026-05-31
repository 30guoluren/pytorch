import torch.nn as nn
import torch.nn.functional as F
import torch

class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()

    def forward(self, input):
        output = input + 1
        return output

myModule = MyModule()
x = torch.tensor(1.0)

# 父类nn.Module已经封装好了 call 函数，会自动进行调用 forward 函数
output = myModule(x)
print(output)
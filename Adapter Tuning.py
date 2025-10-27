import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

class Adapter(nn.Module):
    def __init__(self, dim, bottleneck_dim=64):
        super().__init__()
        self.down_project = nn.Linear(dim, bottleneck_dim)
        self.up_project = nn.Linear(bottleneck_dim, dim)
        self.act = nn.ReLU()

    def forward(self, x):
        residual = x
        x = self.down_project(x)
        x = self.act(x)
        x = self.up_project(x)
        return x + residual


class ResNetWithAdapter(nn.Module):
    def __init__(self, resnet, bottleneck_dim=64):
        super().__init__()
        self.resnet = resnet
        self.adapter_modules = nn.ModuleList()

        # 对每一层添加适配器
        for layer in resnet.layer1:
            self.adapter_modules.append(Adapter(layer.conv1.out_channels, bottleneck_dim=bottleneck_dim))
        for layer in resnet.layer2:
            self.adapter_modules.append(Adapter(layer.conv1.out_channels, bottleneck_dim=bottleneck_dim))
        for layer in resnet.layer3:
            self.adapter_modules.append(Adapter(layer.conv1.out_channels, bottleneck_dim=bottleneck_dim))
        for layer in resnet.layer4:
            self.adapter_modules.append(Adapter(layer.conv1.out_channels, bottleneck_dim=bottleneck_dim))

    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        # 对每一层的输出应用适配器调整
        adapter_idx = 0
        for layer in self.resnet.layer1:
            x = layer(x)
            x = self.adapter_modules[adapter_idx](x)
            adapter_idx += 1

        for layer in self.resnet.layer2:
            x = layer(x)
            x = self.adapter_modules[adapter_idx](x)
            adapter_idx += 1

        for layer in self.resnet.layer3:
            x = layer(x)
            x = self.adapter_modules[adapter_idx](x)
            adapter_idx += 1

        for layer in self.resnet.layer4:
            x = layer(x)
            x = self.adapter_modules[adapter_idx](x)
            adapter_idx += 1

        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.resnet.fc(x)

        return x


# 创建预训练的ResNet50模型
resnet = resnet50(pretrained=True)

# 创建带有适配器的ResNet模型
model_with_adapter = ResNetWithAdapter(resnet, bottleneck_dim=64)

# 假设我们有一些输入数据
input_data = torch.randn(32, 3, 224, 224)  # (batch_size, channels, height, width)

# 假设我们有一些标签
labels = torch.randn(32, 1000)  # 与输出形状相同（假设是1000类分类任务）

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_with_adapter.parameters(), lr=1e-4)

# 前向传播
output = model_with_adapter(input_data)

# 计算损失
loss = criterion(output, labels)

# 反向传播和优化
optimizer.zero_grad()
loss.backward()
optimizer.step()

print(f"Loss: {loss.item()}")

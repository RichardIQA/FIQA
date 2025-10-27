import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRA(nn.Module):
    def __init__(self, dim, r=4, alpha=1.0):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.A = nn.Parameter(torch.randn(dim, r) * r**-0.5)
        self.B = nn.Parameter(torch.randn(r, dim) * r**-0.5)
        self.E = nn.Parameter(torch.zeros(dim, r))
        self.F = nn.Parameter(torch.zeros(r, dim))

    def forward(self, x):
        # 原始输出加上LoRA调整后的输出
        return x + self.alpha * (self.B @ self.A @ x + self.F @ (self.A @ x + self.E))

# 示例使用
dim = 768  # 假设输入的维度为768
x = torch.randn(10, 32, dim)  # (seq_len, batch_size, dim)
lora_module = LoRA(dim, r=4, alpha=1.0)
output = lora_module(x)

print(output.shape)


class TransformerWithLoRA(nn.Module):
    def __init__(self, transformer, r=4, alpha=1.0):
        super().__init__()
        self.transformer = transformer
        self.r = r
        self.alpha = alpha

        # 假设我们只对Transformer的某些层进行LoRA微调
        self.lora_modules = nn.ModuleList()
        for i, layer in enumerate(self.transformer.encoder.layers):
            if i in [0, 2]:  # 假设我们只对第0层和第2层进行LoRA微调
                self.lora_modules.append(LoRA(layer.self_attn.embed_dim, r=r, alpha=alpha))
            else:
                self.lora_modules.append(nn.Identity())

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        output = self.transformer.encoder(src, src_mask, src_key_padding_mask)

        # 对每一层的输出应用LoRA调整
        for i, layer in enumerate(self.transformer.encoder.layers):
            output = layer(output, src_mask, src_key_padding_mask)
            output = self.lora_modules[i](output)

        return output

# 假设我们有一个预训练的Transformer模型
from transformers import BertModel, BertConfig

config = BertConfig()
transformer = BertModel(config)

# 创建带有LoRA的Transformer模型
model_with_lora = TransformerWithLoRA(transformer, r=4, alpha=1.0)

# 假设我们有一些输入数据
src = torch.randn(10, 32, 768)  # (seq_len, batch_size, embed_dim)
output = model_with_lora(src)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_with_lora.parameters(), lr=1e-4)

# 定义标签
labels = torch.randn(10, 32, 768)  # 与输出形状相同

# 计算损失
loss = criterion(output, labels)

# 反向传播和优化
optimizer.zero_grad()
loss.backward()
optimizer.step()

print(f"Loss: {loss.item()}")

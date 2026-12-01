from __future__ import print_function
from __future__ import division

import torch

from model import UWnet
from ptflops import get_model_complexity_info

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = UWnet(num_layers = 3).to(device)

flops, params = get_model_complexity_info(model, (3,256,256), as_strings=True, print_per_layer_stat=True)
print('LDF-Net: {:<30}  {:<8}'.format('Computational complexity: ', flops))
print('LDF-Net: {:<30}  {:<8}'.format('Number of parameters: ', params))
pytorch_total_params = sum(p.numel() for p in model.parameters())
trainable_pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('Total - ', pytorch_total_params)
print('Trainable - ',trainable_pytorch_total_params)

try:
    from pytorch_model_summary import summary
    # 输入形状为 [B, 3, H, W]；原来的 (64,3,3,3) 空间尺寸太小，池化/上采样后尺寸对不上会报错
    print(summary(UWnet(num_layers = 3), torch.zeros((1,3,256,256)), show_input=False, show_hierarchical=False))
except ImportError:
    print('pytorch_model_summary 未安装，跳过逐层摘要')

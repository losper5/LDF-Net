import torch.nn as nn
from torchvision import models

from VGG_loss import VGG_loss, get_device


def load_vgg19_bn():
    # torchvision >= 0.13 使用 weights 参数，旧的 pretrained=True 在新版本中已弃用/移除
    try:
        return models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1)
    except AttributeError:
        return models.vgg19_bn(pretrained=True)


class combinedloss(nn.Module):
    def __init__(self, config):
        super(combinedloss, self).__init__()
        vgg = load_vgg19_bn()
        print("VGG model is loaded")
        self.vggloss = VGG_loss(vgg, config)
        self.vggloss.eval()
        for param in self.vggloss.parameters():
            param.requires_grad = False
        device = get_device(config)
        self.mseloss = nn.MSELoss().to(device)
        self.l1loss = nn.L1Loss().to(device)

    def train(self, mode=True):
        # VGG 中有 BatchNorm，作为损失网络时始终保持 eval 模式
        super().train(mode)
        self.vggloss.eval()
        return self

    def forward(self, out, label):
        inp_vgg = self.vggloss(out)
        label_vgg = self.vggloss(label)
        mse_loss = self.mseloss(out, label)
        vgg_loss = self.l1loss(inp_vgg, label_vgg)
        total_loss = mse_loss + vgg_loss
        return total_loss, mse_loss, vgg_loss

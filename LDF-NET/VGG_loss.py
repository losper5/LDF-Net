import torch.nn as nn


def get_device(config):
    # 同时兼容 argparse.Namespace（属性访问）和 wandb.config / dict（下标访问）
    if isinstance(config, dict):
        return config['device']
    return getattr(config, 'device')


class VGG_loss(nn.Module):
    def __init__(self, model, config):
        super(VGG_loss, self).__init__()
        self.features = nn.Sequential(*list(model.children())[0][:-3]).to(get_device(config))

    def forward(self, x):
        return self.features(x)

import torch


def rgb_to_lab(rgb):
    """
    可求导的 sRGB -> CIELAB 转换（D65 白点）。
    输入:  [B, 3, H, W]，sRGB，取值范围 [0, 1]
    输出:  [B, 3, H, W]，通道依次为 L/100（约 [0, 1]）、a/128、b/128（约 [-1, 1]）
    """
    rgb = rgb.clamp(0.0, 1.0)

    # 1) sRGB 反 gamma -> 线性 RGB
    linear = torch.where(rgb > 0.04045,
                         ((rgb + 0.055) / 1.055) ** 2.4,
                         rgb / 12.92)
    r, g, b = linear[:, 0:1], linear[:, 1:2], linear[:, 2:3]

    # 2) 线性 RGB -> XYZ，并按 D65 白点归一化
    x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
    y = (0.212671 * r + 0.715160 * g + 0.072169 * b)
    z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754

    # 3) XYZ -> Lab
    def f(t):
        # clamp 保证 t**(1/3) 在 0 附近梯度有限（torch.where 两个分支都会参与反传）
        return torch.where(t > 0.008856,
                           t.clamp(min=0.008856) ** (1.0 / 3.0),
                           7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)

    return torch.cat([L / 100.0, a / 128.0, b / 128.0], dim=1)

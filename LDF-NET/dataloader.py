import os
import torch
from PIL import Image

IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')


def is_image_file(fname):
    return fname.lower().endswith(IMG_EXTENSIONS)


def get_image_list(raw_image_path, clear_image_path, is_train):
    image_list = []
    # 用 os.path.join 拼路径：原来用字符串直接拼接，路径末尾不带 "/" 时会找不到文件
    raw_files = sorted(f for f in os.listdir(raw_image_path)
                       if is_image_file(f) and os.path.isfile(os.path.join(raw_image_path, f)))
    for image_file in raw_files:
        raw_image = os.path.join(raw_image_path, image_file)
        if is_train:
            clear_image = os.path.join(clear_image_path, image_file)
            if not os.path.isfile(clear_image):
                print(f"[Warning] 找不到对应的 GT 图像 {clear_image}，跳过")
                continue
            image_list.append([raw_image, clear_image, image_file])
        else:
            image_list.append([raw_image, None, image_file])
    if not image_list:
        raise RuntimeError(f"在 {raw_image_path} 中没有找到可用的图像")
    return image_list


class UWNetDataSet(torch.utils.data.Dataset):
    def __init__(self, raw_image_path, clear_image_path, transform, is_train=False):
        self.raw_image_path = raw_image_path
        self.clear_image_path = clear_image_path
        self.is_train = is_train
        self.image_list = get_image_list(self.raw_image_path, self.clear_image_path, is_train)
        self.transform = transform

    def __getitem__(self, index):
        raw_image, clear_image, image_name = self.image_list[index]
        # 统一转成 RGB，避免灰度 / RGBA 图像导致通道数不是 3
        raw_image = Image.open(raw_image).convert('RGB')
        if self.is_train:
            clear_image = Image.open(clear_image).convert('RGB')
            return self.transform(raw_image), self.transform(clear_image), image_name
        return self.transform(raw_image), "_", image_name

    def __len__(self):
        return len(self.image_list)

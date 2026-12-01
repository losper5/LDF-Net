# LDF-Net
LDF-Net is a CIELAB dual-branch network using adaptive fusion and attention-enhanced dilated convolutions to improve underwater image detail and color.

@INPROCEEDINGS{11183190,
  author={Chen, Zhuoxin and Zhang, Yuhan},
  booktitle={2025 5th International Conference on Artificial Intelligence, Big Data and Algorithms (CAIBDA)}, 
  title={Ldf-Net: Dual-Fusion Network Underwater Image Enhancement Based on Lab Color Space}, 
  year={2025},
  volume={},
  number={},
  pages={693-699},
  keywords={Measurement;Water;Image coding;Image color analysis;Scattering;Real-time systems;Image restoration;Model compression;Image enhancement;Water resources;Underwater image restoration;image enhancement;CIELAB Color Space;Dual-Branch Fusion;Multi-Scale Features},
  doi={10.1109/CAIBDA65784.2025.11183190}}

## 使用方法

```bash
cd LDF-NET
pip install -r requirements.txt

# 训练（默认使用 wandb；没有安装或不想用时加 --no_wandb）
python training.py --input_images_path ./data/EUVP/ --label_images_path ./data/GTr/ \
    --test_images_path ./data/EUVP/ --GTr_test_images_path ./data/GTr/ \
    --output_images_path ./data/output/ --no_wandb

# 测试
python test.py --snapshot_path ./Ablation/model_epoch_240.ckpt \
    --test_images_path ./data/EUVP/ --output_images_path ./data/output/epoch240 \
    --calculate_metrics --label_images_path ./data/GTr/
```

注意：`--output_images_path` 在训练验证时会被清空，不要指向数据集目录。

模型输入为 RGB 图像，网络内部先转换到 CIELAB（L 分支处理亮度，AB 分支处理颜色），输出为 RGB。若要加载此前用 RGB 直接输入训练的旧权重，在 `training.py` / `test.py` 中加 `--no_lab`。

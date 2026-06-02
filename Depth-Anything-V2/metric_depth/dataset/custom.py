import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from dataset.transform import Resize, NormalizeImage, PrepareForNet, Crop


class CustomDepthDataset(Dataset):
    """
    自定义深度估计数据集。

    数据列表格式（txt 文件，每行空格分隔）：
        /abs/path/to/image.jpg /abs/path/to/depth.png

    深度图支持格式：
        - PNG 16-bit（毫米）：depth_scale=1000.0
        - PNG 16-bit KITTI 风格：depth_scale=256.0
        - 已是米制 float：depth_scale=1.0
    """

    def __init__(self, filelist_path, mode, size=(518, 518),
                 depth_scale=1000.0, max_depth=10.0):
        """
        Args:
            filelist_path: 数据列表 txt 路径
            mode:          'train' 或 'val'
            size:          网络输入尺寸 (width, height)
            depth_scale:   深度图像素值 -> 米 的缩放系数
            max_depth:     场景最大深度（米），用于过滤噪声
        """
        self.mode = mode
        self.size = size
        self.depth_scale = depth_scale
        self.max_depth = max_depth

        with open(filelist_path, 'r') as f:
            self.filelist = [line.strip() for line in f if line.strip()]

        net_w, net_h = size
        self.transform = Compose([
            Resize(
                width=net_w,
                height=net_h,
                resize_target=(mode == 'train'),
                keep_aspect_ratio=True,
                ensure_multiple_of=14,          # DINOv2 patch size = 14
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ] + ([Crop(size[0])] if mode == 'train' else []))

    def __getitem__(self, idx):
        parts = self.filelist[idx].split(' ')
        img_path, depth_path = parts[0], parts[1]

        # 读取 RGB
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        # 读取深度图（支持 PNG 8/16bit，EXR，TIFF 等）
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"无法读取深度图: {depth_path}")
        depth = depth.astype(np.float32) / self.depth_scale  # 转换为米

        # 应用变换
        sample = self.transform({'image': image, 'depth': depth})

        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])

        # 有效掩码：非 NaN、大于0、不超过最大深度
        sample['valid_mask'] = (
            (torch.isnan(sample['depth']) == 0) &
            (sample['depth'] > 0) &
            (sample['depth'] <= self.max_depth)
        )
        sample['depth'][~sample['valid_mask']] = 0

        sample['image_path'] = img_path
        return sample

    def __len__(self):
        return len(self.filelist)

"""
生成自定义数据集的训练/验证列表文件
用法：
    python prepare_dataset.py \
        --image-dir /data/my_dataset/rgb \
        --depth-dir /data/my_dataset/depth \
        --output-dir /data/my_dataset \
        --image-ext .jpg \
        --depth-ext .png \
        --val-ratio 0.1
"""
import argparse
import os
import random


def parse_args():
    parser = argparse.ArgumentParser(description='生成数据集列表文件')
    parser.add_argument('--image-dir', required=True, help='RGB 图像目录')
    parser.add_argument('--depth-dir', required=True, help='深度图目录')
    parser.add_argument('--output-dir', required=True, help='输出 txt 文件的目录')
    parser.add_argument('--image-ext', default='.jpg',
                        help='图像文件扩展名（如 .jpg .png）')
    parser.add_argument('--depth-ext', default='.png',
                        help='深度图文件扩展名（如 .png .tif .exr）')
    parser.add_argument('--val-ratio', default=0.1, type=float,
                        help='验证集比例（默认 10%%）')
    parser.add_argument('--seed', default=42, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    image_dir = os.path.abspath(args.image_dir)
    depth_dir = os.path.abspath(args.depth_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    pairs = []
    missing = 0

    for fname in sorted(os.listdir(image_dir)):
        if not fname.lower().endswith(args.image_ext.lower()):
            continue
        stem = os.path.splitext(fname)[0]
        img_path   = os.path.join(image_dir, fname)
        depth_path = os.path.join(depth_dir, stem + args.depth_ext)

        if os.path.exists(depth_path):
            pairs.append(f'{img_path} {depth_path}')
        else:
            missing += 1

    if not pairs:
        print(f'[错误] 未找到任何匹配的图像-深度图对，请检查目录和扩展名设置')
        return

    random.shuffle(pairs)
    split = max(1, int(len(pairs) * (1 - args.val_ratio)))

    train_path = os.path.join(args.output_dir, 'train.txt')
    val_path   = os.path.join(args.output_dir, 'val.txt')

    with open(train_path, 'w') as f:
        f.write('\n'.join(pairs[:split]) + '\n')
    with open(val_path, 'w') as f:
        f.write('\n'.join(pairs[split:]) + '\n')

    print(f'数据集列表生成完成:')
    print(f'  训练集: {split} 对  -> {train_path}')
    print(f'  验证集: {len(pairs)-split} 对  -> {val_path}')
    if missing > 0:
        print(f'  [警告] 有 {missing} 张图像未找到对应深度图，已跳过')


if __name__ == '__main__':
    main()

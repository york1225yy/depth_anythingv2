"""
导出 Depth Anything V2 metric 模型为 ONNX 格式
用法：
    cd metric_depth
    python export_onnx.py --encoder vits --checkpoint checkpoints/latest.pth \
                          --max-depth 10.0 --input-size 518 --output model.onnx
"""
import argparse
import sys
import torch

sys.path.insert(0, '.')
from depth_anything_v2.dpt import DepthAnythingV2

MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def parse_args():
    parser = argparse.ArgumentParser(description='Export DA-V2 to ONNX')
    parser.add_argument('--encoder', default='vits',
                        choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--checkpoint', required=True, help='训练好的 .pth 文件路径')
    parser.add_argument('--max-depth', default=10.0, type=float)
    parser.add_argument('--input-size', default=518, type=int,
                        help='输入边长（正方形）。建议 Jetson 使用 256 或 384')
    parser.add_argument('--output', default='depth_anything_v2.onnx')
    parser.add_argument('--dynamic', action='store_true',
                        help='启用动态输入尺寸（用于可变分辨率推理）')
    return parser.parse_args()


def main():
    args = parse_args()

    # 构建模型
    model = DepthAnythingV2(**{**MODEL_CONFIGS[args.encoder],
                               'max_depth': args.max_depth})

    # 加载权重（兼容 DDP 保存格式）
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('model', ckpt)
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, args.input_size, args.input_size)

    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            'image': {0: 'batch', 2: 'height', 3: 'width'},
            'depth': {0: 'batch', 2: 'height', 3: 'width'},
        }

    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=['image'],
        output_names=['depth'],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    print(f'ONNX 已导出至: {args.output}')
    print(f'输入形状: [1, 3, {args.input_size}, {args.input_size}]')
    print()
    print('下一步（在 Jetson Orin Nano 上执行）:')
    print(f'  trtexec --onnx={args.output} --saveEngine=depth.trt --fp16 --workspace=2048')


if __name__ == '__main__':
    main()

"""
Depth Anything V2 - 视频深度估计（CPU 版本）

适用场景：无 GPU 或 GPU 资源不足时，在 CPU 上运行深度估计推理。
推荐配置：使用 vits 小模型 + 较低的 input_size（256/384），以保证可接受的速度。

使用示例：
    python test_video_cpu.py --video-path demo.mp4 --outdir output_cpu
    python test_video_cpu.py --video-path demo.mp4 --outdir output_cpu --encoder vits --input-size 384
"""

import argparse
import time
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch

# 确保可以导入 depth_anything_v2 模块（需在 Depth-Anything-V2 目录内运行，或将其加入 sys.path）
REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Depth-Anything-V2")
if os.path.isdir(REPO_DIR):
    sys.path.insert(0, REPO_DIR)

from depth_anything_v2.dpt import DepthAnythingV2


# ─────────────────────────────────────────────────────────────────────────────
# 模型配置（四种规格）
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def load_model(encoder: str, checkpoint_dir: str) -> DepthAnythingV2:
    """在 CPU 上加载 Depth Anything V2 模型。"""
    ckpt_path = os.path.join(checkpoint_dir, f"depth_anything_v2_{encoder}.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"找不到模型文件: {ckpt_path}\n"
            f"请先从 HuggingFace 下载对应权重并放到 {checkpoint_dir}/ 目录下。\n"
            f"下载地址（{encoder}）:\n"
            f"  https://huggingface.co/depth-anything/Depth-Anything-V2-{encoder[3:].capitalize()}"
            f"/resolve/main/depth_anything_v2_{encoder}.pth"
        )

    print(f"[CPU] 加载模型: {ckpt_path}")
    model = DepthAnythingV2(**MODEL_CONFIGS[encoder])
    # map_location='cpu' 强制在 CPU 上加载
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to("cpu").eval()
    print("[CPU] 模型加载完成，运行设备: CPU")
    return model


def process_video_cpu(
    video_path: str,
    outdir: str,
    encoder: str = "vits",
    input_size: int = 384,
    checkpoint_dir: str = "checkpoints",
    pred_only: bool = False,
    grayscale: bool = False,
    max_frames: int = 0,
) -> None:
    """
    使用 CPU 对视频进行深度估计并输出结果视频。

    参数：
        video_path    : 输入视频文件路径
        outdir        : 输出目录
        encoder       : 模型规格（建议 CPU 用 'vits'）
        input_size    : 模型推理输入尺寸（建议 CPU 用 256 或 384）
        checkpoint_dir: 模型权重存放目录
        pred_only     : True 时仅输出深度视频，False 时输出左右对比视频
        grayscale     : True 时输出灰度深度图
        max_frames    : 最大处理帧数（0 表示处理全部帧，调试时可设置小值如 100）
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    # 加载模型
    model = load_model(encoder, checkpoint_dir)

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate   = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[CPU] 视频信息: {frame_width}x{frame_height} @ {frame_rate:.1f}fps，共 {total_frames} 帧")
    if max_frames > 0:
        print(f"[CPU] 限制最大处理帧数: {max_frames}")

    # 准备输出
    os.makedirs(outdir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(outdir, f"{video_name}_depth_cpu.mp4")

    margin_width  = 50
    output_width  = frame_width if pred_only else frame_width * 2 + margin_width
    fourcc        = cv2.VideoWriter_fourcc(*"mp4v")
    out           = cv2.VideoWriter(output_path, fourcc, frame_rate, (output_width, frame_height))

    cmap = matplotlib.colormaps.get_cmap("Spectral_r")

    # ── 逐帧推理 ──────────────────────────────────────────────────────────────
    frame_idx     = 0
    total_time    = 0.0

    print(f"[CPU] 开始处理，输出到: {output_path}")
    print("[CPU] 注意：CPU 推理较慢，建议使用 vits 模型 + input_size=384 以提高速度")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames > 0 and frame_idx >= max_frames:
            break

        t0 = time.perf_counter()

        # 深度推理（CPU）
        with torch.no_grad():
            depth = model.infer_image(frame, input_size)

        elapsed = time.perf_counter() - t0
        total_time += elapsed
        frame_idx  += 1

        # 归一化到 [0, 255]
        depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_uint8 = (depth_norm * 255.0).astype(np.uint8)

        # 着色
        if grayscale:
            depth_colored = np.repeat(depth_uint8[..., np.newaxis], 3, axis=-1)
        else:
            depth_colored = (cmap(depth_uint8)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

        # 写入输出帧
        if pred_only:
            out.write(depth_colored)
        else:
            divider = np.ones((frame_height, margin_width, 3), dtype=np.uint8) * 255
            combined = cv2.hconcat([frame, divider, depth_colored])
            out.write(combined)

        # 打印进度
        if frame_idx % 10 == 0 or frame_idx == 1:
            avg_fps = frame_idx / total_time
            remain  = (total_frames - frame_idx) / avg_fps if avg_fps > 0 else 0
            print(
                f"\r[CPU] 已处理 {frame_idx}/{total_frames} 帧 | "
                f"本帧耗时 {elapsed*1000:.0f}ms | 平均 {avg_fps:.2f} fps | "
                f"预计剩余 {remain:.0f}s",
                end="", flush=True
            )

    cap.release()
    out.release()

    avg_fps = frame_idx / total_time if total_time > 0 else 0
    print(f"\n[CPU] 处理完成！共 {frame_idx} 帧，平均速度 {avg_fps:.2f} fps")
    print(f"[CPU] 输出文件: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Depth Anything V2 视频深度估计 - CPU 版本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--video-path", type=str, required=True,
        help="输入视频文件路径（支持 .mp4 / .avi / .mov 等）"
    )
    parser.add_argument(
        "--outdir", type=str, default="./output_cpu",
        help="输出目录"
    )
    parser.add_argument(
        "--encoder", type=str, default="vits",
        choices=["vits", "vitb", "vitl", "vitg"],
        help="模型规格（CPU 推荐使用 vits）"
    )
    parser.add_argument(
        "--input-size", type=int, default=384,
        help="推理输入尺寸（CPU 推荐 256 或 384）"
    )
    parser.add_argument(
        "--checkpoint-dir", type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "Depth-Anything-V2", "checkpoints"
        ),
        help="模型权重目录"
    )
    parser.add_argument(
        "--pred-only", action="store_true",
        help="仅输出深度视频（不含原始画面对比）"
    )
    parser.add_argument(
        "--grayscale", action="store_true",
        help="输出灰度深度图（不使用彩色映射）"
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="最大处理帧数（0 表示处理全部，调试时可设小值如 50）"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("  Depth Anything V2 - 视频深度估计（CPU 版本）")
    print("=" * 60)
    print(f"  视频路径 : {args.video_path}")
    print(f"  模型规格 : {args.encoder}")
    print(f"  输入尺寸 : {args.input_size}")
    print(f"  输出目录 : {args.outdir}")
    print(f"  仅深度图 : {args.pred_only}")
    print(f"  灰度模式 : {args.grayscale}")
    print("=" * 60)

    process_video_cpu(
        video_path     = args.video_path,
        outdir         = args.outdir,
        encoder        = args.encoder,
        input_size     = args.input_size,
        checkpoint_dir = args.checkpoint_dir,
        pred_only      = args.pred_only,
        grayscale      = args.grayscale,
        max_frames     = args.max_frames,
    )

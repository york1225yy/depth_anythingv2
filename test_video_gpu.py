"""
Depth Anything V2 - 视频深度估计（GPU 版本）

适用场景：拥有 CUDA GPU（NVIDIA）或 Apple Silicon MPS 时，利用硬件加速大幅提升推理速度。
推荐配置：使用 vitl 大模型 + input_size=518，时序一致性更好，精度更高。

使用示例：
    python test_video_gpu.py --video-path demo.mp4 --outdir output_gpu
    python test_video_gpu.py --video-path demo.mp4 --outdir output_gpu --encoder vitl --input-size 518
    python test_video_gpu.py --video-path demo.mp4 --outdir output_gpu --half  # FP16 加速（显存不足时使用）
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


def detect_device() -> str:
    """自动检测最优加速设备。优先 CUDA > MPS > CPU 兜底。"""
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"[GPU] 检测到 CUDA 设备: {gpu_name}（显存 {vram_gb:.1f} GB）")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("[GPU] 检测到 Apple MPS（Apple Silicon GPU）")
    else:
        device = "cpu"
        print("[GPU] 未检测到 GPU，将回退到 CPU 推理（速度较慢）")
    return device


def load_model(encoder: str, checkpoint_dir: str, device: str, use_half: bool) -> DepthAnythingV2:
    """在指定设备上加载 Depth Anything V2 模型。"""
    ckpt_path = os.path.join(checkpoint_dir, f"depth_anything_v2_{encoder}.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"找不到模型文件: {ckpt_path}\n"
            f"请先从 HuggingFace 下载对应权重并放到 {checkpoint_dir}/ 目录下。\n"
            f"下载地址（{encoder}）:\n"
            f"  https://huggingface.co/depth-anything/Depth-Anything-V2-{encoder[3:].capitalize()}"
            f"/resolve/main/depth_anything_v2_{encoder}.pth"
        )

    print(f"[GPU] 加载模型: {ckpt_path}  ->  设备: {device}")
    model = DepthAnythingV2(**MODEL_CONFIGS[encoder])
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device)

    # FP16 半精度加速（CUDA 设备专属，MPS/CPU 不支持）
    if use_half and device == "cuda":
        model = model.half()
        print("[GPU] 已启用 FP16 半精度推理（减少显存占用，速度更快）")
    else:
        if use_half and device != "cuda":
            print("[GPU] 警告：FP16 仅在 CUDA 设备上有效，已自动忽略 --half 参数")

    model.eval()
    print(f"[GPU] 模型加载完成，运行设备: {device.upper()}")
    return model


def process_video_gpu(
    video_path: str,
    outdir: str,
    encoder: str = "vitl",
    input_size: int = 518,
    checkpoint_dir: str = "checkpoints",
    pred_only: bool = False,
    grayscale: bool = False,
    max_frames: int = 0,
    use_half: bool = False,
    batch_size: int = 1,
) -> None:
    """
    使用 GPU 对视频进行深度估计并输出结果视频。

    参数：
        video_path    : 输入视频文件路径
        outdir        : 输出目录
        encoder       : 模型规格（GPU 推荐 'vitl' 或 'vitb'）
        input_size    : 模型推理输入尺寸（GPU 推荐 518 或更高）
        checkpoint_dir: 模型权重存放目录
        pred_only     : True 时仅输出深度视频，False 时输出左右对比视频
        grayscale     : True 时输出灰度深度图
        max_frames    : 最大处理帧数（0 表示处理全部帧）
        use_half      : 使用 FP16 半精度（仅 CUDA，显存不足时开启）
        batch_size    : 批处理帧数（当前版本保持 1，可扩展）
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    # 检测设备并加载模型
    device = detect_device()
    model  = load_model(encoder, checkpoint_dir, device, use_half)

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate   = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[GPU] 视频信息: {frame_width}x{frame_height} @ {frame_rate:.1f}fps，共 {total_frames} 帧")
    if max_frames > 0:
        print(f"[GPU] 限制最大处理帧数: {max_frames}")

    # 准备输出
    os.makedirs(outdir, exist_ok=True)
    video_name  = os.path.splitext(os.path.basename(video_path))[0]
    suffix      = f"_depth_gpu_{device}"
    output_path = os.path.join(outdir, f"{video_name}{suffix}.mp4")

    margin_width  = 50
    output_width  = frame_width if pred_only else frame_width * 2 + margin_width
    fourcc        = cv2.VideoWriter_fourcc(*"mp4v")
    out           = cv2.VideoWriter(output_path, fourcc, frame_rate, (output_width, frame_height))

    cmap = matplotlib.colormaps.get_cmap("Spectral_r")

    # ── 逐帧推理 ──────────────────────────────────────────────────────────────
    frame_idx  = 0
    total_time = 0.0

    # 预热（CUDA 首次执行有初始化开销）
    if device == "cuda":
        print("[GPU] 正在预热 CUDA 推理...")
        dummy = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        with torch.no_grad():
            _ = model.infer_image(dummy, input_size)
        torch.cuda.synchronize()
        print("[GPU] 预热完成")

    print(f"[GPU] 开始处理，输出到: {output_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames > 0 and frame_idx >= max_frames:
            break

        # GPU 同步计时
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            depth = model.infer_image(frame, input_size)

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed     = time.perf_counter() - t0
        total_time += elapsed
        frame_idx  += 1

        # 归一化到 [0, 255]
        depth_norm  = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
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
            divider  = np.ones((frame_height, margin_width, 3), dtype=np.uint8) * 255
            combined = cv2.hconcat([frame, divider, depth_colored])
            out.write(combined)

        # 打印进度（每 30 帧打印一次，或首帧）
        if frame_idx % 30 == 0 or frame_idx == 1:
            avg_fps = frame_idx / total_time
            remain  = (total_frames - frame_idx) / avg_fps if avg_fps > 0 else 0

            # CUDA 显存使用情况
            vram_info = ""
            if device == "cuda":
                used  = torch.cuda.memory_allocated() / 1024 ** 2
                total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
                vram_info = f" | 显存 {used:.0f}/{total:.0f}MB"

            print(
                f"\r[GPU] 已处理 {frame_idx}/{total_frames} 帧 | "
                f"本帧耗时 {elapsed*1000:.1f}ms | 平均 {avg_fps:.2f} fps | "
                f"预计剩余 {remain:.0f}s{vram_info}",
                end="", flush=True
            )

    cap.release()
    out.release()

    avg_fps = frame_idx / total_time if total_time > 0 else 0
    print(f"\n[GPU] 处理完成！共 {frame_idx} 帧，平均速度 {avg_fps:.2f} fps")
    print(f"[GPU] 输出文件: {output_path}")

    # 显示 GPU 显存峰值
    if device == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"[GPU] 峰值显存使用: {peak_mb:.0f} MB")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Depth Anything V2 视频深度估计 - GPU 版本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--video-path", type=str, required=True,
        help="输入视频文件路径（支持 .mp4 / .avi / .mov 等）"
    )
    parser.add_argument(
        "--outdir", type=str, default="./output_gpu",
        help="输出目录"
    )
    parser.add_argument(
        "--encoder", type=str, default="vitl",
        choices=["vits", "vitb", "vitl", "vitg"],
        help="模型规格（GPU 推荐使用 vitl）"
    )
    parser.add_argument(
        "--input-size", type=int, default=518,
        help="推理输入尺寸（GPU 推荐 518 或更高，如 768/1024）"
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
        help="最大处理帧数（0 表示全部，调试时可设 50）"
    )
    parser.add_argument(
        "--half", action="store_true",
        help="启用 FP16 半精度（仅 CUDA，显存不足时使用）"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("  Depth Anything V2 - 视频深度估计（GPU 版本）")
    print("=" * 60)
    print(f"  视频路径 : {args.video_path}")
    print(f"  模型规格 : {args.encoder}")
    print(f"  输入尺寸 : {args.input_size}")
    print(f"  输出目录 : {args.outdir}")
    print(f"  仅深度图 : {args.pred_only}")
    print(f"  灰度模式 : {args.grayscale}")
    print(f"  FP16加速 : {args.half}")
    print("=" * 60)

    process_video_gpu(
        video_path     = args.video_path,
        outdir         = args.outdir,
        encoder        = args.encoder,
        input_size     = args.input_size,
        checkpoint_dir = args.checkpoint_dir,
        pred_only      = args.pred_only,
        grayscale      = args.grayscale,
        max_frames     = args.max_frames,
        use_half       = args.half,
    )

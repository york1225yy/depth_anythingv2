"""
Depth Anything V2 - 绝对深度（Metric Depth）视频估计 - CPU 版本

与相对深度的核心区别：输出单位为【米】，深度值具有真实物理含义。
模型分两种：
  - hypersim：室内场景（max_depth=20 米，在 Hypersim 合成数据集上微调）
  - vkitti  ：室外场景（max_depth=80 米，在 Virtual KITTI 2 数据集上微调）

模型权重下载（放到 Depth-Anything-V2/metric_depth/checkpoints/ 目录）：
  室内 Small : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth
  室内 Base  : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Base/resolve/main/depth_anything_v2_metric_hypersim_vitb.pth
  室内 Large : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large/resolve/main/depth_anything_v2_metric_hypersim_vitl.pth
  室外 Small : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth
  室外 Base  : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Base/resolve/main/depth_anything_v2_metric_vkitti_vitb.pth
  室外 Large : https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/resolve/main/depth_anything_v2_metric_vkitti_vitl.pth

使用示例：
    # 室内视频（CPU，Small 模型，速度最快）
    python test_metric_video_cpu.py --video-path indoor.mp4 --dataset hypersim --encoder vits

    # 室外视频（CPU，Base 模型）
    python test_metric_video_cpu.py --video-path outdoor.mp4 --dataset vkitti --encoder vitb

    # 只处理前 60 帧（调试用）
    python test_metric_video_cpu.py --video-path demo.mp4 --dataset hypersim --max-frames 60
"""

import argparse
import os
import sys
import time

import cv2
import matplotlib
import numpy as np
import torch

# ── 路径配置：metric_depth 有自己独立的 depth_anything_v2 子模块 ────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_DIR   = os.path.join(BASE_DIR, "Depth-Anything-V2")
METRIC_DIR = os.path.join(REPO_DIR, "metric_depth")

for p in [REPO_DIR, METRIC_DIR]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# 常量
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

DATASET_CFG = {
    "hypersim": {"max_depth": 20,  "scene": "室内"},
    "vkitti":   {"max_depth": 80,  "scene": "室外"},
}


# ─────────────────────────────────────────────────────────────────────────────
# 辅助：在帧上叠加深度信息
# ─────────────────────────────────────────────────────────────────────────────
def draw_depth_overlay(frame: np.ndarray, depth_m: np.ndarray, sample_points: list) -> np.ndarray:
    """
    在原始帧上叠加采样点的真实距离标注（米）。

    参数：
        frame         : BGR 图像
        depth_m       : 与 frame 同分辨率的深度图（单位：米）
        sample_points : [(x_ratio, y_ratio, label), ...]，坐标为 [0,1] 比例
    返回：
        叠加了距离标注的 BGR 图像副本
    """
    h, w = frame.shape[:2]
    vis = frame.copy()
    for (xr, yr, label) in sample_points:
        x = int(xr * w)
        y = int(yr * h)
        # 取 5x5 邻域均值，减少噪声
        x0, x1 = max(0, x - 2), min(w, x + 3)
        y0, y1 = max(0, y - 2), min(h, y + 3)
        d = float(depth_m[y0:y1, x0:x1].mean())

        # 绘制圆点 + 文字
        cv2.circle(vis, (x, y), 6, (0, 255, 0), -1)
        cv2.circle(vis, (x, y), 6, (0, 0, 0),   1)
        text = f"{label}: {d:.2f}m"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        tx = min(x + 10, w - tw - 5)
        ty = max(y - 10, th + 5)
        cv2.rectangle(vis, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (0, 0, 0), -1)
        cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def draw_colorbar(depth_colored: np.ndarray, min_m: float, max_m: float,
                  dataset: str, bar_width: int = 30) -> np.ndarray:
    """在深度图右侧附加纵向色条，并标注最小/最大深度（米）。"""
    h = depth_colored.shape[0]
    cmap = matplotlib.colormaps.get_cmap("Spectral")

    # 生成色条（从下=近 到 上=远）
    bar = np.linspace(0, 1, h)[::-1]
    bar_rgb = (cmap(bar)[:, :3] * 255).astype(np.uint8)              # (H, 3)
    bar_img = np.tile(bar_rgb[:, np.newaxis, :], (1, bar_width, 1))  # (H, bar_width, 3)
    bar_img = np.ascontiguousarray(bar_img[:, :, ::-1])               # RGB -> BGR，保证内存连续

    # 标注数值
    cv2.putText(bar_img, f"{max_m:.0f}m", (2, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar_img, f"{min_m:.0f}m", (2, h - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    scene = "室内" if dataset == "hypersim" else "室外"
    cv2.putText(bar_img, scene, (2, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)

    return np.hstack([depth_colored, bar_img])


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────
def load_model_cpu(encoder: str, dataset: str, checkpoint_dir: str) -> DepthAnythingV2:
    """强制在 CPU 上加载 Metric Depth 模型。"""
    max_depth = DATASET_CFG[dataset]["max_depth"]
    ckpt_name = f"depth_anything_v2_metric_{dataset}_{encoder}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)

    if not os.path.isfile(ckpt_path):
        encoder_name = encoder[3:].capitalize()  # vits -> S, vitb -> B, vitl -> L
        dataset_name = "Hypersim" if dataset == "hypersim" else "VKITTI"
        raise FileNotFoundError(
            f"找不到模型文件: {ckpt_path}\n"
            f"请下载 Metric {encoder_name} {DATASET_CFG[dataset]['scene']}模型权重：\n"
            f"  https://huggingface.co/depth-anything/"
            f"Depth-Anything-V2-Metric-{dataset_name}-{encoder_name}/"
            f"resolve/main/{ckpt_name}"
        )

    cfg = {**MODEL_CONFIGS[encoder], "max_depth": max_depth}
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model = model.to("cpu").eval()
    print(f"[CPU] 模型加载完成：{ckpt_name}  max_depth={max_depth}m  设备=CPU")
    return model, max_depth


def process_metric_video_cpu(
    video_path: str,
    outdir: str,
    encoder: str,
    dataset: str,
    input_size: int,
    checkpoint_dir: str,
    pred_only: bool,
    show_overlay: bool,
    show_colorbar: bool,
    save_depth_npy: bool,
    max_frames: int,
) -> None:

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    model, max_depth = load_model_cpu(encoder, dataset, checkpoint_dir)
    cmap = matplotlib.colormaps.get_cmap("Spectral")

    cap = cv2.VideoCapture(video_path)
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate   = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[CPU] 视频: {frame_width}x{frame_height} @ {frame_rate:.1f}fps，共 {total_frames} 帧")

    os.makedirs(outdir, exist_ok=True)
    npy_dir = os.path.join(outdir, "depth_npy_cpu")
    if save_depth_npy:
        os.makedirs(npy_dir, exist_ok=True)

    video_name  = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(outdir, f"{video_name}_metric_{dataset}_{encoder}_cpu.mp4")

    margin     = 50
    bar_width  = 35 if show_colorbar else 0
    depth_w    = frame_width + bar_width           # 深度图宽度（含色条）
    out_width  = frame_width if pred_only else frame_width + margin + depth_w
    fourcc     = cv2.VideoWriter_fourcc(*"mp4v")
    writer     = cv2.VideoWriter(output_path, fourcc, frame_rate, (out_width, frame_height))

    # 采样点（画面比例坐标），用于叠加距离标注
    SAMPLE_POINTS = [
        (0.5,  0.5,  "中心"),
        (0.25, 0.5,  "左"),
        (0.75, 0.5,  "右"),
        (0.5,  0.25, "上"),
        (0.5,  0.75, "下"),
    ]

    frame_idx  = 0
    total_time = 0.0
    depth_min_global = float("inf")
    depth_max_global = 0.0

    print(f"[CPU] 开始处理（绝对深度，{DATASET_CFG[dataset]['scene']}模式）-> {output_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames > 0 and frame_idx >= max_frames:
            break

        t0 = time.perf_counter()
        with torch.no_grad():
            depth_m = model.infer_image(frame, input_size)  # 单位：米
        elapsed     = time.perf_counter() - t0
        total_time += elapsed
        frame_idx  += 1

        # 统计全局深度范围
        depth_min_global = min(depth_min_global, float(depth_m.min()))
        depth_max_global = max(depth_max_global, float(depth_m.max()))

        # 保存 .npy 原始深度（米）
        if save_depth_npy:
            np.save(os.path.join(npy_dir, f"frame_{frame_idx:06d}.npy"), depth_m)

        # 归一化用于可视化（注意：max_depth 为该模型量程上限）
        depth_vis = np.clip(depth_m / max_depth, 0.0, 1.0)
        depth_uint8 = (depth_vis * 255).astype(np.uint8)
        depth_colored = (cmap(depth_uint8)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

        # 附加色条
        if show_colorbar:
            depth_colored = draw_colorbar(depth_colored, 0.0, max_depth, dataset, bar_width)

        if pred_only:
            writer.write(depth_colored[:, :frame_width])
        else:
            # 原始帧叠加采样点距离标注
            disp_frame = draw_depth_overlay(frame, depth_m, SAMPLE_POINTS) if show_overlay else frame
            divider    = np.ones((frame_height, margin, 3), dtype=np.uint8) * 255
            combined   = cv2.hconcat([disp_frame, divider, depth_colored])
            writer.write(combined)

        if frame_idx % 10 == 0 or frame_idx == 1:
            avg_fps = frame_idx / total_time
            remain  = (total_frames - frame_idx) / avg_fps if avg_fps > 0 else 0
            print(
                f"\r[CPU] {frame_idx}/{total_frames} 帧 | "
                f"{elapsed*1000:.0f}ms/帧 | 均速 {avg_fps:.2f}fps | "
                f"深度范围 {depth_m.min():.2f}~{depth_m.max():.2f}m | "
                f"剩余 {remain:.0f}s",
                end="", flush=True,
            )

    cap.release()
    writer.release()

    avg_fps = frame_idx / total_time if total_time > 0 else 0
    print(f"\n[CPU] 完成！{frame_idx} 帧，均速 {avg_fps:.2f} fps")
    print(f"[CPU] 全局深度范围: {depth_min_global:.2f}m ~ {depth_max_global:.2f}m")
    print(f"[CPU] 输出文件: {output_path}")
    if save_depth_npy:
        print(f"[CPU] 原始深度（.npy）: {npy_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    default_ckpt = os.path.join(METRIC_DIR, "checkpoints")
    parser = argparse.ArgumentParser(
        description="Depth Anything V2 绝对深度视频估计 - CPU 版本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video-path",      type=str, required=True,        help="输入视频路径")
    parser.add_argument("--outdir",          type=str, default="./output_metric_cpu", help="输出目录")
    parser.add_argument("--encoder",         type=str, default="vits",
                        choices=["vits", "vitb", "vitl"],                    help="模型规格（CPU 推荐 vits）")
    parser.add_argument("--dataset",         type=str, default="hypersim",
                        choices=["hypersim", "vkitti"],                      help="室内=hypersim 室外=vkitti")
    parser.add_argument("--input-size",      type=int, default=384,          help="推理输入尺寸（CPU 推荐 256/384）")
    parser.add_argument("--checkpoint-dir",  type=str, default=default_ckpt, help="权重目录")
    parser.add_argument("--pred-only",       action="store_true",            help="仅输出深度视频")
    parser.add_argument("--no-overlay",      action="store_true",            help="不在原图上叠加距离标注")
    parser.add_argument("--no-colorbar",     action="store_true",            help="不显示深度色条")
    parser.add_argument("--save-depth-npy",  action="store_true",            help="同时保存每帧原始深度 .npy（单位：米）")
    parser.add_argument("--max-frames",      type=int, default=0,            help="最大处理帧数（0=全部）")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 65)
    print("  Depth Anything V2 - 绝对深度视频估计（CPU 版本）")
    print("=" * 65)
    print(f"  视频路径  : {args.video_path}")
    print(f"  场景类型  : {args.dataset}（{DATASET_CFG[args.dataset]['scene']}）")
    print(f"  最大深度  : {DATASET_CFG[args.dataset]['max_depth']} 米")
    print(f"  模型规格  : {args.encoder}")
    print(f"  输入尺寸  : {args.input_size}")
    print(f"  输出目录  : {args.outdir}")
    print(f"  距离标注  : {not args.no_overlay}")
    print(f"  深度色条  : {not args.no_colorbar}")
    print(f"  保存 .npy : {args.save_depth_npy}")
    print("=" * 65)

    process_metric_video_cpu(
        video_path     = args.video_path,
        outdir         = args.outdir,
        encoder        = args.encoder,
        dataset        = args.dataset,
        input_size     = args.input_size,
        checkpoint_dir = args.checkpoint_dir,
        pred_only      = args.pred_only,
        show_overlay   = not args.no_overlay,
        show_colorbar  = not args.no_colorbar,
        save_depth_npy = args.save_depth_npy,
        max_frames     = args.max_frames,
    )

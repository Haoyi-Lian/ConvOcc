#!/usr/bin/env python3
"""
visualize_raw_boxes.py未转换坐标系前，但是点云太多其实图像看不出多少变化 
可视化 .pkl 中 **原始坐标** 的 gt_boxes 中心（**不转 ego**）
用于对比 ego frame 范围，看是否需要坐标转换
运行：
    python visualize_raw_boxes.py \
        --pkl data/occ3d-nus/occ_infos_temporal_train.pkl \
        --max_frames 28130
"""

import argparse
import numpy as np
import mmcv
import open3d as o3d


def main(pkl_path, max_frames=28130):
    data = mmcv.load(pkl_path)
    infos = data['infos']

    all_xyz = []
    for idx, info in enumerate(infos[:max_frames]):
        boxes = info.get('gt_boxes', [])
        if len(boxes) == 0:
            continue
        xyz = boxes[:, :3].astype(np.float64)  # 原始坐标
        all_xyz.append(xyz)

    if not all_xyz:
        print("❌ 没有找到任何 box，退出可视化。")
        return

    all_xyz = np.concatenate(all_xyz, axis=0)

    # 原始点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_xyz)

    # 官方 ego frame 范围（绿色线框）
    bbox = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(min_bound=(-40, -40, -1),
                                            max_bound=(40, 40, 5.4))
    )
    bbox.paint_uniform_color([0, 1, 0])

    print(f"📊 共 {len(all_xyz)} 个 **原始坐标** box 中心，准备可视化 …")
    o3d.visualization.draw_geometries(
        [pcd, bbox],
        "Raw Coordinates vs Ego Frame"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化原始坐标 box 中心")
    parser.add_argument("--pkl", required=True, help="输入 pkl 文件路径")
    parser.add_argument("--max_frames", type=int, default=300, help="可视化的帧数")
    args = parser.parse_args()
    main(args.pkl, args.max_frames)

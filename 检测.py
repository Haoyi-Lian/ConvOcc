#!/usr/bin/env python3
"""
verify_coord_alignment.py转换了坐标系为ego frame，并且可视化了，但是只是把文件保存到内存未新保存。
验证 .pkl 与 .npz 中的体素坐标是否严格对齐
运行方式：
    python verify_coord_alignment.py \
        --pkl data/occ3d-nus/occ_infos_temporal_train.pkl \
        --max_samples xxx
"""

# ====== 修改 1：新增依赖 ======
import argparse
import numpy as np
import mmcv
from pathlib import Path
from pyquaternion import Quaternion     # <-- 新增：用于四元数旋转


# ====== 修改 2：新增坐标转换函数 ======
def maybe_lidar_to_ego(boxes, info):
    xyz = np.asarray(boxes, dtype=np.float64)[:, :3]  # 强制只拿 xyz
    """
    如果 info 里给出了 lidar2ego_*，就把 boxes 从 lidar 转到 ego frame。
    否则原样返回（说明已经是 ego）。
    boxes: (N, ≥3)  只使用前 3 列 xyz
    返回: (N, 3)    ego frame xyz
    """
    trans = np.asarray(info.get('lidar2ego_translation', [0, 0, 0]), dtype=np.float64)
    rot   = np.asarray(info.get('lidar2ego_rotation',    [1, 0, 0, 0]), dtype=np.float64)

    # 如果平移/旋转都是“单位”，就不需要转换
    if np.allclose(trans, 0) and np.allclose(rot, [1, 0, 0, 0]):
        return xyz

    #逐个点旋转
    q = Quaternion(rot)
    return np.array([q.rotate(p) + trans for p in xyz])#p_ego = 旋转矩阵 * p_lidar + 平移向量


# ====== 以下函数无改动 ======
def world_to_voxel(x, y, z):
    """将 ego frame 下的坐标转为体素索引"""
    i = int(np.round((x + 40) / 0.4 - 0.5))
    j = int(np.round((y + 40) / 0.4 - 0.5))
    k = int(np.round((z + 1) / 0.4 - 0.5))
    return i, j, k


def main(pkl_path, max_samples=10):
    data = mmcv.load(pkl_path)
    infos = data['infos']

    outside_total = 0
    empty_voxel_total = 0
    ok_total = 0

    for idx, info in enumerate(infos[:max_samples]):
        #删除这行npz_path = info['occ_gt_path']，因为需要绝对路径
        npz_path = Path(pkl_path).parent / info['occ_gt_path']
        if not Path(npz_path).exists():
            print(f"[WARN] Not found: {npz_path}")
            continue

        labels = np.load(npz_path)['semantics']  # (200, 200, 16)

        # ====== 修改 3：用新函数把 gt_boxes 统一转到 ego frame ======
        xyz_ego = maybe_lidar_to_ego(info['gt_boxes'][:, :3], info)  # (N,3)

        print(f"\n=== Sample {idx} | npz: {npz_path} ===")
        # ====== 修改 4：遍历的是转换后的 ego 坐标 ======
        for bidx, (x, y, z) in enumerate(xyz_ego):
            i, j, k = world_to_voxel(x, y, z)
            if 0 <= i < 200 and 0 <= j < 200 and 0 <= k < 16:
                label = labels[i, j, k]
                if label == 0:
                    print(f"[WARN] Empty voxel at gt_box center: box=({x:.2f},{y:.2f},{z:.2f}) → voxel=({i},{j},{k})")
                    empty_voxel_total += 1
                else:
                    print(f"[OK] Box=({x:.2f},{y:.2f},{z:.2f}) → voxel=({i},{j},{k}) label={label}")
                    ok_total += 1
            else:
                print(f"[WARN] Box out of voxel grid: ({x:.2f},{y:.2f},{z:.2f})")
                outside_total += 1

    print(f"\n[SUMMARY] Total Boxes outside voxel grid: {outside_total}")
    print(f"[SUMMARY] Total Empty voxel at gt_box center: {empty_voxel_total}")
    print(f"[SUMMARY] Total OK: {ok_total}")
       
        # ── 可视化：已转 ego 的 box 中心 ──
    import open3d as o3d

    # 收集最多 xxx 帧（防止卡顿）的 ego 坐标
    ego_points = []
    for info in infos[:min(max_samples, 10)]:
        boxes = info.get('gt_boxes', [])
        if len(boxes) == 0:
            continue
        xyz = maybe_lidar_to_ego(boxes[:, :3], info)
        ego_points.append(xyz)

    if not ego_points:
        print("❌ 无可视化点")
        return

    ego_points = np.concatenate(ego_points, axis=0)

    # 点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ego_points)

    # 官方 ego 范围框
    bbox = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(min_bound=(-40, -40, -1),
                                            max_bound=(40, 40, 5.4)))
    bbox.paint_uniform_color([0, 1, 0])

    # 坐标轴
    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10, origin=[0, 0, 0])

    print("📊 准备可视化：转换后 ego frame 点云 …")
    o3d.visualization.draw_geometries([pcd, bbox, coord],
                                      window_name="Ego Frame Check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="Path to occ_infos_temporal_train.pkl")
    parser.add_argument("--max_samples", type=int, default=10, help="Number of samples to check")
    args = parser.parse_args()
    main(args.pkl, args.max_samples)

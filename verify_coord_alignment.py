#!/usr/bin/env python3
"""
verify_coord_alignment.py
1. 全量样本坐标系转换（lidar → ego）  
2. 保存为 *_ego.pkl（不覆盖原文件）  
3. 全量统计（不再二次转换）
运行：
    python verify_coord_alignment.py --root /path/to/data/occ3d-nus
"""

import argparse
import numpy as np
import mmcv
from pathlib import Path
from pyquaternion import Quaternion


def maybe_lidar_to_ego(boxes, info):
    """仅用于第一次转换"""
    xyz = np.asarray(boxes, dtype=np.float64)[:, :3]
    trans = np.asarray(info.get('lidar2ego_translation', [0, 0, 0]), dtype=np.float64)
    rot = np.asarray(info.get('lidar2ego_rotation', [1, 0, 0, 0]), dtype=np.float64)

    if np.allclose(trans, 0) and np.allclose(rot, [1, 0, 0, 0]):
        return xyz
    q = Quaternion(rot)
    return np.array([q.rotate(p) + trans for p in xyz])


def world_to_voxel(x, y, z):
    i = int(np.round((x + 40) / 0.4 - 0.5))
    j = int(np.round((y + 40) / 0.4 - 0.5))
    k = int(np.round((z + 1) / 0.4 - 0.5))
    return i, j, k


def process_one_split(pkl_path):
    """转换一次，统计一次，保存新文件"""
    data = mmcv.load(pkl_path)
    infos = data['infos']

    # ---------- 1️⃣ 仅一次坐标转换 ----------
    for info in infos:
        gt_boxes = info.get('gt_boxes')
        if gt_boxes is None or len(gt_boxes) == 0:
            continue
        xyz_ego = maybe_lidar_to_ego(gt_boxes[:, :3], info)
        info['gt_boxes'][:, :3] = xyz_ego.astype(np.float32)

    # ---------- 2️⃣ 保存为新文件 ----------
    new_path = pkl_path.with_name(pkl_path.stem + '_ego.pkl')
    mmcv.dump(data, new_path)
    print(f"✅ 已保存 {new_path}")

    # ---------- 3️⃣ 全量统计（不再二次转换） ----------
    outside_total = 0
    empty_total = 0
    ok_total = 0
    for info in infos:
        npz_path = Path(new_path).parent / info['occ_gt_path']
        if not npz_path.exists():
            continue
        labels = np.load(npz_path)['semantics']

        gt_boxes = info.get('gt_boxes')
        if gt_boxes is None or len(gt_boxes) == 0:
            continue

        # ❗ 直接使用已转好的 ego 坐标
        xyz = gt_boxes[:, :3]
        for x, y, z in xyz:
            i, j, k = world_to_voxel(x, y, z)
            if 0 <= i < 200 and 0 <= j < 200 and 0 <= k < 16:
                if labels[i, j, k] == 0:
                    empty_total += 1
                else:
                    ok_total += 1
            else:
                outside_total += 1

    print(f"\n[{new_path.name}]")
    print("[SUMMARY] Total Boxes outside voxel grid:", outside_total)
    print("[SUMMARY] Total Empty voxel at gt_box center:", empty_total)
    print("[SUMMARY] Total OK:", ok_total)
    print("-" * 55)


def main(root):
    root = Path(root)
    for split in ("train", "val"):
        pkl_path = root / f"occ_infos_temporal_{split}.pkl"
        if pkl_path.exists():
            process_one_split(pkl_path)
        else:
            print(f"⚠️ 未找到 {pkl_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True,
                        help="数据集根目录，包含 occ_infos_temporal_{train,val}.pkl")
    args = parser.parse_args()
    main(args.root)

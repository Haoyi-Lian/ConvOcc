#!/usr/bin/env python3
"""
分块验证脚本，用于避免显存爆炸
用法：
python tools/test_split.py \
    projects/configs/efficientocc/efficient_occ_r50_24e.py \
    work_dirs/efficient_occ_r50_24e/latest.pth \
    --split 1000 \
    --eval mIoU
"""
#!/usr/bin/env python3
import argparse
import os
import os.path as osp
import sys
import pickle
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmcv.parallel import MMDataParallel
from mmdet3d.apis import single_gpu_test
from projects.mmdet3d_plugin.datasets.builder import build_dataloader

# 动态添加 projects 目录到 sys.path
project_path = osp.abspath(osp.join(osp.dirname(__file__), '../projects'))
sys.path.insert(0, project_path)

# 👇👇 手动触发插件注册
import importlib
importlib.import_module('projects.mmdet3d_plugin')
import projects.mmdet3d_plugin.datasets  # noqa: F401

def parse_args():
    parser = argparse.ArgumentParser(description='Split validation to avoid OOM')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--split', type=int, default=1000, help='frames per split')
    parser.add_argument('--eval', type=str, nargs='+', default=['mIoU'], help='metrics')
    parser.add_argument('--out-dir', default='test_split_results', help='output dir')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    #cfg.data.test.samples_per_gpu = 1

    # 构建数据集
    dataset = build_dataset(cfg.data.test)
    total = len(dataset)
    splits = (total + args.split - 1) // args.split

    os.makedirs(args.out_dir, exist_ok=True)

    # 构建模型
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
    model = MMDataParallel(model, device_ids=[0]).cuda()
    model.eval()

    all_outputs = []
    for i in range(splits):
        start = i * args.split
        end = min((i + 1) * args.split, total)
        print(f'Processing split {i+1}/{splits}: {start}-{end}')

        # 临时修改数据范围
        original_infos = dataset.data_infos
        dataset.data_infos = original_infos[start:end]

        data_loader = build_dataloader(
            dataset,
            samples_per_gpu=1,
            workers_per_gpu=1,
            dist=False,
            shuffle=False,
            nonshuffler_sampler=cfg.data.nonshuffler_sampler,
        )
        
        from tqdm import tqdm
        from torch.cuda.amp import autocast        # 新增

        with torch.no_grad():
            outputs = []
            for data in tqdm(data_loader):
                with autocast():                   # 新增
                    out = model(return_loss=False, rescale=True, **data)
                outputs.extend(out)
                torch.cuda.empty_cache()   # 每帧后强制回收

        all_outputs.extend(outputs)

        # 保存中间结果
        split_path = osp.join(args.out_dir, f'split_{i:03d}.pkl')
        with open(split_path, 'wb') as f:
            pickle.dump(outputs, f)

        # 恢复
        dataset.data_infos = original_infos
        torch.cuda.empty_cache()

    # 合并并评估
    dataset.data_infos = original_infos
    eval_kwargs = cfg.get('evaluation', {}).copy()
    for k in ['interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule', 'begin', 'end']:
        eval_kwargs.pop(k, None)
    eval_kwargs.update(dict(metric=args.eval))
    result = dataset.evaluate_miou(all_outputs, jsonfile_prefix=args.out_dir, **eval_kwargs)
    print(result)

if __name__ == '__main__':
    main()


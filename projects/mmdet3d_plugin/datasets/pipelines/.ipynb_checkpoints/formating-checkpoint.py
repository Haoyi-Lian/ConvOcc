
# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmcv.parallel import DataContainer as DC

from mmdet3d.core.bbox import BaseInstance3DBoxes
from mmdet3d.core.points import BasePoints
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor
from mmdet3d.datasets.pipelines import DefaultFormatBundle3D

@PIPELINES.register_module()
class CustomDefaultFormatBundle3D(DefaultFormatBundle3D):
    """Default formatting bundle.
    It simplifies the pipeline of formatting common fields for voxels,
    including "proposals", "gt_bboxes", "gt_labels", "gt_masks" and
    "gt_semantic_seg".
    These fields are formatted as follows.
    - img: (1)transpose, (2)to tensor, (3)to DataContainer (stack=True)
    - proposals: (1)to tensor, (2)to DataContainer
    - gt_bboxes: (1)to tensor, (2)to DataContainer
    - gt_bboxes_ignore: (1)to tensor, (2)to DataContainer
    - gt_labels: (1)to tensor, (2)to DataContainer
    """

    def __call__(self, results):
        """Call function to transform and format common fields in results.
        Args:
            results (dict): Result dict contains the data to convert.
        Returns:
            dict: The result dict contains the data that is formatted with
                default bundle.
        """
        # Format 3D data
        results = super(CustomDefaultFormatBundle3D, self).__call__(results)
        results['gt_map_masks'] = DC(
            to_tensor(results['gt_map_masks']), stack=True)

        return results

#因为云服务器的问题新加了这段
import torch
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES

# --------------- ToTensorMultiViewImage ---------------
@PIPELINES.register_module()
class ToTensorMultiViewImage:
    def __init__(self, keys, to_float32=False):
        self.keys = keys
        self.to_float32 = to_float32

    def __call__(self, results):
        for k in self.keys:
            if isinstance(results[k], DC):
                imgs = results[k].data[0]          # list[np.ndarray]
            else:
                imgs = results[k]                  # list[np.ndarray]

            # numpy -> tensor，还在 CPU
            outs = [torch.from_numpy(img) if isinstance(img, np.ndarray) else img
                    for img in imgs]
            if self.to_float32:
                outs = [img.float() for img in outs]

            # 关键：重新包回 DC，stack=True 保证 collate 时直接 concat
            results[k] = DC(outs, stack=True, pad_dims=2)
        return results


# --------------- ToFP16 ---------------
@PIPELINES.register_module()
class ToFP16:
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, results):
        for k in self.keys:
            dc = results[k]                      # 一定是 DC
            # dc.data 现在是 list[Tensor]；stack=True 时 dc.data[0] 是 (N,C,H,W)
            outs = [img.half() for img in dc.data]
            # 继续 stack=True，形状不变
            results[k] = DC(outs, stack=True, pad_dims=dc._pad_dims)
        return results
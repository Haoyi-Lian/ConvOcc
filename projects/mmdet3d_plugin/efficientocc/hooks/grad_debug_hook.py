# projects/mmdet3d_plugin/efficientocc/hooks/grad_debug_hook.py
from mmcv.runner import HOOKS, Hook
import torch

@HOOKS.register_module()
class GradDebugHook(Hook):
    def after_train_iter(self, runner):
        model = runner.model
        from torch.nn.utils import clip_grad_norm_

        # 1. 总梯度范数
        total_norm = clip_grad_norm_(model.parameters(), max_norm=1e8)
        runner.logger.info(f'[GradDebug] total_norm={total_norm:.2f}')

        # 2. 打印前 5 个最大梯度
        layer_norms = [(n, p.grad.data.norm(2).item())
                       for n, p in model.named_parameters()
                       if p.grad is not None]
        layer_norms.sort(key=lambda x: x[1], reverse=True)
        for name, gnorm in layer_norms[:5]:
            runner.logger.info(f'[GradDebug] {name}: {gnorm:.2f}')

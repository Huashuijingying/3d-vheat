"""通用 EMA（Exponential Moving Average）wrapper。

与具体模型结构解耦：构造时深拷贝一份模型作为 EMA 副本（eval 模式、无梯度），
训练循环中每个 optimizer step 之后调用 `update(model)` 做一次滑动平均：

    ema = d * ema + (1 - d) * param

浮点/复数张量按上式平均；非浮点张量（如 BatchNorm 的 num_batches_tracked 计数
buffer）无法做数值平均，整体复制。验证时直接用 `ema.module` 前向，或
`copy_to(model)` 把平均权重写回原模型 / `state_dict()` 序列化保存。
"""
import copy
from typing import Dict, Optional

import torch


class ModelEma:
    """保存与 model 同构的一份指数滑动平均权重。

    Args:
        model: 训练中的模型（EMA 副本与其同设备同结构）。
        decay: 衰减系数 d，必须在 (0, 1) 开区间内。

    用法::

        ema = ModelEma(model, decay=0.999)
        for batch in loader:
            loss.backward(); optimizer.step(); optimizer.zero_grad()
            ema.update(model)          # 每个 step 一次
        # 验证: logits = ema.module(x)
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"decay 必须在 (0,1) 开区间内，收到 {decay}")
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.step = 0

    @staticmethod
    def _check_decay(d: float) -> float:
        d = float(d)
        if not 0.0 < d < 1.0:
            raise ValueError(f"decay 必须在 (0,1) 开区间内，收到 {d}")
        return d

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: Optional[float] = None) -> None:
        """用 model 的当前权重做一次 EMA 更新（在每个 optimizer step 后调用）。

        decay 参数允许单次覆盖（如 warmup 阶段用更小的 d 加速追近）。
        """
        d = self.decay if decay is None else self._check_decay(decay)
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            s = src[k]
            if v.dtype.is_floating_point or v.dtype.is_complex:
                v.mul_(d).add_(s.detach(), alpha=1.0 - d)
            else:
                v.copy_(s)
        self.step += 1

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        """把 EMA 权重原地写回 model（例如保存 checkpoint 前或部署前）。"""
        src = self.module.state_dict()
        for k, v in model.state_dict().items():
            v.copy_(src[k])

    def state_dict(self) -> Dict:
        """可序列化快照（decay / step / module 权重）。"""
        return {"decay": self.decay, "step": self.step,
                "module": self.module.state_dict()}

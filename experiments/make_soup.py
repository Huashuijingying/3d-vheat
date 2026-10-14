#!/usr/bin/env python3
"""Model Soup：多个同架构 ckpt 的权重均匀平均（不训练，纯算术）。

用法：
  python experiments/make_soup.py \
      --ckpts a/best_model.pth b/best_model.pth ... \
      --out checkpoints_sonn_soup/best_model.pth

兼容两种 ckpt 格式：裸 state_dict（train_fields_scaled 保存格式）与
{"model": state_dict, "args"/"config": ...}。浮点张量逐元素平均，
整数/布尔张量（如 BN.num_batches_tracked）取第一个成员的值。
"""
import argparse
import copy
import sys

import torch


def load_state(path):
    sd = torch.load(path, map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd and hasattr(sd['model'], 'keys'):
        meta = {k: v for k, v in sd.items() if k != 'model'}
        return sd['model'], meta
    return sd, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    assert len(args.ckpts) >= 2, 'soup 至少需要 2 个成员'
    states = []
    meta_first = {}
    for p in args.ckpts:
        sd, meta = load_state(p)
        if not states:
            meta_first = meta
        states.append(sd)
        print(f'member: {p} ({len(sd)} tensors)', file=sys.stderr)

    keys = states[0].keys()
    for s in states[1:]:
        assert set(s.keys()) == set(keys), '成员 ckpt 键结构不一致，无法 soup'

    n = float(len(states))
    avg = copy.deepcopy(states[0])
    for k in keys:
        t0 = avg[k]
        if torch.is_floating_point(t0):
            acc = t0.clone()
            for s in states[1:]:
                acc = acc + s[k]
            avg[k] = (acc / n).to(t0.dtype)
        else:
            avg[k] = states[0][k]

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(avg, args.out)
    print(f'soup of {len(states)} -> {args.out}', file=sys.stderr)
    if meta_first.get('args'):
        print(f"协议沿用首成员 args: sigma={meta_first['args'].get('sigma')}",
              file=sys.stderr)


if __name__ == '__main__':
    main()

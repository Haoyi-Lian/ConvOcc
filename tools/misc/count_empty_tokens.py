"""检查pkl文件中的空token，结果是：
(mmlab) d3004@D3004-B10:~/haoyilian/Occupancy3D$ python tools/misc/count_empty_tokens.py   # 我们下面新建这个脚本
Empty prev: 700 / 28130 samples
Empty next: 700 / 28130 samples
Empty prev indices: [0, 40, 80, 120, 159, 199, 238, 278, 318, 358, 398, 438, 477, 517, 557, 597, 637, 677, 716, 756]
Empty next indices: [39, 79, 119, 158, 198, 237, 277, 317, 357, 397, 437, 476, 516, 556, 596, 636, 676, 715, 755, 795]
"""

import pickle, os, sys
sys.path.append('.')

pkl_path = 'data/occ3d-nus/pkl/fastocc_infos_temporal_train.pkl'   # 换成你的实际路径
assert os.path.exists(pkl_path)

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

empty_prev, empty_next = 0, 0
empty_prev_idx, empty_next_idx = [], []

for idx, info in enumerate(data['infos']):
    if not info.get('prev', ''):          # prev 为空字符串或 None
        empty_prev += 1
        empty_prev_idx.append(idx)
    if not info.get('next', ''):          # next 为空字符串或 None
        empty_next += 1
        empty_next_idx.append(idx)

print(f'Empty prev: {empty_prev} / {len(data["infos"])} samples')
print(f'Empty next: {empty_next} / {len(data["infos"])} samples')
print('Empty prev indices:', empty_prev_idx[:20])   # 只打前 20 个
print('Empty next indices:', empty_next_idx[:20])

_base_ = [
    '../datasets/custom_nus-3d.py',
    '../_base_/default_runtime.py'
]
#新增----------------------------------------------------------------------------
#custom_imports = dict(
#    imports=['projects.mmdet3d_plugin.efficientocc.hooks.grad_debug_hook'],
#    allow_failed_imports=False)
#--------------------------------------------------------------------------------

plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'

# If point cloud range is changed, the models should also change their point
# cloud range accordingly
point_cloud_range = [-40, -40, -1.0, 40, 40, 5.4]

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

data_config = {
    'src_size': (900, 1600),
    'input_size': (256, 704),#原本是256, 704，训练时是(128, 352)，验证还要调小
    # train-aug
    'resize': (-0.06, 0.11),   #原本(-0.06, 0.11),
    'crop': (-0.05, 0.05),     #原本(-0.05, 0.05),
    'rot': (-5.4, 5.4),        #原本(-5.4, 5.4),
    'flip': True,
    # test-aug
    'test_input_size': (256, 704),#原本是256, 704。现在训练的时候128,352，验证的时候要改
    'test_resize': 0.0,
    'test_rotate': 0.0,
    'test_flip': False,
    # top, right, bottom, left
    'pad': (0, 0, 0, 0),
    'pad_divisor': 32,
    'pad_color': (0, 0, 0),
}

bda_aug_conf = dict(
    rot_lim=(-0., 0.),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)

# For nuScenes we usually do 10-class detection
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

_dim_ = 256

# -*- coding: utf-8 -*-

sequential = False      #验证的时候调成False
n_times = 1   #因为这个是全局变量，所以验证的时候也会调用到，故而验证的时候调成1
#云服务器用四卡：
samples_per_gpu = 1          # 单卡 1 帧
workers_per_gpu = 4          # 读写并行，提速

voxels = [
    [200, 200, 8],  # 4x
    [150, 150, 8],  # 8x
    [100, 100, 8],  # 16x
    #[28,  50,  8],  #新算的
]

voxel_size = [
    [0.4, 0.4, 0.8],  # 4x
    [8 / 15, 8 / 15, 0.8],  # 8x
    [0.8, 0.8, 0.8],  # 16x
    #[1600/50/28, 900/28/28, 0.8],  # 实际步长 ≈ [1.14, 1.15, 0.8]
]

model = dict(
    type='EfficientOCC',
    fpn_fuse=False,
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,#原本为1，我也暂时不知道为什么改成0
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        norm_eval=True,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
        style='pytorch',
        with_cp=False,   # 👈 新增：梯度检查点，省显存
    ),
    neck=dict(
        type='FPN',
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        in_channels=[256, 512, 1024, 2048],
        out_channels=64,
        num_outs=4
        ),
    neck_fuse=dict(in_channels=[256, 192, 128], out_channels=[64, 64, 64]),
    #neck_fuse=dict(in_channels=[64, 64, 64, 64], out_channels=[64, 64, 64, 64]),#把三层变成了四层
    view_transformer=dict(
        type='LSViewTransformer',
        n_voxels=voxels,
        voxel_size=voxel_size,
        linear_sample=True),
    voxel_encoder=dict(
        type='VoxelEncoder',
        in_channels=_dim_,
        out_channels=_dim_,
        num_layers=6,
        stride=1,
        fuse=dict(out_channels=_dim_),#与实际张量不符，所以这个改成了自行判断张量
        #fuse=dict(in_channels=64 * len(voxels) * n_times * 6 * 3, out_channels=_dim_),  # c*voxel_lvl*seq*h*fpn_lvl
        norm_cfg=dict(type='SyncBN', requires_grad=True)),
    seg_head=None,
    bbox_head=dict(
        type='OccHead',
        bev_h=200,
        bev_w=200,
        pillar_h=16,
        num_classes=18,
        in_dims=_dim_,
        out_dim=_dim_,
        use_mask=True,
        loss_occ=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0),
    ),

)

dataset_type = 'InternalNuSceneOcc'
data_root = 'data/occ3d-nus/'
file_client_args = dict(backend='disk')
occ_gt_data_root = 'data/occ3d-nus'

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False),
    dict(type='BEVAug', bda_aug_conf=bda_aug_conf, is_train=True),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config, is_train=True),
    dict(type='LoadOccGTFromFile', data_root=occ_gt_data_root),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='CustomCollect3D', keys=['img', 'voxel_semantics', 'mask_lidar', 'mask_camera'])
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False),
    dict(type='BEVAug', bda_aug_conf=bda_aug_conf, is_train=False),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config, is_train=False),
    dict(type='LoadOccGTFromFile', data_root=occ_gt_data_root),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
    dict(type='CustomCollect3D', keys=['img', 'mask_camera'])#因为mIoU太离谱所以尝试改一下这里
]

data = dict(
    samples_per_gpu=samples_per_gpu,
    workers_per_gpu=samples_per_gpu,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'pkl/fastocc_infos_temporal_train.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,
        sequential=True,
        n_times=n_times,
        train_adj_ids=[1, 3, 5],
        max_interval=10,
        min_interval=0,
        prev_only=True,
        test_adj='prev',
        test_adj_ids=[1, 3, 5],
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'),
    val=dict(type=dataset_type,
             data_root=data_root,
             ann_file=data_root + 'pkl/fastocc_infos_temporal_val.pkl',
             pipeline=test_pipeline,
             classes=class_names,
             modality=input_modality,
             samples_per_gpu=1,
             sequential=True,
             n_times=n_times,
             train_adj_ids=[1, 3, 5],
             max_interval=10,
             min_interval=0,
             test_adj='prev',
             test_adj_ids=[1, 3, 5],
             ),
    test=dict(type=dataset_type,
              data_root=data_root,
              ann_file=data_root + 'pkl/fastocc_infos_temporal_val.pkl',
              pipeline=test_pipeline,
              classes=class_names,
              modality=input_modality,
              sequential=sequential,
              n_times=n_times,
              train_adj_ids=[1, 3, 5],
              max_interval=10,
              min_interval=0,
              test_adj='prev',
              test_adj_ids=[1, 3, 5],
              ),
    shuffler_sampler=dict(type='DistributedGroupSampler'),
    nonshuffler_sampler=dict(type='DistributedSampler')
)

optimizer = dict(
    type='AdamW',
    lr=2e-4,    #原本是2e-4，但是梯度范式太大了
    eps=1e-5,     #新增
    betas=(0.9, 0.999),   #新增
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1, decay_mult=1.0),
            'voxel_encoder.fuse': dict(lr_mult=0.01, decay_mult=1.0),  # 新加
        }),
    weight_decay=0.01)  #原本0.01，一直过拟合稳定训练
#optimizer_config = dict(grad_clip=None)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))  #梯度剪裁，原本35

# ✅ 新增：强制 DDP 使用 static_graph
fp16 = dict(loss_scale='dynamic')
find_unused_parameters = True

# 👇 新增这一行
model_wrapper_cfg = dict(type='MMDistributedDataParallel', static_graph=True)

# learning policy
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=3000,       #原本1000
    warmup_ratio=1e-4,    #原本1e-6
    power=1.0,          #原本1.0，降低衰减速度
    min_lr=1e-6,       #设置最小学习率，防止学习率太小导致训练停滞
    by_epoch=False
)

total_epochs = 24  #因为降低了学习率所以epoch增加，原本是24
#evaluation = dict(start=999, interval=999, pipeline=test_pipeline)#原本是20和1
# ===== 每 epoch 算 mIoU 并保留最佳 =====
evaluation = dict(
    start=23,               # 下一 epoch（23）就开始验
    interval=1,             # 每 epoch 一次
    save_best='mIoU',       # 自动挑最大 mIoU 的 ckpt
    rule='greater',
    pipeline=test_pipeline)

checkpoint_config = dict(
    interval=1,
    max_keep_ckpts=3,       # 只留最好的 3 个
    save_best='mIoU')

runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
#load_from = 'ckpts/cascade_mask_rcnn_r50_fpn_coco-mstrain_3x_20e_nuim_bbox_mAP_0.5400_segm_mAP_0.4300.pth'#找不到这个文件
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ])

checkpoint_config = dict(interval=1, max_keep_ckpts=1)

# fp16 settings, the loss scale is specifically tuned to avoid Nan
fp16 = dict(loss_scale='dynamic')

#新增
find_unused_parameters = True

# custom_hooks = [
#     dict(
#         type='MEGVIIEMAHook',
#         init_updates=10560,
#         priority='NORMAL',
#         interval=2,  # save only at epochs 2,4,6,...
#     ),
# ]

# find_unused_parameters = True

# r50

#新增
# 为自定义模块追加 Kaiming 初始化
# neck / neck_fuse 支持 init_cfg
model['neck'].update(dict(init_cfg=dict(type='Kaiming', layer='Conv2d', distribution='normal')))
model['neck_fuse'].update(dict(init_cfg=dict(type='Kaiming', layer='Conv2d', distribution='normal')))



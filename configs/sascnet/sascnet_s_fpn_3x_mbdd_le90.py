_base_ = '../strip_rcnn/strip_rcnn_s_fpn_3x_MBDD_le90.py'

custom_imports = dict(
    imports=['mmrotate.models.backbones.sascnet'],
    allow_failed_imports=False,
)

model = dict(
    backbone=dict(
        type='SASCNet',
        scale_stages=[3, 4],
        scale_fusion='spatial',
    ),
)

work_dir = './work_dirs/sascnet_mbdd'

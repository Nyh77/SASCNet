# SASCNet

**Spatially Adaptive Strip Context Modeling for Oriented Small Bridge Detection in Optical Satellite Images**

SASCNet (Spatially Adaptive Strip Context Network) is an oriented small bridge detector built on [Strip R-CNN](https://github.com/YXB-NKU/Strip-R-CNN). Small bridges exhibit strong appearance continuity with connecting roads and geometric similarity to surrounding elongated structures. Although surrounding context provides discriminative information for bridge recognition, it may also introduce interference from visually similar backgrounds. SASCNet extends fixed-scale strip aggregation to spatially adaptive multirange strip context modeling to balance local structural information and surrounding context.

## Method

The Spatially Adaptive Strip Context Module (SASC Module) consists of two components:

- **Shared-Path Multirange Strip Context Extraction:** Orthogonal depthwise strip convolutions construct short-, medium-, and long-range contextual representations. Their theoretical receptive fields relative to the module input are 11 × 11, 23 × 23, and 35 × 35, including the common 5 × 5 depthwise convolution. The long-range branch reuses short-range features to reduce additional computational overhead, while the medium-range branch retains the original strip convolutions for pretrained weight reuse.
- **Spatially Competitive Strip Context Selection (SCSCS):** Channel-wise average and max pooling, followed by a 7 × 7 convolution and Softmax normalization across the three contextual ranges, generate location-dependent fusion weights. The normalized weights establish competition among contextual ranges at each spatial location. The fused context is projected by a 1 × 1 convolution and used to modulate the input through element-wise multiplication.

The [SASCNet backbone](mmrotate/models/backbones/sascnet.py) constructs SASCNet Blocks by replacing the original Strip Module with `SASCModule` in stages 3 and 4 of StripNet-S. The first two stages and the remaining detection architecture, including the FPN, rotated RPN, rotated RoIAlign, and Strip Head, follow Strip R-CNN.

## Results

Detection performance on two public bridge detection datasets (%):

| Method | MBDD mAP@50 | MBDD mAP@75 | GLH-Bridge mAP@50 | GLH-Bridge mAP@75 |
| --- | ---: | ---: | ---: | ---: |
| Strip R-CNN | 56.6 | 11.8 | 65.6 | 28.7 |
| SASCNet | **58.4** | **12.2** | **65.6** | **31.3** |

SASCNet improves mAP@75 by 2.6 percentage points on GLH-Bridge and mAP@50 by 1.8 percentage points on MBDD, with minimal additional computational overhead.

| Method | Parameters (M) | FLOPs (G) |
| --- | ---: | ---: |
| Strip R-CNN | 45.06 | 218.70 |
| SASCNet | 45.16 | 218.99 |

The parameter count and FLOPs increase by only 0.22% and 0.13%, respectively.

## Installation

Use Python 3.8 on Linux with a CUDA-enabled PyTorch and matching torchvision installation. This project uses the MMRotate 0.x API.

```bash
conda create -n sascnet python=3.8 -y
conda activate sascnet
# Install a PyTorch and torchvision pair compatible with your GPU and CUDA setup.
python -m pip install openmim
mim install "mmcv-full==1.7.1"
python -m pip install "mmdet==2.28.2"
python -m pip install -e .
```

Run the following commands from the SASCNet repository root.

## Data and weights

Place the prepared datasets under `data/`. Both use one class, `bridge`, with DOTA-style oriented box annotations. Use matching stems for each PNG and its annotation. Each object line is formatted as `x1 y1 x2 y2 x3 y3 x4 y4 bridge difficulty`.

```text
data/
├── GLH-Bridge/
│   ├── train/{images,labelTxt}/
│   ├── val/{images,labelTxt}/
│   └── test/{images,labelTxt}/
└── MBDD/
    ├── train/{images,labelTxt}/
    ├── val/{images,labelTxt}/
    └── test/{images,labelTxt}/
```

Use a 7:2:1 train/validation/test split. For GLH-Bridge, split the source images before preprocessing, downsample each image by a factor of two along both spatial dimensions, then crop into 1024 × 1024 patches and transform the annotations accordingly. Keep patches from the same source image in the same subset and remove patches containing no annotated objects, as in the reported experiments. MBDD uses 1024 × 1024 images.

For training, download the [ImageNet-pretrained StripNet-S weights](https://drive.google.com/uc?export=download&id=1_c2aXANKHl0cIBb370LNIkCyDmQpA3_o) and save them as `pretrained/stripnet_s.pth`. Evaluation and inference require a trained detector checkpoint for the corresponding config. The repository includes the model code and configs.

## Configurations

| Dataset | SASCNet | Strip R-CNN baseline |
| --- | --- | --- |
| GLH-Bridge | [SASCNet config](configs/sascnet/sascnet_s_fpn_3x_glh_le90.py) | [Baseline config](configs/strip_rcnn/strip_rcnn_s_fpn_3x_GLH_le90.py) |
| MBDD | [SASCNet config](configs/sascnet/sascnet_s_fpn_3x_mbdd_le90.py) | [Baseline config](configs/strip_rcnn/strip_rcnn_s_fpn_3x_MBDD_le90.py) |

The bridge configs use AdamW with an initial learning rate of 0.0001, a weight decay of 0.05, and a 36-epoch schedule with eight images per GPU. Each SASCNet config inherits the data, training, and evaluation settings of its paired baseline.

The original Strip R-CNN benchmark configs are also available in [configs/strip_rcnn](configs/strip_rcnn). For those configs, check the dataset paths in the corresponding base config. The original S configs expect `pretrained/stripnet_s.pth.tar`, and the T config expects the [StripNet-T weights](https://drive.google.com/uc?export=download&id=1Le4QoQPMUlFEssq7BFXGmaYfHoMktvju) at `pretrained/stripnet_t.pth.tar`.

## Training and evaluation

```bash
# Train SASCNet on GLH-Bridge
python tools/train.py configs/sascnet/sascnet_s_fpn_3x_glh_le90.py --seed 0

# Train SASCNet on MBDD
python tools/train.py configs/sascnet/sascnet_s_fpn_3x_mbdd_le90.py --seed 0

# Evaluate a GLH-Bridge checkpoint at rotated IoU thresholds 0.50 and 0.75
python tools/test.py configs/sascnet/sascnet_s_fpn_3x_glh_le90.py \
  work_dirs/sascnet_glh/latest.pth \
  --eval mAP --eval-options 'iou_thr=[0.5,0.75]'
```

Use the baseline config from the table to train Strip R-CNN under the same settings. For MBDD evaluation, use its config and the matching checkpoint under `work_dirs/sascnet_mbdd/`.

## Inference and model size

```bash
python demo/image_demo.py /path/to/image.png \
  configs/sascnet/sascnet_s_fpn_3x_glh_le90.py \
  work_dirs/sascnet_glh/latest.pth \
  --device cuda:0 --score-thr 0.30 --out-file prediction.png

python tools/analysis_tools/get_flops.py \
  configs/sascnet/sascnet_s_fpn_3x_glh_le90.py --shape 1024 1024
python tools/analysis_tools/get_flops.py \
  configs/strip_rcnn/strip_rcnn_s_fpn_3x_GLH_le90.py --shape 1024 1024
```

## Acknowledgments and license

The implementation builds on [Strip R-CNN](https://arxiv.org/abs/2501.03775) and [MMRotate](https://github.com/open-mmlab/mmrotate). The [LICENSE](LICENSE) file is retained from the Strip R-CNN source tree. Original source notices are retained in the copied code.

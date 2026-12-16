# Training augmentation references

The extensive GPU path in Flumina adapts algorithms from the following
Apache-2.0 projects. The [Apache License, Version 2.0](licenses/Apache-2.0.txt)
applies to the upstream material.

- [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet/blob/3a1662f86bc873a0ade7d4dc2c28778ad71b89bf/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
  supplies the training transform order, probabilities, parameter ranges and
  anisotropy threshold.
- [MIC-DKFZ/batchgeneratorsv2](https://github.com/MIC-DKFZ/batchgeneratorsv2/tree/617c74a8ea4c6cd3e1de76d17bcb8d23c80749a6/batchgeneratorsv2/transforms)
  supplies the spatial, segmentation, intensity and resolution algorithms.
- [Xiangyu-Research/nnunet-gpu-aug](https://github.com/Xiangyu-Research/nnunet-gpu-aug/blob/e2b5dc21fe5f118be263492bd59869c0fffc007b/nnunet_gpu_aug/augment.py)
  by Mou Xiangyu informed the CUDA prefetch and direct Gaussian convolution design.

nnUNet and batchgeneratorsv2 carry the following copyright notice.

> Copyright [2019] [Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany]

Flumina implements the transforms with native PyTorch CUDA operations and
uses its existing training stream interface. The adaptations retain Flumina's
sample selection, compute the per-sample context from the affine matrix,
support slice-wise GPU transforms and produce Flumina's two target encodings.
The upstream packages are not runtime dependencies.

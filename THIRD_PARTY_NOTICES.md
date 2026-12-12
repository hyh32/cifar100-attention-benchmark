# Third-Party Notices

This project (`DL_Course_Project`) is an independent, clean-room implementation written from scratch in PyTorch. No third-party source files were directly copied into this repository.

The design and algorithmic ideas were inspired by the following open-source repositories and papers:

1. **weiaicunzai/pytorch-cifar100** (https://github.com/weiaicunzai/pytorch-cifar100)
   - Referenced for CIFAR-100 ResNet-18 baseline architecture (3x3 stem, no maxpool) and training hyperparameters.

2. **kuangliu/pytorch-cifar** (https://github.com/kuangliu/pytorch-cifar)
   - Referenced for clean CIFAR ResNet-18 structure and training loop conventions.

3. **davda54/sam** (https://github.com/davda54/sam, MIT License)
   - Referenced for Sharpness-Aware Minimization (SAM) two-step update and the practice of disabling BatchNorm running statistics updates during the second forward pass.

4. **Attention Mechanisms**
   - SE-Net: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.
   - CBAM: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
   - ECA-Net: Wang et al., "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks", CVPR 2020 (adaptive 1D kernel size formula with gamma=2, b=1).

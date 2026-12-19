# 3D-CGAN · Pairing 3D shapes with conditioning vectors in PyTorch

<a name="paired-3d-model-generation-with-conditional-generative-adversarial-networks"></a>

## This fork

In a conditional GAN, the generator needs to know which shape to produce and the discriminator needs to see the condition it should judge that shape against. I adapted the PyTorch loader and notebook in this fork to keep each mesh paired with its conditioning vector.

I passed the condition into the generator alongside random noise and changed the discriminator to score it together with the flattened mesh. Before training, I checked what an untrained network would return on the last batch.

**The final mesh can change the shape of the output.** The discriminator calls `squeeze()` on a tensor shaped `(batch, 1)`. With two examples, my CPU check returned a vector of shape `(2,)`. With one example, both dimensions disappeared. Any training loop expecting a vector must handle that last case.

- [Model changes](https://github.com/Me-AU/3D-CGAN/commit/23d26eb3a3c728d8924154c9349fb49be698ca9b) pair a condition vector with generated coordinates. See [the reviewed model definitions](https://github.com/Me-AU/3D-CGAN/blob/5bdaa5d52b55501e6feb1765b6a146cc6e533b30/models.py).
- I updated the [mesh loading and error handling utilities](https://github.com/Me-AU/3D-CGAN/commit/8b315dcdc79b838f148f9be1af94af74fb5a5df6) and [notebook input handling](https://github.com/Me-AU/3D-CGAN/commit/0f6f7b9c4df8119490b115e3bf9b95db7a997985). The [reviewed notebook revision](https://github.com/Me-AU/3D-CGAN/commit/5bdaa5d52b55501e6feb1765b6a146cc6e533b30) also includes a label-smoothing experiment.

### Check the interface on CPU

The [shared check](https://github.com/Me-AU/Me-AU/blob/main/WORK-SAMPLES.md#geometry-adaptation-checks) runs the model classes at revision `5bdaa5d` with untrained weights, reduced hidden layers and random input tensors. All coordinates and scores were finite.

| Batch size | Generator output | Discriminator output |
|---:|---|---|
| 1 | `(1, 3140, 3)` | scalar `()` |
| 2 | `(2, 3140, 3)` | vector `(2,)` |

Use the [shared script](https://github.com/Me-AU/Me-AU/blob/main/geometry-smoke-check.py) in a checkout of Me-AU/Me-AU with CPU PyTorch, Git and two full local clones containing the reviewed revisions. Create the scratch directory first.

```sh
python -B geometry-smoke-check.py PATH_TO_SPIRALNET_CLONE PATH_TO_3D_CGAN_CLONE --scratch-root PATH_TO_SCRATCH_DIRECTORY
```

This checks tensor shapes and ranges. Training stability, model quality and improvements over the paper remain unmeasured.

## Original 3D-CGAN project

Credit for the method belongs to the paper's authors. The following training notes and result figures come from [the upstream PyTorch implementation](https://github.com/cihanongun/3D-CGAN).

Code for "[Paired 3D Model Generation with Conditional Generative Adversarial Networks](https://arxiv.org/abs/1808.03082)" published in ECCV 2018 - 3D Reconstruction in the Wild Workshop

[arXiv link](https://arxiv.org/abs/1808.03082)
> Generative Adversarial Networks (GANs) are shown to be successful at generating new and realistic samples including 3D object models. Conditional GAN, a variant of GANs, allows generating samples in given conditions. However, objects generated for each condition are different and it does not allow generation of the same object in different conditions. In this paper, we first adapt conditional GAN, which is originally designed for 2D image generation, to the problem of generating 3D models in different rotations. We then propose a new approach to guide the network to generate the same 3D sample in different and controllable rotation angles (sample pairs). Unlike previous studies, the proposed method does not require modification of the standard conditional GAN architecture and it can be integrated into the training step of any conditional GAN. Experimental results and visual comparison of 3D models show that the proposed method is successful at generating model pairs in different conditions.
### Implementation
This is an up to date re-implementation of the paper with PyTorch 1.5 (the original code is written with Tensorflow 1). [3D ShapeNets dataset](http://3dshapenets.cs.princeton.edu/) is used for all experiments. Some parts are modified for better results, but the approach and the workflow are the same. Training takes around a few hours on an RTX 2070. You can decrease the batch size to reduce the training time or memory consumption. In that case, you may need to adjust the learning rates or the number of epochs.

 
| Original Conditional GAN | Proposed Method |
|:---:|:---:|
| <img src="./figures/CGAN.png" width=500 > | <img src="./figures/method.png" width=500 > |
| **Results for condition 0, 1 and intersection** | **Results for condition 0, 1 and intersection** |
| <img src="./figures/chair2_a.png" height=400 > | <img src="./figures/chair2_b.png" height=400 > |
| **Results for condition 0, 1, 2, 3 and intersection** | **Results for condition 0, 1, 2, 3 and intersection** |
| <img src="./figures/chair4_a.png" height=300 > | <img src="./figures/chair4_b.png" height=300 > |

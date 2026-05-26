
# Diffusion-GAN for CIFAR-100 Image Generation Under Resource Constraints

A compact generative deep learning model based on **Diffusion-GAN architecture**, designed to generate high-quality CIFAR-100 images under strict computational constraints.

The model combines diffusion processes with adversarial learning to improve training stability and sample diversity while maintaining a relatively small parameter budget.

---

## Project Overview

This project explores efficient generative modeling under resource constraints by combining:

- Diffusion-based noise modeling
- Generative Adversarial Networks (GANs)
- Feature matching
- Gradient regularization
- Exponential Moving Average (EMA)

The goal is to achieve realistic image synthesis on CIFAR-100 while limiting model size and training budget.

---

## Key Objectives

- Train a stable generative model under limited resources
- Improve GAN stability using diffusion mechanisms
- Achieve good sample quality with reduced model size
- Evaluate using Fréchet Inception Distance (FID)

---

## Model Architecture

### High-Level Pipeline

```text id="gen_pipeline_01"
Latent Vector z ~ N(0, I)
        │
        ▼
Fully Connected Layer
        │
        ▼
Reshape → 4×4×32 feature map
        │
        ▼
Residual Upsampling Blocks
        │
        ▼
Generated Image (32×32×3)
        │
        ▼
Tanh Activation → Output Image
````

---

## Diffusion Process

The model uses a forward diffusion process:

```text id="diff_eq_01"
x_t = x_0 + β_t · ε,  ε ~ N(0, I)
```

Where:

* ( x_0 ): original image
* ( x_t ): noisy image
* ( β_t ): noise schedule
* ( ε ): Gaussian noise

Linear noise schedule:

```text id="beta_schedule"
β_t = β_min + (t / T)(β_max - β_min)
```

---

## Generator

* Input: 128-dimensional latent vector
* Upsampling via residual blocks
* Outputs 32×32 RGB image
* Activation: Tanh

Key techniques:

* Residual connections
* Feature matching loss
* EMA smoothing of weights

---

## Discriminator

* Residual CNN architecture
* Downsampling through strided convolutions
* Outputs real/fake score

Includes:

* R1 Gradient Penalty
* Hinge Loss
* Spectral stability via residual design

---

## Loss Functions

### Discriminator Loss

```text id="disc_loss"
L_D = E[max(0, 1 - D(x))] + E[max(0, 1 + D(G(z)))] + λ_R1 ||∇D(x)||²
```

---

### Generator Loss

```text id="gen_loss"
L_G = -E[D(G(z))] + λ_FM ||f_real - f_fake||₁
```

Where:

* Feature matching stabilises training
* EMA improves generation quality

---

## Training Configuration

| Hyperparameter          | Value     |
| ----------------------- | --------- |
| Dataset                 | CIFAR-100 |
| Parameters              | 936,836   |
| Training Steps          | 50,000    |
| Batch Size              | 120       |
| Generator Optimizer     | Lion      |
| Discriminator Optimizer | Adam      |
| EMA Decay               | 0.9995    |
| Feature Matching Weight | 1.0       |
| R1 Penalty              | 1.5       |

---

## Results

### Quantitative Performance

| Metric           | Value     |
| ---------------- | --------- |
| FID Score        | **25**    |
| Training Steps   | 50,000    |
| Image Resolution | 32×32     |
| Dataset          | CIFAR-100 |

---

## Key Contributions

* Efficient Diffusion-GAN under resource constraints
* Stable training using R1 + feature matching + EMA
* Demonstrates strong generative performance with <1M parameters
* Achieves realistic CIFAR-100 image synthesis
* Combines diffusion and adversarial learning effectively

---

## Strengths

* Stable training compared to vanilla GANs
* Good diversity in generated samples
* Works under constrained compute budget
* Reduced mode collapse due to diffusion guidance

---

## Limitations

* FID score (25) not state-of-the-art
* Some generated images are slightly blurry
* Limited training steps reduce final quality
* CIFAR-100 resolution limits visual fidelity

---

## Future Work

* Increase model capacity efficiently
* Improve diffusion schedule design
* Conditional generation (class-aware GAN)
* Higher-resolution training (64×64 or 128×128)
* Advanced regularization (StyleGAN-inspired techniques)
* Reduce FID below 20

---

## Dataset

CIFAR-100:

* 60,000 images
* 100 classes
* 32×32 RGB images
* 50,000 training / 10,000 testing split

---

## Technologies

* Python
* PyTorch
* NumPy
* CleanFID (evaluation)
* Torchvision

---

## Repository Structure

```text id="repo_struct_gen"
gan/
│
├── generator.py
├── discriminator.py
├── diffusion.py
├── train.py
├── sample.py
│
├── checkpoints/
├── outputs/
│   ├── samples/
│   ├── interpolations/
│
├── results/
└── README.md
```

---

## Author

**Bernadino Mgimba**

MSc Artificial Intelligence and Machine Learning
Department of Computer Science
Durham University
Student ID: ykwx38

---

## License

Academic and research use only.



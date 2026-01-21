# pix2pix (PyTorch)

Conditional GAN (pix2pix) image-to-image translation implementation in PyTorch.

## Features
- U-Net generator
- PatchGAN discriminator
- L1 + adversarial loss
- Checkpointing & sample image saving

## Quick start
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare dataset (see dataset formats below).

3. Train:

```bash
python src/train.py --dataroot path/to/dataset --name experiment1 --epochs 200 --batch_size 8
```

4. Test/inference:

```bash
python src/test.py --dataroot path/to/testset --checkpoint checkpoints/experiment1_G.pth --outdir samples
```

## Dataset formats supported
- Paired images where input|target are concatenated horizontally (like the original pix2pix datasets). Set `--paired`.
- Two folders `input/` and `target/` with matching filenames.

## References
- https://www.geeksforgeeks.org/deep-learning/conditional-generative-adversarial-network/
- https://scribe.rip/cgan-conditional-generative-adversarial-network-how-to-gain-control-over-gan-outputs-b30620bd0cc8

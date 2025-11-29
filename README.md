# Vision Encoder: VQVAE for 1024x1024 to 1400 Tokens

This project implements a Vector Quantized Variational Autoencoder (VQVAE) that compresses 1024×1024 RGB images into exactly 1400 discrete tokens.

## Features

- Convolutional encoder/decoder architecture
- Vector quantization with learnable codebook (8192 entries)
- End-to-end training with reconstruction and commitment losses
- Evaluation metrics: PSNR, SSIM, LPIPS, FID
- Encoding/decoding inference functions

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Test the pipeline (optional):
   ```bash
   python src/test_pipeline.py
   ```

3. Prepare dataset (ImageNet, COCO, or custom images resized to 1024x1024)

4. Train the model:
   ```bash
   python src/train.py --data_dir /path/to/images --output_dir ./outputs
   ```

5. Run inference:
   ```bash
   # Encode image to tokens
   python src/infer.py encode --model outputs/checkpoints/best_model.pt --input image.jpg --output tokens.npy

   # Decode tokens to image
   python src/infer.py decode --model outputs/checkpoints/best_model.pt --input tokens.npy --output reconstructed.jpg
   ```

## Architecture

- **Encoder**: 7-layer CNN downsampling to 35×40×256 features
- **Codebook**: 8192 × 256 embeddings
- **Decoder**: 6-layer CNN upsampling to 1024×1024×3
- **Tokens**: 35×40 = 1400 discrete indices

## Training

- Dataset: 100K-1M diverse images
- Batch size: 16-64
- Optimizer: AdamW (lr=1e-4, weight_decay=0.01)
- Learning rate: Warmup for 10K steps, cosine decay
- Losses: MSE reconstruction + commitment/codebook losses + perceptual loss
- Duration: 200K-500K iterations
- Hardware: 8×A100 GPUs recommended for full training
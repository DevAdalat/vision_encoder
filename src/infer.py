#!/usr/bin/env python3
"""
Inference script for VQVAE Vision Encoder.

Usage:
    # Encode an image to tokens
    python src/infer.py encode --model path/to/checkpoint.pt --input image.jpg --output tokens.npy

    # Decode tokens to image
    python src/infer.py decode --model path/to/checkpoint.pt --input tokens.npy --output reconstructed.jpg

    # Encode and decode (round-trip)
    python src/infer.py roundtrip --model path/to/checkpoint.pt --input image.jpg --output reconstructed.jpg
"""

import argparse
import numpy as np
from PIL import Image
from pathlib import Path

from .inference import VQVAEEncoder, VQVAEDecoder


def encode_command(args):
    """Encode image to tokens."""
    print(f"Loading model from {args.model}...")
    encoder = VQVAEEncoder(args.model, device=args.device)

    print(f"Encoding image {args.input}...")
    image = Image.open(args.input).convert("RGB")
    tokens = encoder.encode_image(image)

    print(f"Saving tokens to {args.output}...")
    np.save(args.output, tokens)

    print(f"Encoded to {tokens.shape} tokens ({tokens.size} total)")
    print(f"Codebook size: {encoder.get_codebook_size()}")
    print(f"Token range: {tokens.min()} - {tokens.max()}")


def decode_command(args):
    """Decode tokens to image."""
    print(f"Loading model from {args.model}...")
    decoder = VQVAEDecoder(args.model, device=args.device)

    print(f"Loading tokens from {args.input}...")
    tokens = np.load(args.input)

    print(f"Decoding tokens of shape {tokens.shape}...")
    image = decoder.decode_tokens(tokens)

    print(f"Saving image to {args.output}...")
    pil_image = Image.fromarray(image)
    pil_image.save(args.output)

    print(f"Decoded to image of shape {image.shape}")


def roundtrip_command(args):
    """Encode and decode image (round-trip test)."""
    print(f"Loading model from {args.model}...")
    encoder = VQVAEEncoder(args.model, device=args.device)
    decoder = VQVAEDecoder(args.model, device=args.device)

    print(f"Loading image {args.input}...")
    original_image = Image.open(args.input).convert("RGB")

    print("Encoding...")
    tokens = encoder.encode_image(original_image)

    print("Decoding...")
    reconstructed_array = decoder.decode_tokens(tokens)

    print(f"Saving reconstructed image to {args.output}...")
    reconstructed_image = Image.fromarray(reconstructed_array)
    reconstructed_image.save(args.output)

    print("Round-trip completed!")
    print(f"Original size: {original_image.size}")
    print(f"Tokens shape: {tokens.shape} ({tokens.size} total)")
    print(f"Reconstructed size: {reconstructed_image.size}")


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description="VQVAE Vision Encoder Inference")

    # Common arguments
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run inference on",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Encode command
    encode_parser = subparsers.add_parser("encode", help="Encode image to tokens")
    encode_parser.add_argument(
        "--input", type=str, required=True, help="Input image path"
    )
    encode_parser.add_argument(
        "--output", type=str, required=True, help="Output tokens path (.npy)"
    )

    # Decode command
    decode_parser = subparsers.add_parser("decode", help="Decode tokens to image")
    decode_parser.add_argument(
        "--input", type=str, required=True, help="Input tokens path (.npy)"
    )
    decode_parser.add_argument(
        "--output", type=str, required=True, help="Output image path"
    )

    # Round-trip command
    roundtrip_parser = subparsers.add_parser(
        "roundtrip", help="Encode and decode image"
    )
    roundtrip_parser.add_argument(
        "--input", type=str, required=True, help="Input image path"
    )
    roundtrip_parser.add_argument(
        "--output", type=str, required=True, help="Output reconstructed image path"
    )

    args = parser.parse_args()

    if args.command == "encode":
        encode_command(args)
    elif args.command == "decode":
        decode_command(args)
    elif args.command == "roundtrip":
        roundtrip_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

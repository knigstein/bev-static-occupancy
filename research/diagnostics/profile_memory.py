"""Static memory estimate for the Kaggle LSS recipe.

This does not launch training and does not allocate the ConvNeXt activations.
It records the sizes that follow from the code so a SIGKILL can be compared
with a budget. It does not identify the cause of a past SIGKILL.
"""
import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def mb(num_bytes):
    return round(num_bytes / (1024 ** 2), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "research" / "diagnostics" / "memory_estimate.json")
    args = parser.parse_args()
    params = 50_223_688  # torchvision ConvNeXt-Small IMAGENET1K_V1 metadata
    # Depth head and BEV decoder are much smaller than the backbone. The
    # checkpoint also stores Adam moments, so the dominant term is 3 tensors
    # of the backbone in fp32: parameters, exp_avg, exp_avg_sq.
    head_params = 2_000_000
    total_params = params + head_params
    image_bytes = args.batch_size * 4 * 3 * 320 * 640 * 4
    # Persistent workers prefetch two batches each by default.
    prefetch = 2
    pinned = image_bytes * args.workers * prefetch
    frustum = args.batch_size * 4 * 96 * 40 * 80
    report = {
        "note": "Estimates from tensor shapes. Not a measurement of the killed process.",
        "convnext_small_parameters": params,
        "assumed_head_and_decoder_parameters": head_params,
        "fp32_model_mb": mb(total_params * 4),
        "adamw_state_fp32_mb": mb(total_params * 8),
        "checkpoint_parameters_plus_adam_mb": mb(total_params * 12),
        "one_batch_images_fp32_mb": mb(image_bytes),
        "pinned_prefetch_mb": mb(pinned),
        "frustum_coordinate_tensors_fp32_mb": mb(frustum * 4 * 3),
        "data_parallel": {
            "gpus": args.gpus,
            "global_batch": args.batch_size,
            "per_gpu_batch": args.batch_size / args.gpus,
            "groupnorm_does_not_require_batch_gt_1": True,
            "batchnorm_in_convnext_lss": False,
        },
        "lifecycle": {
            "workers_default": args.workers,
            "persistent_workers": True,
            "pin_memory_on_cuda": True,
            "validation_stores_full_probabilities": False,
            "checkpoint_every_epoch_includes_optimizer": True,
        },
        "cuda_available_here": torch.cuda.is_available(),
        "mps_available_here": torch.backends.mps.is_available(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

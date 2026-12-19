"""Print CUDA details and run a small GPU operation."""

import torch


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Install a CUDA-enabled PyTorch build from "
            "https://pytorch.org/get-started/locally/ and check the NVIDIA driver."
        )
    properties = torch.cuda.get_device_properties(0)
    print(f"GPU: {properties.name}")
    print(f"VRAM: {properties.total_memory / 1024**3:.2f} GiB")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    a = torch.randn((2048, 2048), device="cuda")
    result = a @ a
    torch.cuda.synchronize()
    print(f"Matrix multiplication: {tuple(result.shape)}")
    print("GPU check passed.")


if __name__ == "__main__":
    main()

import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    print("Supported architectures:", torch.cuda.get_arch_list())

    A = torch.rand(1000, 1000, device="cuda")
    B = torch.rand(1000, 1000, device="cuda")

    C = A @ B

    torch.cuda.synchronize()

    print("Result shape:", C.shape)
    print("GPU computation successful!")

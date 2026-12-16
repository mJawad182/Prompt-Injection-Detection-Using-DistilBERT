
import sys

print("Python version:")
print(sys.version)

print("\nChecking PyTorch...")

try:
    import torch

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA version:", torch.version.cuda)
    else:
        print("GPU is not available to PyTorch.")

except ImportError:
    print("PyTorch is not installed.")

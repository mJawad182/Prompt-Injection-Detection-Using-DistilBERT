
import torch
import transformers
import datasets
import accelerate

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("Accelerate:", accelerate.__version__)

print("\nGPU available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

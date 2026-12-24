
import torch

print("PyTorch:", torch.__version__)
print("CUDA dostępna:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)
else:
    print("Trening odbędzie się na CPU.")

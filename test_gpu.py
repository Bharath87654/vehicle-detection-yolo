# test_gpu.py
import torch

print("====================================")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print("Result: Success! Your system is ready for lag-free detection.")
else:
    print("Result: Warning! PyTorch cannot see your GPU. It will run on CPU and lag.")
print("====================================")
import torch
print("CUDA avail:", torch.cuda.is_available())
# should be False in your failing env

# Try loading the checkpoint safely
sd = torch.load("meta_controller.pth", map_location='cpu')
print(type(sd))
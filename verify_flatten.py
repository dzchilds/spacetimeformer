import torch
from einops import rearrange

# batch=1, length=2, variables=3
inp = torch.tensor([[[11, 12, 13], [21, 22, 23]]])
# shape (1, 2, 3)
# 11: v1,t1; 12: v2,t1; 13: v3,t1
# 21: v1,t2; 22: v2,t2; 23: v3,t2

out = rearrange(inp, "batch len dy -> batch (dy len) 1")
print(out.squeeze().tolist())

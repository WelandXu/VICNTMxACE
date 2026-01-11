import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class simple_aug(nn.Module):
    def __init__(self, hidden_dim, unk_emb=None, seed=None, device=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
        
        if unk_emb is not None:
            self.noise=unk_emb.to(device)
        else:
            self.noise=torch.randn(hidden_dim).to(device)

        self.weight_generator = nn.Linear(hidden_dim, 1)
        # nn.init.kaiming_uniform_(linear_1.weight, nonlinearity='relu')
        # nn.init.zeros_(linear_1.bias)
        # self.NoiseGenerator = nn.Sequential(
        #     linear_1,
        #     nn.ReLU(),
        # )
        
    def forward(self, x, c=None):
        weight = torch.sigmoid(self.weight_generator(x))
        # print(weight)
        aug_x = weight * x + (1-weight)*self.noise
        # aug_x = self.easy_aug(x)
        # aug_x = torch.ceil(aug_x)
        return aug_x, weight
    

class simple_aug_reg(nn.Module):
    def __init__(self, hidden_dim, unk_emb=None, seed=None, device=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
        
        if unk_emb is not None:
            self.noise=unk_emb.to(device)
        else:
            self.noise=torch.randn(hidden_dim).to(device)
        self.weight_generator = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, c=None):
        weight = torch.sigmoid(self.weight_generator(x))
        aug_x = (1-weight)* x + weight*self.noise
        return aug_x, weight    
    
class fc_aug(nn.Module):
    def __init__(self, hidden_dim, unk_emb=None, seed=None, device=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
        
        self.aug_net = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, x, c=None):
        aug_x = self.aug_net(x)
        return aug_x, None
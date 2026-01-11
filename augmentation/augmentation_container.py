import torch
import torch.nn as nn

class AugmentationContainer(nn.Module):
    def __init__(self, nn_aug, normalizer=None, replay_buffer=None, n_chunk=16):
        super().__init__()
        self.nn_aug = nn_aug
        self.normalizer = normalizer
        self.replay_buffer = replay_buffer
        self.n_chunk = n_chunk
    
    def augmentation(self, x, c, aug_model):
        aug_x = aug_model(x, c)
        return aug_x

    def forward(self, x, c=None):
        if self.replay_buffer is None:
            aug_x, weight = self.nn_aug(x, c)
        else:
            policies = self.replay_buffer.sampling(self.n_chunk, self.get_augmentation_model())
            aug_x = torch.cat([self.augmentation(_x, c, *policy) 
                              for _x, policy in zip(x.chunk(self.n_chunk), policies)])
        return aug_x, weight
    
    def get_augmentation_model(self):
        return nn.ModuleList([self.nn_aug])
    


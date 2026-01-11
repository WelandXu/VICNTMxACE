from . import augmentation_container
from . import nn_aug
from . import replay_buffer

def build_augmentation(hidden_dim=1024, unk_emb=None, seed=None, normalizer=None, replay_buffer=None, n_chunk=16, device=None, mode='simple'):
    if mode=='simple_reg':
        simple_aug = nn_aug.simple_aug_reg(hidden_dim, unk_emb=unk_emb, seed=seed, device=device)
    elif mode=='simple':
        simple_aug = nn_aug.simple_aug(hidden_dim, unk_emb=unk_emb, seed=seed, device=device)
    elif mode=='fc':
        simple_aug = nn_aug.fc_aug(hidden_dim, seed=seed)
    augmentation = augmentation_container.AugmentationContainer(simple_aug, normalizer, replay_buffer, n_chunk)
    return augmentation
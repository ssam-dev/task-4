import os
import torch
from torchvision.utils import save_image


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device='cpu'):
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def denormalize(tensor):
    return (tensor * 0.5) + 0.5


def save_sample(input_tensor, target_tensor, generated, path, nrow=1):
    # input_tensor, target_tensor, generated: tensors in [-1,1]
    input_im = denormalize(input_tensor)
    target_im = denormalize(target_tensor)
    gen_im = denormalize(generated)
    # concatenate along width: input | gen | target
    concat = torch.cat([input_im, gen_im, target_im], dim=3)
    save_image(concat, path, nrow=nrow)

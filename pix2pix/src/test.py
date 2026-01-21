import os
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from options import get_options
from dataset import PairedImageDataset
from models import GeneratorUNet
from utils import load_checkpoint, denormalize


def infer():
    opt = get_options()
    device = torch.device(opt.device if torch.cuda.is_available() and 'cuda' in opt.device else 'cpu')

    dataset = PairedImageDataset(opt.dataroot, image_size=opt.image_size, paired=opt.paired)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    netG = GeneratorUNet().to(device)
    assert os.path.exists(opt.checkpoint_dir), 'Checkpoint directory not found'
    # find checkpoint
    ckpt = None
    if os.path.isfile(opt.checkpoint_dir):
        ckpt = opt.checkpoint_dir
    else:
        # if a file path passed via --checkpoint_dir, use it; otherwise expect full path via --checkpoint_dir
        # user can pass --checkpoint_dir checkpoints/exp_G.pth
        ckpt_candidates = [p for p in os.listdir(opt.checkpoint_dir) if p.endswith('.pth') and ('_G' in p or 'G_' in p)]
        assert ckpt_candidates, 'No generator checkpoint found in checkpoint directory'
        ckpt = os.path.join(opt.checkpoint_dir, sorted(ckpt_candidates)[-1])

    netG.load_state_dict(torch.load(ckpt, map_location=device))
    netG.eval()

    os.makedirs(opt.sample_dir, exist_ok=True)

    with torch.no_grad():
        for i, batch in enumerate(loader):
            A = batch['A'].to(device)
            B = batch['B'].to(device)
            fake = netG(A)
            out = denormalize(fake).cpu()
            save_image(out, os.path.join(opt.sample_dir, f'{i:04d}.png'))

    print('Saved outputs to', opt.sample_dir)


if __name__ == '__main__':
    infer()

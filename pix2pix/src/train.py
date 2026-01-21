import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from options import get_options
from dataset import PairedImageDataset
from models import GeneratorUNet, Discriminator
from utils import weights_init_normal, save_checkpoint, save_sample


def train():
    opt = get_options()
    device = torch.device(opt.device if torch.cuda.is_available() and 'cuda' in opt.device else 'cpu')

    dataset = PairedImageDataset(opt.dataroot, image_size=opt.image_size, paired=opt.paired)
    loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers)

    netG = GeneratorUNet().to(device)
    netD = Discriminator().to(device)
    netG.apply(weights_init_normal)
    netD.apply(weights_init_normal)

    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()

    optimizer_G = torch.optim.Adam(netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    optimizer_D = torch.optim.Adam(netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

    real_label = 1.0
    fake_label = 0.0

    os.makedirs(opt.checkpoint_dir, exist_ok=True)
    os.makedirs(opt.sample_dir, exist_ok=True)

    for epoch in range(1, opt.epochs + 1):
        epoch_start = time.time()
        loop = tqdm(loader, desc=f'Epoch [{epoch}/{opt.epochs}]')
        for i, batch in enumerate(loop):
            real_A = batch['A'].to(device)
            real_B = batch['B'].to(device)

            # ------------------
            #  Train Discriminator
            # ------------------
            optimizer_D.zero_grad()
            # Real
            pred_real = netD(real_A, real_B)
            valid = torch.full_like(pred_real, real_label, device=device)
            loss_D_real = criterion_GAN(pred_real, valid)

            # Fake
            fake_B = netG(real_A)
            pred_fake = netD(real_A, fake_B.detach())
            fake = torch.full_like(pred_fake, fake_label, device=device)
            loss_D_fake = criterion_GAN(pred_fake, fake)

            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            optimizer_D.step()

            # ------------------
            #  Train Generator
            # ------------------
            optimizer_G.zero_grad()
            pred_fake = netD(real_A, fake_B)
            valid = torch.full_like(pred_fake, real_label, device=device)
            loss_G_GAN = criterion_GAN(pred_fake, valid)
            loss_G_L1 = criterion_L1(fake_B, real_B) * opt.lambda_l1
            loss_G = loss_G_GAN + loss_G_L1
            loss_G.backward()
            optimizer_G.step()

            loop.set_postfix({
                'loss_D': loss_D.item(),
                'loss_G': loss_G.item(),
                'loss_G_GAN': loss_G_GAN.item(),
                'loss_G_L1': loss_G_L1.item()
            })

            # Save sample images occasionally
            if i % 200 == 0:
                path = os.path.join(opt.sample_dir, f'epoch{epoch:03d}_iter{i:05d}.png')
                # use save_sample utility
                save_sample(real_A[0:1].cpu(), real_B[0:1].cpu(), fake_B[0:1].cpu(), path)

        # Save checkpoints
        if epoch % opt.save_freq == 0 or epoch == opt.epochs:
            torch.save(netG.state_dict(), os.path.join(opt.checkpoint_dir, f'{opt.name}_G_epoch{epoch}.pth'))
            torch.save(netD.state_dict(), os.path.join(opt.checkpoint_dir, f'{opt.name}_D_epoch{epoch}.pth'))

        print(f'Epoch {epoch} finished in {time.time()-epoch_start:.1f}s')


if __name__ == '__main__':
    train()

import argparse


def get_options():
    parser = argparse.ArgumentParser(description='pix2pix PyTorch')
    parser.add_argument('--dataroot', required=True, help='path to dataset')
    parser.add_argument('--name', default='pix2pix_experiment', help='experiment name (used for checkpoints)')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--lambda_l1', type=float, default=100.0)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--paired', action='store_true', help='dataset contains paired images concatenated horizontally')
    parser.add_argument('--checkpoint_dir', default='checkpoints')
    parser.add_argument('--sample_dir', default='samples')
    parser.add_argument('--device', default='cuda' , help='cpu or cuda')
    parser.add_argument('--save_freq', type=int, default=5, help='save every n epochs')
    parser.add_argument('--resume', action='store_true', help='resume training from latest checkpoint')
    return parser.parse_args()

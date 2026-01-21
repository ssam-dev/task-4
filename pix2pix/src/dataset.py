import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PairedImageDataset(Dataset):
    """Dataset for paired image-to-image translation.

    Supports:
    - paired concatenated images: a single image where left is input A and right is target B
    - two folders: input/ and target/ with matching filenames
    """

    def __init__(self, root, image_size=256, paired=True, transform=None):
        self.root = root
        self.paired = paired
        self.image_size = image_size
        self.transform = transform

        if self.paired:
            self.files = [os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(('png','jpg','jpeg'))]
        else:
            in_dir = os.path.join(root, 'input')
            tgt_dir = os.path.join(root, 'target')
            assert os.path.isdir(in_dir) and os.path.isdir(tgt_dir), 'Expect input/ and target/ directories for non-paired mode'
            common = set(os.listdir(in_dir)).intersection(set(os.listdir(tgt_dir)))
            self.files = [(os.path.join(in_dir, f), os.path.join(tgt_dir, f)) for f in sorted(common)]

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5,0.5,0.5))
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        if self.paired:
            path = self.files[idx]
            img = Image.open(path).convert('RGB')
            w, h = img.size
            w2 = int(w / 2)
            A = img.crop((0, 0, w2, h))
            B = img.crop((w2, 0, w, h))
        else:
            a_path, b_path = self.files[idx]
            A = Image.open(a_path).convert('RGB')
            B = Image.open(b_path).convert('RGB')

        A = self.transform(A)
        B = self.transform(B)
        return {'A': A, 'B': B}

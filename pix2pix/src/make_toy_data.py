from PIL import Image, ImageDraw
import os

out_dir = 'data/toy/train'
os.makedirs(out_dir, exist_ok=True)

N = 8
w, h = 512, 256
for i in range(N):
    # left: gradient red + circle
    left = Image.new('RGB', (w // 2, h), (int(255 * i / (N - 1)), 0, 0))
    d = ImageDraw.Draw(left)
    d.ellipse((30 + i * 3, 30, 120 + i * 3, 120), fill=(255, 255, 0))

    # right: gradient green + rectangle
    right = Image.new('RGB', (w // 2, h), (0, int(255 * (N - 1 - i) / (N - 1)), 0))
    d2 = ImageDraw.Draw(right)
    d2.rectangle((40, 40, 120, 120), fill=(0, 255, 255))

    img = Image.new('RGB', (w, h))
    img.paste(left, (0, 0))
    img.paste(right, (w // 2, 0))

    path = os.path.join(out_dir, f'{i:03d}.png')
    img.save(path)

print(f'Wrote {N} paired images to {out_dir}')

@echo off
REM Example training on paired dataset
python src/train.py --dataroot data/facades/train --paired --name facades --epochs 200 --batch_size 8

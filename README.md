# DynGAN / pairing on FFHQ 64x64
 
## Setup
```
pip install torch torchvision pillow numpy scipy pytorch-fid
git clone https://github.com/NVlabs/ffhq-dataset && cd ffhq-dataset
python download_ffhq.py --thumbs          # 128x128 PNGs, ~1.95 GB
```
Put (or symlink) the `thumbnails128x128/` folder under a directory, e.g. `./ffhq/`.
FFHQ is CC BY-NC-SA 4.0 (non-commercial; cite the StyleGAN paper; not for
facial-recognition work).
 
The first run decodes and resizes 70k PNGs to 64x64 and caches them as
`<data-root>/ffhq_64_{train,val}.npy`. Train = first 60,000 images, val = last 10,000.
 
## Runs
```
python main.py --data-root ffhq --model baseline
python main.py --data-root ffhq --model dyngan
python main.py --data-root ffhq --model dyngan --no-adaptive    # DynGAN- ablation
python main.py --data-root ffhq --model pairing
python main.py --data-root ffhq --model combined
```
Use the same `--seed` across models. Quick smoke test:
```
python main.py --data-root ffhq --model dyngan --steps 300 --no-fid \
    --partition-warmup-steps 100 --partition-update-every 100 --observe-every 50 \
    --min-cluster-size 20 --eval-every 100
```
 
## Outputs (`runs_ffhq/`)
- `<model>_metrics.csv`: FID vs train/val subsets, partition count, collapse score, D mean.
- `<model>_samples_<step>.png`: EMA-generator samples. For conditional models each row
  is one partition (same z across rows), so you can see what each partition learned.
- `<model>.pt`: checkpoint (G, G_ema, D, P, partition labels).
 
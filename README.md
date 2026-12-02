# DynGAN / pairing on FFHQ 64x64

## Setup
```
pip install torch torchvision pillow numpy scipy pytorch-fid
```
Download the FFHQ 128x128 thumbnails and place the `thumbnails128x128/` folder
under `../FFHQ/`. Keep the images outside this Git repository, or pass their
folder with `--data-root`.
FFHQ is CC BY-NC-SA 4.0 (non-commercial; cite the StyleGAN paper; not for
facial-recognition work).

The first run decodes and resizes 70k PNGs to 64x64 and caches them as
`<data-root>/ffhq_64_{train,val}.npy`. Train = first 60,000 images, val = last 10,000.

## Runs

On Apple silicon, the default `--device auto` selects MPS when available; on a
CUDA machine it selects CUDA. FFHQ caches and run outputs default to folders
outside the repository (`../FFHQ/` and `../preview_runs/`).

```
python main.py --data-root ../FFHQ --model baseline
python main.py --data-root ../FFHQ --model dyngan
python main.py --data-root ../FFHQ --model dyngan --no-adaptive    # DynGAN- ablation
python main.py --data-root ../FFHQ --model pairing
python main.py --data-root ../FFHQ --model combined
```
Use the same `--seed` across models. This tiny run checks the training path; it
is not meant to produce good images:
```
python main.py --data-root ../FFHQ --model dyngan --smoke --no-fid
```
 
## Outputs (`../preview_runs/`)
- `<model>_metrics.csv`: FID vs train/val subsets, bin coverage, partition count, and
  discriminator scores around DynGAN's split threshold.
- `<model>_samples_<step>.png`: EMA-generator samples. With one partition this is
  an 8x8 grid; after splits, each row shows the same latent inputs under one partition.
- `<model>.pt`: checkpoint (G, G_ema, D, P, partition labels).


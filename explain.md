## first is the terminal input
### base model example prompt
python main.py --model baseline --dataset ffhq --data-root ../FFHQ \
  --subset 20000 --steps 20000 --eval-every 20000 --device mps --seed 7 \
  --output-dir ../preview_runs/repeat_20k/baseline &&
### pairing model example prompt
python main.py --model pairing --dataset ffhq --data-root ../FFHQ \
  --subset 20000 --steps 20000 --eval-every 20000 --device mps --seed 7 \
  --output-dir ../preview_runs/repeat_20k/pairing &&
### dyngan model example prompt
python main.py --model dyngan --dataset ffhq --data-root ../FFHQ \
  --subset 20000 --steps 20000 --eval-every 20000 --device mps --seed 7 \
  --delta 0.1 --partition-warmup-steps 1000 --partition-update-every 1000 \
  --observe-every 500 --min-cluster-size 100 \
  --output-dir ../preview_runs/repeat_20k/dyngan &&
### combined model example prompt
python main.py --model combined --dataset ffhq --data-root ../FFHQ \
  --subset 20000 --steps 20000 --eval-every 20000 --device mps --seed 7 \
  --delta 0.1 --partition-warmup-steps 1000 --partition-update-every 1000 \
  --observe-every 500 --min-cluster-size 100 \
  --output-dir ../preview_runs/repeat_20k/combined

## here are all the commands (AI structured)
|---|---|
| `python main.py` | obv runs main.py the file that reads your settings and starts training |
| `--model combined` | so first dyngan decides when to split the real images into groups and pairing asks the generator to make different random inputs produce distinguishable faces within a group |
| `--dataset ffhq` | that selects the ffhq face dataset we used for this whole project |
| `--data-root ../FFHQ` | AI* Tells the program where to find the images. From the repo folder, `..` means “go up one folder,” so this points to `FinalProject/FFHQ`. that's specific to my (Andry) computer only|
| `--subset 20000` | Uses **20,000 real training images**. These are the faces the model learns from. |
| `--steps 20000` | Runs **20,000 training iterations**. Each step uses a batch of images, so the model sees training images more than once. |
| `--eval-every 5000` | this runs an evaluation every 5k steps... the sample grid and metrics are due at step 20,000. The terminal can still print training updates earlier. |
| `--device mps` | thats how I use my M3 Pro’s GPU |
| `--seed 7` | pretty obvious (same random conditions) |
| `--delta 0.1` | AI* controls how high a real image’s discriminator score must be for dynagn to flag it as potentially underrepresented. The cutoff is `1 / (1 + delta)`, so `0.1` gives **0.909**. |
| `--partition-warmup-steps 1000` | this starts with all imgs in one group and lets the GAN train for 1,000 steps before it even has its first chance to split |
| `--partition-update-every 1000` | this checks whether to split at every # steps and `K` (# of groups) only increases when the split rules are met |
| `--observe-every 500` | here every 500 steps the model updates its record of how the discriminator scores the real images. dyngan uses those scores when it checks whether to split. |
| `--min-cluster-size 100` | each group created by a split needs at least 100 real images so dyngan doesn't have tiny groups |
| `--output-dir ../preview_runs/repeat_20k/combined` | that's just the directory to save samples and stats to |


## main.py

(AI)  this file parses the terminal input for training the model and asking it for samples and stats

## config.py

(AI + some edits) this file has all the hyperparameters for our models (basically model settings)

## data/ffhq.py

(AI) here we just resize images and load them

## data/synthetic.py

(AI + some edits) this file is very important b.c. that's where we create eight centers around a circle and draws points near each center. Since we know where the centers are we can check which groups the generator reaches and here we create a grid dataset with 25 groups. also one more thing, so with faces you don’t know exactly how many groups there should be really so with the ring we know there are eight and where they are and that makes it easier to see what the generator missed (weak but works)

## models/networks.py

(AI + some edits) here we have the generator, discriminator, and pairing logic
pairing takes some generated samples and the random vectors that made them and gives a table scoring how well each sample matches each vector

## training/losses.py

(AI + some edits) this has all the types of losses. we only cared about one new loss for this project which was the pairing loss
we multiply the pairing loss by 0.05 before adding it so it gives the generator a smaller nudge toward variety

## training/trainer/py

(AI) this takes care of the training logic after networks.py

## training/partitioner.py

(AI) partitioning logic (all we changed were the thresholds in config.py)

## fid.py

(AI) this gets image features and compares their average and spread with real faces

## prdc.py

(AI) 	Computes precision, recall, density, and coverage. For coverage, it asks how many real reference examples have a generated example nearby. Your FFHQ code uses training images as the reference for this metric.

## bins.py

(AI + some edits) this file takes care of grouping real faces into a # of bins we pick using coarse pixel features like lighting, color, or pose. we then checks how often generated faces land in each bin (these are separate from dyngan's training partitions)

## mixture_eval.py

(AI) Evaluates the ring and grid using their known centers. By default, a group counts as reached if at least one generated point lands within three standard deviations of its center.
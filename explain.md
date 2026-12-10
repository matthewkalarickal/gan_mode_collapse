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

## each command and what they do (AI structured)

| Command or option | What it does |
|---|---|
| `python main.py` | Runs `main.py`, which reads the settings and starts training. |
| `--model combined` | Uses DynGAN and pairing regularization together. DynGAN decides when to split the real faces into groups. Within each group, pairing encourages the generator to make different faces when the random input changes. |
| `--dataset ffhq` | Selects FFHQ, the face dataset we used for our image experiments. |
| `--data-root ../FFHQ` | Tells the program where to find the faces. On my Mac, `..` goes up one folder from the repo, and `FFHQ` is the dataset folder there. |
| `--subset 20000` | Uses 20,000 real faces for training. |
| `--steps 20000` | Trains for 20,000 steps. Each step uses a batch of faces, so the model sees the same faces multiple times during the run. |
| `--eval-every 5000` | Saves a sample grid and calculates metrics at steps 5,000, 10,000, 15,000, and 20,000. The terminal also prints progress between evaluations. |
| `--device mps` | Runs training on my M3 Pro’s GPU. |
| `--seed 7` | Sets the random seed to 7 so we can repeat the run with the same starting conditions. |
| `--delta 0.1` | Sets the cutoff DynGAN uses to flag real faces the generator may be missing. The cutoff is `1 / (1 + delta)`, so with `0.1`, a face needs a score above about `0.909` to be flagged. |
| `--partition-warmup-steps 1000` | Starts with all faces in one group. DynGAN first checks whether to split that group at step 1,000. |
| `--partition-update-every 1000` | Checks whether to split every 1,000 steps. `K` is the number of groups, and it only goes up when the split rules are met. |
| `--observe-every 500` | Every 500 steps, DynGAN updates its record of the discriminator’s scores for the real faces. It uses those scores at the next split check. |
| `--min-cluster-size 100` | A split needs to leave at least 100 real faces in each new group. |
| `--output-dir ../preview_runs/repeat_20k/combined` | Saves the samples and stats in `preview_runs/repeat_20k/combined`, one folder up from the repo. |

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
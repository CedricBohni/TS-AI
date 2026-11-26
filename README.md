# TS-AI: Black-Box Mutation Attacks on an Image Classifier

**Can you change the data behind an image so a neural network misreads it, while a human still sees the same thing?** This project shows that you can, and explores *how such attacks are found*.

Starting from handwritten digits that a 99%-accurate MNIST classifier labels correctly, TS-AI mutates the underlying stroke geometry until inference fails. The attacker never sees the model's weights or gradients. It only sends inputs and reads the outputs. To a person, the result is still clearly a 9. To the model, it is a 4, a 7 or a 3.

**Project page:** <https://cedricbohni.github.io/TS-AI/>

| Original, predicted **9** ✓ | ![original digit 9](docs/assets/ex_6787_orig.png) | ![original digit 9](docs/assets/ex_9357_orig.png) | ![original digit 9](docs/assets/ex_8897_orig.png) | ![original digit 9](docs/assets/ex_4240_orig.png) | ![original digit 9](docs/assets/ex_9668_orig.png) | ![original digit 9](docs/assets/ex_7964_orig.png) |
|---|---|---|---|---|---|---|
| **Attacked** | ![attacked digit](docs/assets/ex_6787_mut.png) | ![attacked digit](docs/assets/ex_9357_mut.png) | ![attacked digit](docs/assets/ex_8897_mut.png) | ![attacked digit](docs/assets/ex_4240_mut.png) | ![attacked digit](docs/assets/ex_9668_mut.png) | ![attacked digit](docs/assets/ex_7964_mut.png) |
| **Model now predicts** | 1 ✗ | 3 ✗ | 4 ✗ | 5 ✗ | 7 ✗ | 8 ✗ |

*Adversarial inputs found by the hill-climbing attack in a 2-minute, CPU-only run.*

## The attack

### Threat model

| | |
|---|---|
| **Target** | A CNN digit classifier with 99% test accuracy |
| **Attacker knowledge** | None of the internals: no weights, architecture or gradients |
| **Attacker access** | Query only: submit an image, read the prediction (random attack) or the confidence scores (hill-climbing attack) |
| **Goal** | Untargeted misclassification: any label except the true one |
| **Constraint** | The input must still look like a plausible handwritten version of the original digit |

This is the setting of a deployed model behind an API: you can use it but not inspect it.

### Changing the data, not the picture

Most well-known adversarial attacks add tiny pixel noise computed from gradients. This project works one level deeper. Each digit is **vectorized into an SVG**: lines, Bézier curves and arcs with control points. The attack moves those control points, then rasterizes the result back into an image for the model.

The changes are therefore *structural*: a loop opens slightly, a stroke bends, a tail shortens. These are the kinds of variation real handwriting has, which is what makes the attacked digits look natural to a human and still break the model.

```
MNIST image ──▶ vectorize ──▶ SVG control points ──▶ mutate ──▶ rasterize ──▶ query model
                                      ▲                                           │
                                      └────── keep change if confidence drops ◀───┘
```

### How the attacks are found

The core question is how to search the space of mutations efficiently. Two strategies are compared:

- **Random attack (decision-based baseline).** Apply a random mutation and check the predicted label. It needs only the top-1 answer, but it searches blindly.
- **Hill-climbing attack (score-based).** Apply a mutation and read the model's confidence in the true label. Keep the change only if confidence drops; otherwise discard it. The mutation size shrinks as the search goes on (`extent = base_extent · 0.99^step`): big moves early, fine adjustments near the decision boundary. Leaking a confidence score gives the attacker a gradient-free signal for which direction to go.

### Did the attack stay realistic?

An attack that turns a 9 into scribbles proves nothing. Two checks evaluate the results:

- **Validity.** A variational autoencoder (VAE) trained on real MNIST digits tries to reconstruct each attacked input. A loss above the 95th percentile of the training distribution (fitted with a gamma distribution) flags the input as off-manifold, meaning it no longer looks like real handwriting.
- **Diversity.** Each successful attack is placed on a 2D map by *boldness* (stroke mass) and *discontinuity* (broken strokes). This shows whether the attack finds many different weaknesses or just one.

## Results

Class 9, 100 seed images, 120 s attack budget per strategy, CPU only:

| Attack | Successful adversarial inputs | Most common wrong label |
|---|---|---|
| Random (label only) | 226 | 3 (63) |
| Hill climbing (confidence scores) | **375** | 4 (144) |

- **Confidence scores leak exploitable information.** The score-based attack found about 1.7× as many adversarial inputs in the same time.
- **The model's weak spots match human intuition.** Hill climbing mostly pushes 9s toward **4** (open the loop) and **7** (straighten the loop). These pairs differ by a single stroke, so the decision boundary between them is close.

<p align="center"><img src="docs/assets/feature_map_hill_climb.png" width="420" alt="Feature map of successful hill-climbing attacks by boldness and discontinuity"></p>

### Takeaways for defenders

- High test accuracy says little about robustness to small, natural-looking structural changes.
- Returning only the label instead of full confidence scores makes query attacks slower, but it does not stop them.
- Inputs found this way can be fed back as training data (adversarial training), or used as a regression test suite for the model.

## Running it

The project runs in a Docker dev container, so nothing besides Docker and VS Code needs to be installed.

1. Install [Docker](https://docs.docker.com/engine/install/), [VS Code](https://code.visualstudio.com/) and the **Dev Containers** extension.
2. Open the folder and run **Dev Containers: Reopen in Container**. The image is built from the [Dockerfile](Dockerfile) (about 2 GB, Python 3.11, PyTorch CPU).
3. Download the pretrained models into `models/`:

   ```bash
   curl -L https://drive.switch.ch/index.php/s/UxszD6p4ZChS1P3/download -o models.zip
   unzip models.zip && mv tai-project-models models
   ```

   This gives `models/dnn.pt` (the target classifier, 99% test accuracy) and `models/vae.pt` (the VAE used for the validity check).

Without VS Code: `docker build -t ts-ai .` then `docker run --rm -it -v "$PWD:/workspace" ts-ai`.

### Commands

```bash
# Check that the target model loads
python main.py --check-model-loading

# 1. Select seed images the model classifies correctly (a seed set for 9 is already included)
python main.py --filter_dataset --label 9

# 2. Random attack
python main.py --find_random_mutations --label 9 --sample_size 100 --time_budget 120

# 3. Hill-climbing attack
python main.py --find_hill_mutations --label 9 --sample_size 100 --time_budget 120 \
    --max_steps 500 --base_extent 0.5
```

| Flag | Default | Meaning |
|---|---|---|
| `--label` | 9 | Digit class to attack |
| `--sample_size` | 100 | Number of seed images to attack |
| `--time_budget` | 10 | Attack time in seconds |
| `--seed` | 0 | Random seed |
| `--max_steps` | 500 | Hill climbing: max queries per seed |
| `--base_extent` | 0.5 | Hill climbing: initial mutation size |

Results are written to `mutations/class_<label>/<random|hill_climb>/seed_<seed>/`. Each successful attack gets its own folder with the original and attacked image (PNG and SVG) and a `metadata.json` containing the true and predicted label. Each run also writes `Feature_map.png` (diversity) and `vae_summary.png` (validity).

## Project structure

| File | Purpose |
|---|---|
| [main.py](main.py) | Command-line interface, attack loops, diversity and validity evaluation |
| [individual.py](individual.py) | An SVG digit and its `mutate(extent)` operator |
| [vectorization_utils.py](vectorization_utils.py) / [rasterization_utils.py](rasterization_utils.py) | Image ↔ SVG conversion (potrace, cairosvg) |
| [net.py](net.py) | The target classifier |
| [vae.py](vae.py) | Convolutional VAE used as a realism check |
| [torch_utils.py](torch_utils.py) | MNIST loading helpers |

## Background

Built as a project for a university course on Testing and Security of AI Systems. It is intended for research and education on the robustness of machine-learning models.

## License

[MIT](LICENSE.md)

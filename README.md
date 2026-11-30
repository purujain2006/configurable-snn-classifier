# configurable-snn-classifier

Hyperparameter search for spiking neural networks on HiAER-Spike, the neuromorphic hardware developed at UC San Diego.

[Website](https://purujain2006.github.io/configurable-snn-classifier/) | [User guide](GUIDE.md) | [Package files](snnsearch/README.md)

## Features

- Training with the chip's integer arithmetic (16-bit weights, shift-based leak, fixed update order, no batch norm)
- Chip limits as config settings
- Accuracy scored on the converted network, with zero for networks that exceed the chip's limits
- Clip-by-clip comparison against HiAER-Spike's simpleSim and the FPGA
- Any dataset the config can load, including user-supplied datasets
- SynOps counted per sample, with optional SynOps objectives

## Basic concepts

- Trial: one network, trained and converted for the chip
- Search: a set of trials sampled by Optuna and run with Ray Tune
- Preflight: a small search on the real data and GPU, required before `search` with the same config and code
- Finalists: the top trials of a search, retrained with new seeds

## Commands

| Command | Description |
|---|---|
| `python main.py check` | Lists missing packages and data |
| `python main.py summary -c <config>` | Network size and chip fit. No GPU required |
| `python main.py preflight -c <config>` | Every stage of a search at small scale |
| `python main.py search -c <config>` | Full search |
| `python main.py study -c <config> --from-best <best_finalist.json>` | Option study around the best finalist |
| `python main.py single -c <config> --from-best <best_finalist.json> --epochs 300` | One full training |
| `python main.py single ... --folds 5` | Five-fold cross-validation over training subjects. Reports mean and standard error |
| `python main.py report <results dir>` | Rebuilds `report.html` |

Example config: `configs/dvs128_search05.yaml`.

## Installation

Requires Python 3.9 or newer. `summary` and `check` have no other requirements.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install spikingjelly
pip install "pydantic<3" "ray[tune]" optuna
python tools/checks/check_env.py /path/to/dataset
```

Install torch before spikingjelly. Otherwise spikingjelly may install a different torch build.

## Search space

Input channels, input size and class count come from the dataset. Input sizes are bounded by the chip's 16,000 input lines.

| Option | Values |
|---|---|
| Pooling | None, average (folded into the next layer), max (one OR neuron per window) |
| Bias | Folded into the threshold, or bias neurons that fire every step |
| Head | Flatten, global average pooling |
| Signed spikes | Off, or +1/-1 per unit using two chip neurons |
| Bits per input value | 1 to 4, one input line per bit |
| Tau | Fixed, learned per layer, learned per channel. Always a power of two |
| Loss | Spike count over the clip, TET |
| Augmentation | Shifts, cutout, dropped events, label-preserving flips |
| Dropout, firing-rate penalty | Off, on |

Related settings:

- `search.balanced_trials`: number of initial trials with every option sampled equally often
- `search.finalists`: number of top trials retrained at the end
- `search.finalist_seeds`: seeds per finalist

The finalist with the best mean validation accuracy is written to `best_finalist.json`.

## Datasets

Built in: `dvs128`, `cifar10`, `cifar100`, `mnist`, `fashion_mnist`.

Other datasets are loaded from a Python file with a factory that returns a `DatasetBundle`. Example: `examples/cifar10_data.py`.

```yaml
dataset:
  module: examples/cifar10_data.py
  factory: make_datasets
  root: ./data/cifar10
encoding:
  coding: levels
  T: 8
```

| Coding | Output per timestep | Typical use |
|---|---|---|
| `levels` | Each value as an integer from 0 to 2^B - 1 on B input lines | Still images (default) |
| `passthrough` | Resized events, 1 bit per event or B bits for the event count | DVS and other event cameras |
| `poisson` | Random spike with probability equal to brightness | Still images. Noisy at small T |
| `temporal` | One spike per pixel, earlier for brighter pixels | Fewest spikes. Harder to train |
| `direct` | Raw value | Software only |

## SynOps

SynOps: synaptic operations per sample, counted on real inputs. One SynOp is one weight added to one neuron by one spike. SynOps do not include memory traffic or idle power.

```yaml
objective:
  mode: pareto
  synops_budget: 2.0e6
```

| `mode` | Description |
|---|---|
| `accuracy` | Accuracy only (default) |
| `constrained` | Accuracy with SynOps at or below `synops_budget` |
| `weighted` | Accuracy minus `weight` times SynOps over `synops_reference` |
| `pareto` | All networks not beaten on both accuracy and SynOps |

## Tests

No GPU required. `test_search_e2e.py` requires ray and optuna and takes about 5 minutes. Descriptions are in [GUIDE.md](GUIDE.md).

```bash
python tools/checks/check_static.py
python tests/smoke_test.py
python tests/test_chip_rules.py
python tests/test_search_space.py
python tests/test_sim_match.py
python tests/test_training_options.py
python tests/test_preflight.py
python tests/test_study.py
python tests/test_docs.py
python tests/test_input_pipeline.py
python tests/test_frame_cache.py
python tests/test_synops.py
python tests/test_per_subject.py
python tests/test_val_folds.py
python tests/test_early_exit.py
python tests/test_recount_synops.py
node tests/test_snn_port.js
python tests/test_search_e2e.py
```

## Website

Source in `docs/`, served by GitHub Pages. Opens offline from `docs/index.html`. `tests/test_snn_port.js` checks the demos' arithmetic against the Python package.

| Page | Contents |
|---|---|
| [Home](docs/index.html) | Project overview and status |
| [0. Why](docs/why.html) | Motivation |
| [A. Neural networks](docs/basics.html) | Neurons, layers, training, convolutions, spiking neurons |
| [B. Data and testing](docs/data.html) | Event cameras, frames, data splits, cross-validation, augmentation |
| [C. Pipeline and search](docs/pipeline.html) | One trial end to end, the search, results so far |
| [D. Every setting](docs/settings.html) | Each search option and its effect on accuracy |
| [E. Bit encoding](docs/bits.html) | Multi-bit input |
| [F. The chip's neuron](docs/neurons.html) | Update order, leak, threshold |
| [G. Fitting the chip](docs/hardware.html) | Layer sizes, connection limits, 16-bit weights, batch norm folding |
| [H. Results](docs/results.html) | Best networks and their uncertainty |
| [Guide](docs/guide.html) | Task-based questions with commands |
| [Glossary](docs/glossary.html) | Terms |
| [Code reference](docs/reference.html) | Classes and functions by module |

## Layout

```
main.py                  launcher
configs/                 YAML run configurations
examples/                example user-supplied dataset
snnsearch/               the package (file list in snnsearch/README.md)
docs/                    the website
tests/                   tests, each runnable on its own
GUIDE.md                 user guide
tools/
  match_simplesim.py     run a trained network on simpleSim or the FPGA, compare clip by clip
  fpga_diff.py           locate differences between FPGA and simulator spikes
  replay_top.py          retrain the best N trials of a search
  build_cache.py         build the frame cache without a GPU
  hpo_analysis.py        setting effects on accuracy, corrected for multiple comparisons
  leaderboard_from_trials.py   rebuild the leaderboard from trials.jsonl
  read_ckpt.py           read a .pth file into numpy without torch
  checks/                check_env, check_static, train_and_verify
  analysis/              top_trials, factor_effects, per_subject, early_exit, recount_synops
  site/                  website page checks and glossary build
  archive/               Practice2.py, the original single-file version
```

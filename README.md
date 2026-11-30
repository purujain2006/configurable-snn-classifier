# configurable-snn-classifier

A hyperparameter search for spiking neural networks that can run on
HiAER-Spike, the neuromorphic hardware built at UC San Diego. Each candidate
network is trained with the chip's integer arithmetic, networks that break the
chip's limits are thrown out, and the rest are checked clip by clip against a
simulator of the chip.

The chip's limits are config settings, so they can be updated when the
hardware changes. The dataset and the kinds of networks to try are set in the
config too.

The project website explains the background from scratch, with a demo for each
idea: https://purujain2006.github.io/configurable-snn-classifier/

Installation and full usage are in [GUIDE.md](GUIDE.md).

## Commands

```bash
python main.py check                                        # what this machine is missing
python main.py summary   -c configs/dvs128_search05.yaml    # network size and chip fit, no GPU needed
python main.py preflight -c configs/dvs128_search05.yaml    # every stage of a search in miniature
python main.py search    -c configs/dvs128_search05.yaml    # the search itself
python main.py study     -c configs/dvs128_search05.yaml --from-best results/dvs128_search05/best_finalist.json
python main.py single    -c configs/dvs128_search05.yaml --from-best results/dvs128_search05/best_finalist.json --epochs 300
python main.py single    -c configs/dvs128_search05.yaml --from-best results/dvs128_search05/best_finalist.json --epochs 300 --folds 5
python main.py report    results/dvs128_search05            # rebuild report.html
```

`search` won't start until `preflight` has passed with the same config and
code. Preflight runs a tiny search from start to finish on the real data and
GPU, so things like a missing package, a wrong dataset path, a trial that runs
out of GPU memory or a bug in the steps after training show up in a few
minutes.

`single --folds 5` trains a network five times, holding out a different group
of training people each time, so every person is held out once. It reports the
mean validation accuracy and its standard error. It costs five trainings, so
use it to compare a few finished networks.

## Tests

All of these run on a laptop without a GPU, and each one runs on its own. The
last one needs ray and optuna and takes about five minutes.

```bash
python tools/checks/check_static.py      # undefined names and call signatures, no torch needed
python tests/smoke_test.py               # the whole pipeline on synthetic data, about a minute
python tests/test_chip_rules.py          # tau, weight decay, fan-in behind pools, bias neurons
python tests/test_search_space.py        # every option sampled, the balanced block, any dataset's shape
python tests/test_sim_match.py           # PyTorch and the integer simulator fire the same spikes
python tests/test_training_options.py    # augmentation, TET loss, seeds, exact measurement
python tests/test_preflight.py           # config rules, the preflight record, early stopping
python tests/test_study.py               # the option study's variants and verdicts
python tests/test_docs.py                # GUIDE.md covers every setting, command and test
python tests/test_input_pipeline.py      # sampled inputs, replay flags, warm-up ordering
python tests/test_frame_cache.py         # incomplete caches and rebuilds
python tests/test_synops.py              # SynOps counted the way the chip does the work
python tests/test_per_subject.py         # accuracy per person
python tests/test_val_folds.py           # the cross-validation folds
python tests/test_early_exit.py          # accuracy and SynOps from the first k frames
python tests/test_recount_synops.py      # recounting SynOps for saved networks
node tests/test_snn_port.js              # the website's arithmetic against the Python package
python tests/test_search_e2e.py          # a real search and option study through Ray, about 5 minutes
```

## Scoring the converted network

The network the chip runs is different from the floating-point network you
train. The chip uses 16-bit whole-number weights and whole-number thresholds,
its leak is a bit shift, it updates neurons in a fixed order, and it has no
batch norm. Each of these changes the outputs a little, and the training
accuracy doesn't show it.

So every trial is scored after it has been converted for the chip. Batch norm
is folded into the weights, weights and thresholds are rounded, and the
connection limits are checked. A trial that doesn't fit on the chip gets a
score of zero.

## Search space

The dataset sets the input channels, input size and number of classes. The
range of input sizes to try comes from those and the chip's 16,000 input
lines. Along with the layer sizes and the training recipe, the search samples
these options:

| option | values |
|---|---|
| pooling | none, average (folded into the next layer), or max (one OR neuron per window) |
| bias | folded into the threshold, or added by bias neurons that fire every step |
| head | flatten, or global average pooling |
| signed spikes | off, or each unit sends +1 or -1 using two chip neurons |
| bits per input value | 1 to 4, one input line per bit |
| tau (the leak) | fixed, learned per layer, or learned per channel, always a power of two |
| loss | spike count over the clip, or TET (a loss at every timestep) |
| augmentation | shifts, cutout, dropped events, and flips where a flip keeps the label |
| dropout between layers, firing-rate penalty | off or on |

The first `search.balanced_trials` trials give every option the same number of
tries, and after that Optuna picks. At the end, the top `search.finalists`
trials are retrained with `search.finalist_seeds` new seeds each, and the one
with the best mean validation accuracy is saved to `best_finalist.json`. To
train it again, run
`python main.py single -c <config> --from-best results/<run>/best_finalist.json`.

## Your own data

A dataset is Python code, so the config names the file that builds it.

```yaml
dataset:
  module: examples/cifar10_data.py
  factory: make_datasets
  root: ./data/cifar10
encoding:
  coding: levels     # levels, passthrough, poisson, temporal or direct
  T: 8
```

The factory returns a `DatasetBundle`, as in `examples/cifar10_data.py`. The
built-in datasets (`dvs128`, `cifar10`, `cifar100`, `mnist`, `fashion_mnist`)
don't need a module.

Event-camera data is already spikes. Still images need a coding, which decides
what the network gets at each timestep.

| coding | what it sends | use it for |
|---|---|---|
| `levels` | each value as a whole number from 0 to 2^B - 1 on B input lines, every step | still images (the default) |
| `passthrough` | resized events, as 1 bit for any event or B bits for the count | DVS and other event cameras |
| `poisson` | a random spike with probability equal to the brightness | still images, noisy when T is small |
| `temporal` | one spike per pixel, earlier for brighter pixels | the fewest spikes, but harder to train |
| `direct` | the raw value at every step | software only, since the chip's input lines carry spikes |

## SynOps

Every run counts synaptic operations (SynOps) per sample on real inputs. That
is the number of times a spike adds a weight to a neuron on the chip, and
papers on neuromorphic hardware report the same count. Energy also depends on
memory traffic and idle power, which SynOps don't count, and on an FPGA those
can be the bigger share.

To search for fewer SynOps, set an objective.

```yaml
objective:
  mode: pareto          # accuracy, constrained, weighted or pareto
  synops_budget: 2.0e6  # for constrained
```

`pareto` keeps every network that no other network beats on both accuracy and
SynOps.

## The website

The site is in `docs/` and is served by GitHub Pages. Its demos use arithmetic
ported from the Python package, and `tests/test_snn_port.js` checks the port.

| Page | Covers |
|---|---|
| [Home](docs/index.html) | what the project is and where it stands |
| [0. Why](docs/why.html) | why the project exists, starting from the energy cost of neural networks |
| [A. Neural networks](docs/basics.html) | neurons, layers, learning, convolutions and spiking neurons |
| [B. Data and testing](docs/data.html) | the event camera, frames, the train/validation/test split, cross-validation, augmentation |
| [C. Pipeline and search](docs/pipeline.html) | one trial from start to finish, then the search and what it has found |
| [D. Every setting](docs/settings.html) | each setting the search tries and how it changed accuracy |
| [E. Bit encoding](docs/bits.html) | sending a pixel's event count to the chip one bit per input line |
| [F. The chip's neuron](docs/neurons.html) | the update order, the leak and the threshold, and how training matches the chip |
| [G. Fitting the chip](docs/hardware.html) | layer sizes, connection limits, 16-bit weights, removing batch norm |
| [H. Results](docs/results.html) | the best networks so far and how much to trust the numbers |
| [Guide](docs/guide.html) | common questions such as "will my network fit?", with commands to run |
| [Glossary](docs/glossary.html) | every term in plain words |
| [Code reference](docs/reference.html) | every class and function, grouped by module |

To read it offline, open `docs/index.html`. It only uses the network for fonts.

## Layout

```
main.py                  launcher
configs/                 YAML run configurations
examples/                a user-supplied dataset, worked through
snnsearch/               the package (snnsearch/README.md describes every file)
docs/                    the website
tests/                   the tests, each runnable on its own
GUIDE.md                 how to use the tool, start to finish
tools/
  match_simplesim.py     run a trained network on HiAER-Spike's simpleSim or the FPGA and compare clip by clip
  fpga_diff.py           find where the FPGA's spikes depart from the simulator's
  replay_top.py          retrain the best N trials of a search
  build_cache.py         build the frame cache without a GPU
  hpo_analysis.py        which settings moved accuracy, corrected for many comparisons
  leaderboard_from_trials.py   rebuild a complete leaderboard from trials.jsonl
  read_ckpt.py           read a .pth file into numpy without torch
  checks/                check_env, check_static, train_and_verify
  analysis/              top_trials, factor_effects, per_subject, early_exit, recount_synops
  site/                  website tools: page checks, the glossary build
  archive/               Practice2.py, the single file the package was split from
```

## Dependencies

`summary` and `check` only need Python 3.9 or later. Training needs `torch` and
`spikingjelly`, and the search also needs `ray[tune]` and `optuna`. Install
torch first, or spikingjelly may pull in a different build of it.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install spikingjelly
pip install "pydantic<3" "ray[tune]" optuna
python tools/checks/check_env.py /path/to/dataset
```

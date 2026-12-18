# Light My Cells 2 • Virtual fluorescence staining

Can a single transmitted-light microscope image reveal where four fluorescent labels would light up? My Best Focus entry predicts fluorescence for the nucleus, mitochondria, actin and tubulin, even when the input is out of focus.

[Challenge](https://lightmycells2.grand-challenge.org/) · [V7 evaluation](https://lightmycells2.grand-challenge.org/evaluation/d2f3152d-de06-43f1-8d69-3f32a543e9cf/) · [Live mock leaderboard](https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/) · [V7 model](work/v7/model7.py) · [CPU inference](work/v7/release/runtime.py)

[![Seeing inside living cells without labels, by Deepak Jain. The V7 poster compares a phase-contrast image, predicted actin and measured fluorescence.](docs/figures/v7-poster.png)](docs/figures/v7-poster.pdf)

[Open the research poster (PDF)](docs/figures/v7-poster.pdf) · The actin example comes from a locally held-out field in Study 77. The panels use separate brightness scales to show spatial detail.

## Official Best Focus mock results

V7 ranked **28th of 77 submissions** in the December 17, 2026 snapshot at 16:32 Pacific. The leaderboard ranks each submission on 14 metrics, then averages those ranks. A lower mean position is better. The live standings can change.

[![Grand Challenge leaderboard filtered to deepujain, showing four submissions ranked 28th, 33rd, 46th and 53rd](docs/leaderboard/summary.png)](https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/)

| Entry | Rank | Mean position | Full screenshot |
|---|---:|---:|---|
| [V7](https://lightmycells2.grand-challenge.org/evaluation/d2f3152d-de06-43f1-8d69-3f32a543e9cf/) | 28 | 33.9 | [Page 3](docs/leaderboard/page-3.png) |
| [V5](https://lightmycells2.grand-challenge.org/evaluation/b7483941-c08f-48c3-a2b6-b99c8ea7ada5/) | 33 | 37.5 | [Page 4](docs/leaderboard/page-4.png) |
| [V4](https://lightmycells2.grand-challenge.org/evaluation/6f940634-7f66-4dcb-bd41-7a17fa86a000/) | 46 | 44.9 | [Page 5](docs/leaderboard/page-5.png) |
| [V3](https://lightmycells2.grand-challenge.org/evaluation/3112db55-184d-4d61-9338-7c21de66a4ba/) | 53 | 51.5 | [Page 6](docs/leaderboard/page-6.png) |

### What moved V7 up five places?

Actin correlation rose from **0.6154 to 0.6718**, moving from 53rd to 28th on that metric. V7 also gained 18 places on mitochondrial Euclidean distance. Tubulin correlation fell seven places. All five nucleus ranks stayed the same. V6 was evaluated locally only.

[![V5 and V7 ranks on the nine metrics that changed, with the largest gains in actin correlation and mitochondrial Euclidean distance](docs/figures/v7-ranks.png)](docs/figures/v7-ranks.pdf)

[Vector figure (PDF)](docs/figures/v7-ranks.pdf) · [All 14 official metrics (CSV)](outputs/Best-Focus-V7-Official.csv)

## Training and validation

Two runs started with the same weights and training inputs. Both learned from measured fluorescence. In the second run, a teacher model also saw a sharper view of the same cells and guided predictions from blurry inputs. At inference, V7 uses one image.

[![Training and validation losses and Pearson correlations for nucleus, mitochondria, actin and tubulin across 400 optimizer steps](docs/figures/v7-learning.png)](docs/figures/v7-learning.pdf)

[Vector figure (PDF)](docs/figures/v7-learning.pdf) · [Recorded steps (CSV)](outputs/V7-Learning.csv) · [Matplotlib source](work/v7/readme_plots.py)

**Training loss fell, but validation loss rose.** Both runs began at 0.8276 validation loss. At step 400, the teacher run reached 0.8488 and the direct run reached 0.8503. Panel A tracks the image prediction loss averaged between recordings. Panels B–F use two validation crops per study across nine studies.

### From crops to full images

The submitted model combines the teacher-guided run with V6 for actin and tubulin. It keeps V6 predictions for the nucleus and mitochondria. The training curves describe the individual runs, while the leaderboard evaluates the combined model on full images.

The local comparison covered 18 planes from eight studies held out of training. Actin and tubulin correlation improved, while actin structural similarity declined. These local measurements use different images from the official mock. The small sample limits how far the findings generalize.

[Full-image comparison](outputs/V7-Results.png) · [Per-study results](outputs/V7-Comparison.csv) · [Seven additional defocused fields](outputs/V7-Replication.csv) · [Sensitivity to study selection](outputs/V7-Sensitivity.csv)

## Try the code

Use Python 3.12. The tests run on CPU with synthetic inputs and the saved split metadata.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd work/v7 && python -m unittest -v test_v7)
(cd outputs/light-my-cells-starter && python -m unittest test_local)
```

Regenerate the training and rank plots, local comparison figures and sensitivity table from the recorded measurements without downloading microscopy images.

```sh
cd work/v7
python readme_plots.py
python charts.py
python sensitivity.py
```

## Training and deployment

This repository contains source, settings and measurements. Raw microscopy data, trained checkpoint binaries, ONNX graphs and Docker archives are excluded. The [training database](https://lightmycells2.grand-challenge.org/database/) and prior-stage artifacts are required for training. Many earlier scripts expect the original experiment directories, local caches and study manifests. The historical runs are not a one-command reproduction.

- [Starter through V3](outputs/light-my-cells-starter/) includes data preparation, focus selection, training, tiling and packaging.
- [First GPU experiments](work/brev-trial/) and [V4](work/top10/src/) cover crop sampling, scale and detail training.
- [V5](work/v5/src/) contains the attention backbone, multiscale objectives and ensemble selection.
- [V6](work/v6/src/) covers grouped validation and correction models.
- [V7](work/v7/) contains the paired-view experiment, model selection, export, and [offline checks](work/v7/release/offline_suite.py).

For V7, prepare the V6 raw planes, manifest and baseline predictions under `work/v6/src`, the V5 attention weights at `work/v5/records/attention/best.pt` and V6 corrections at `work/v6/src/candidate.json`. In a fresh experiment directory matching `work/v7`, run `data.py`, then `python train7.py paired 400 mps` and `python train7.py direct 400 mps`. Replace `mps` with `cuda` or `cpu` as appropriate. Run `infer7.py mps val` before `select7.py`. Keep the selection fixed when running `infer7.py mps unseen familiar` and `evaluate7.py`. Evaluation also needs the earlier V6 per-plane scores. The committed split and frozen settings document the submitted run.

The [release manifest](work/v7/release/bundle.json) records SHA-256 digests for all five graphs. With matching `attflat.onnx`, `v3.onnx`, `v4.onnx`, `whole.onnx` and `specialist.onnx` in `work/v7/release`, run the following from the repository root.

```sh
python work/v7/release/runtime.py --input case.ome.tiff --output predictions
docker build --platform linux/amd64 -t light-my-cells-2:v7 work/v7/release
```

The tested container produced 16 importable OME-TIFFs across four offline cases. The longest local case took 196 seconds on two CPUs with 6 GiB of memory. Timing depends on hardware and field size.

## Credits

Deepak Jain · [GitHub](https://github.com/deepujain)

Training data and evaluation are provided by the [Light My Cells 2 organizers and France BioImaging](https://lightmycells2.grand-challenge.org/database/). The poster uses false color and display scaling on images from Study 57, field 2267 and Study 77, field 2678. See the [challenge data terms (CC BY)](https://lightmycells2.grand-challenge.org/rules-and-policies/) and Kauffmann et al., [*2D Multimodal Image Collection for Fluorescence Prediction from Transmitted Light Microscopy*](https://doi.org/10.1038/s41597-026-07004-w).

The historical V5 benchmark includes a separate comparison with [GenCellPaint](https://github.com/trangle1302/lmc_GenCellPaint) and its [published weights](https://zenodo.org/records/23503019). Those reference weights are excluded from the submitted ensemble.

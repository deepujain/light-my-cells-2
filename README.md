# Light My Cells 2 • Virtual fluorescence staining

Can a single transmitted-light microscope image reveal where four fluorescent labels would light up? My Best Focus entry predicts the nucleus, mitochondria, actin and tubulin, including when the input is out of focus. Researchers normally use dyes and fluorescence illumination to see these structures. Comparing predictions with measured images helps identify when computational staining could reduce that exposure and where it still misses important detail.

[Challenge](https://lightmycells2.grand-challenge.org/) · [V7 evaluation](https://lightmycells2.grand-challenge.org/evaluation/d2f3152d-de06-43f1-8d69-3f32a543e9cf/) · [Live mock leaderboard](https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/) · [V7 model](work/v7/model7.py) · [CPU inference](work/v7/release/runtime.py)

## Official Best Focus mock results

On December 17, 2026 at 15:42 Pacific, V7 ranked **28th of 77 submissions**. The leaderboard averages the positions earned across 14 metrics. A lower mean position is better. These are mock results and the standings can change.

| Entry | Rank | Mean position |
|---|---:|---:|
| [V7](https://lightmycells2.grand-challenge.org/evaluation/d2f3152d-de06-43f1-8d69-3f32a543e9cf/) | 28 | 33.9 |
| [V5](https://lightmycells2.grand-challenge.org/evaluation/b7483941-c08f-48c3-a2b6-b99c8ea7ada5/) | 33 | 37.5 |
| [V4](https://lightmycells2.grand-challenge.org/evaluation/6f940634-7f66-4dcb-bd41-7a17fa86a000/) | 46 | 44.9 |
| [V3](https://lightmycells2.grand-challenge.org/evaluation/3112db55-184d-4d61-9338-7c21de66a4ba/) | 53 | 51.5 |

V7 gained 25 positions on actin correlation and 18 on mitochondrial Euclidean distance relative to V5. Tubulin correlation lost seven positions. [Compare the 14 official metrics](outputs/Best-Focus-V7-Official.csv). V6 was evaluated locally only.

## What changed

The V7 model learns to recognize focus and microscope type while predicting four fluorescence channels. One training run used a sharper image of the same cells as extra supervision. A second run learned directly from the fluorescence labels. Inference always uses one input plane. The selected model blends the new actin and tubulin outputs with V6 and keeps the V6 nucleus and mitochondria predictions.

The local comparison covered 18 planes from eight studies held out of training. Actin and tubulin correlation improved, while actin structural similarity declined. These local measurements use different images from the official mock. The small sample limits how far the findings generalize.

![Local V5, V6 and V7 comparison on eight held-out studies](outputs/V7-Results.png)

[Training curves](outputs/V7-Training.png) · [Per-study comparison](outputs/V7-Comparison.csv) · [Seven additional defocused fields](outputs/V7-Replication.csv) · [Sensitivity to study selection](outputs/V7-Sensitivity.csv)

## Try the code

Use Python 3.12. The tests run on CPU with synthetic inputs and the saved split metadata.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd work/v7 && python -m unittest -v test_v7)
(cd outputs/light-my-cells-starter && python -m unittest test_local)
```

Regenerate the local comparison figures and sensitivity table from the recorded measurements without downloading microscopy images.

```sh
cd work/v7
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

Training data and evaluation are provided by the [Light My Cells 2 organizers and France BioImaging](https://lightmycells2.grand-challenge.org/database/). See the [challenge policies](https://lightmycells2.grand-challenge.org/rules-and-policies/) for data use and attribution. The historical V5 benchmark includes a separate comparison with [GenCellPaint](https://github.com/trangle1302/lmc_GenCellPaint) and its [published weights](https://zenodo.org/records/23503019). Those reference weights are excluded from the submitted ensemble.

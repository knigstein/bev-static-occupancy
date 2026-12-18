# Reproducing the experiments

Run commands from the project root. There are three levels of verification. The included aggregate reports support the arithmetic checks. The source tests use synthetic or temporary examples, with one additional integration test when the dataset is present. Exact experiment replay requires the original competition inputs and model exports.

## 1. Validate the published measurements

```bash
python tools/verify_results.py
```

The expected full-validation control is 0.618116. The two candidates score 0.620328 and 0.620596 after calibration. Both return a negative release decision. The verifier checks the same arithmetic as the study using only counts. The paired uncertainty intervals are stored estimates. Recomputing them requires per-group predictions.

The archived JSON files under [results](../results/) contain historical field names. In the two full three-model reports, read each split's `ensemble_452530` for the raw ensemble and `candidate` for the reconstructed CPU control. Read `direct_comparison[split].calibrated` for the challenger. The top-level split field `base` describes the older two-model proxy. Calculating a gain against it would answer a different question.

## 2. Run source tests

Use Python 3.12 and an isolated environment. For the CPU analysis suite use the shorter installation in the [README](../README.md). The larger set of requirements includes the PyTorch training dependencies and figure generator. Pins record the local development environment. Package availability and GPU builds vary by platform.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python tools/plot_results.py
```

The project uses standalone training directories with local imports. Run a trainer as a script from the root. Run CPU experiments as modules. The root conftest isolates identically named model modules during test collection. The public snapshot passed 66 tests locally with one calibration test skipped because the private dataset was absent. CI runs the smaller CPU suite and aggregate checks. No GPU job starts during these checks.

## 3. Data-dependent replay

Obtain competition files through the authorized distribution channel. Keep each CSV and the relative paths it references intact. The CPU readers use the following layout.

```text
autonomy_yandex_dataset_train/info.csv
autonomy_yandex_dataset_val/info.csv
autonomy_yandex_dataset_test/info.csv
runs/lss_aidao/torch_hub/checkpoints/resnet50-0676ba61.pth
export_probs.zip
```

The last two entries are a frozen TorchVision ResNet-50 checkpoint and the historical prediction export. The local v2 reader expects ZIP_STORED outer entries named `lss_v2/val_probabilities.npz` and `lss_v2/test_probabilities_tta.npz`. The v2 validation reader accesses uncompressed NPY members by byte offset. Preserve the original NPZ compression and array layouts. A fresh archive can contain the two intact entries. The recovery utilities describe an earlier truncated export and are unnecessary for a complete export.

| Input outside the repository | Required contents |
|---|---|
| `~/Downloads/val_probabilities_v2.npz` | v2 `prob` float32, `grid`, `frame`, in CSV order |
| `~/Downloads/val_probabilities_v2_fb.npz` | FB `probs` float16 and `targets` |
| E2 validation NPZ | `prob` float16 and frame IDs or matching ground truth. The commands use a private path supplied via an environment variable |
| FB and E2 test NPZs | Each contains `prob` in the original test order. Test exports use flip averaging |

The standard grid shape is (N, 1, 188, 126). The FB validation export omits the singleton dimension in probabilities. N is 1,000 for validation and 2,000 for test. Preserve checkpoint provenance and file hashes. Duplicate all-unknown labels make label-only order checks ambiguous.

### Rebuild private caches

Visual feature extraction requires PyTorch and the checkpoint listed above. The following commands write to the ignored `cpu_bev/results/` directory. Several scripts refuse to overwrite prior outputs. Start with an empty cache for a new dataset version. Matching and feature extraction are much more expensive than the unit tests.

```bash
python -m cpu_bev.prepare
python -m cpu_bev.visual --split select
python -m cpu_bev.visual --split remaining
python -m cpu_bev.search --proxy-dir "$HOME/Downloads"
python -m cpu_bev.search --proxy-dir "$HOME/Downloads" --visual
python -m cpu_bev.candidates remaining
```

### Reproduce the final comparison

Set `E2_VAL` to the path of the verified E2 validation export. Use the same cached inputs across runs. The first command reproduces the proxy control, the next two evaluate the complete 45/25/30 blend, and the last two reproduce selection and full validation of the reweighted candidate.

```bash
export E2_VAL="$HOME/Downloads/val_probabilities.npz"
python -m cpu_bev.local_run mask --full
python -m cpu_bev.baseline_ablation --e2-val "$E2_VAL"
python -m cpu_bev.baseline_audit direct --disagreement --e2-val "$E2_VAL"
python -m cpu_bev.sweep_weights --e2-val "$E2_VAL"
python -m cpu_bev.validate_203050 --e2-val "$E2_VAL"
```

The correction stage fits on a seeded sample of 20% of known overlap cells. Full-validation estimates replace the overlap predictions with grouped out-of-fold predictions. Tuning uses selection, followed by a calibration sweep from 0.315 through 0.415 in steps of 0.005. A challenger must improve full-validation occupied IoU by at least 0.003 over the replayed control and improve audit IoU. The standalone `submit.py` implements an earlier route with a different validation report. Use the frozen experiment's own gate when reproducing the latest comparison.

### Optional historical test replay

This requires the verified v2 test export, both other test exports, the original unpacked 45/25/30 binary grids and archived submissions. The expected names appear in [baseline_audit.py](../cpu_bev/baseline_audit.py) and [reconstruct.py](../cpu_bev/reconstruct.py). Set `FB_TEST` and `E2_TEST` to the paths of the matching files. The correspondence index uses test images and training references. The replay compares the arrays in memory.

```bash
python -m cpu_bev.visual --split test
python -m cpu_bev.test_index
python -m cpu_bev.baseline_audit ensemble --fb-test "$FB_TEST" --e2-test "$E2_TEST"
python -m cpu_bev.baseline_audit replay
```

The published files include the [ensemble replay](../results/baseline_ensemble_replay.json) and [CPU replay](../results/baseline_replay.json) after removal of machine-specific paths. Separate access to the original archives is necessary to independently verify the logged hashes.

### Training branches

```bash
python lss_v2/train.py --help
python kaggle_fb_bev/train.py --help
python lss_v2_bda/train.py --help
python lss_v2_camhead/train.py --help
```

The v2 trainer accepts `--data-root`, `--output-dir` and `--stage`. Use a distinct output directory per run. Its validation stage fits the network. Its final stage uses train plus validation and is unsuitable for held-out validation claims. The 512 pilot assumes Kaggle paths. Depth distillation has a separate [configuration](../lss_v2_depth_distill/experiments.json), teacher-specific dependencies and a cache generation step. Some teacher code obtains external model weights or source code. Review upstream licenses and pin the exact revisions in the experiment log before running. Training recipes evolved during the study. The code snapshot and aggregate measurements alone cannot recover the exact private checkpoints.

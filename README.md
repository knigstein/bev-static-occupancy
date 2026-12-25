# BEV occupancy from four cameras

[Русский](README.ru.md)

Predict a 188 x 126 grid of static obstacles from four calibrated cameras. Each cell covers roughly 0.8 x 0.8 m.

**C83** - 61.6402 public, 62.5457 private.

![Public and private scores](lb.png)

- Project each cell into the cameras at five heights and select the view with the best ground resolution and coverage.
- Train a two-scale CNN to predict occupancy and label coverage. Average the original and mirrored predictions.
- Combine the CNN output, road texture and earlier maps. Rank edits separately for adding and removing obstacles.

## Run

```bash
pip install -r requirements.txt
python train_bev.py check
python train_bev.py train --root data
python train_bev.py predict --root data --split val
```

`check` uses synthetic inputs. Put the original `autonomy_yandex_dataset_train` and `autonomy_yandex_dataset_val` directories under `data/`.

`train` fits the inverse perspective mapping (IPM) network. We used 3,829 training frames selected with a boolean mask (`--keep`). By default the script uses all training frames.

The reported scores are for the full ensemble. Replaying it requires the original weights and intermediate maps. See `apply_ensemble` in [train_bev.py](train_bev.py) for the `--ensemble` format.

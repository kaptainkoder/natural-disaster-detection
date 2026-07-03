# Natural Disaster Detection — CNN classifier

VGG16 transfer-learning classifier that labels video frames as **cyclone / earthquake / flood / wildfire**, built as the model-research half of **[DRAMS](https://github.com/kaptainkoder/drams-disaster-relief)** — our 🥇 gold-winning **Smart India Hackathon 2020** project (Team NumeroUno).

## What's here

- `train.py` — fine-tunes VGG16 on a natural-disaster image dataset, using an LR-range finder plus cyclical learning rates for fast, stable convergence.
- `predict.py` — runs the trained model over a video with rolling prediction averaging (majority vote over a frame window) to kill single-frame false positives.
- `pyimagesearch/` — training utilities: `clr_callback.py` (cyclical LR), `learningratefinder.py`, `config.py`.
- `output/` — trained model (`natural_disaster.model/`, SavedModel format) and training curves (`training_plot.png`, `clr_plot.png`, `lrfind_plot.png`).

Try it on any disaster footage:

```bash
pip install -r requirements.txt   # TensorFlow 1.15 era — Python 3.6/3.7
python predict.py --input your_video.mp4 --output output/annotated.avi
```

(The original demo clip was removed from history for copyright reasons — bring your own video.)

## Provenance

Team research repo from Smart India Hackathon 2020, mirrored from our (now-private) team repository with commit authorship preserved — the commits here are my teammate Amrit's; my own detection commits (fire/flood models, streaming, MongoDB) live in the [DRAMS repo](https://github.com/kaptainkoder/drams-disaster-relief). The approach builds on PyImageSearch's natural-disaster detection tutorial, adapted for our DRAMS pipeline.

> **Status:** frozen at its 2020 state as a record of the project — not maintained.

# TBC-Net: Leakage-Free Deepfake Video Detection Benchmark

Official benchmark code, actor-disjoint dataset splits (`293` groups across `3,890` clips from FaceForensics++, Celeb-DF-v2, and DFDC), and evaluation logs for **TBC-Net**.

## Repository Contents
- `TBCNet_Benchmark.ipynb.ipynb`: End-to-end training, nested hyperparameter selection, 5-seed ablations, paired cluster-bootstrap tests, and figure generation.
- `actor_groups.csv`: Actor- and source-disjoint group assignments (`293` groups).
- `predictions_per_clip.csv`: Clip-level out-of-fold and cross-dataset prediction probabilities.
- `final_results.json` & `config.json`: Logged Protocol A/B metrics, statistical tests, and evaluation configuration.
- `requirements.txt`: Python environment dependencies.

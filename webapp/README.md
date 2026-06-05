# Hybrid QC-CNN Web Dashboard

Generate and view all experiment results in one local web page.

## Start

```powershell
python webapp/app.py --no-serve
python -m http.server 8050 --bind 127.0.0.1 --directory webapp
```

Then open:

```text
http://127.0.0.1:8050/index.html
```

## Refresh After New Results

After training or evaluation creates new files under `results/`, regenerate:

```powershell
python webapp/app.py --no-serve
```

Refresh the browser tab after regeneration.

## What It Shows

- Experiment summary cards
- Training loss and accuracy curves
- Evaluation metrics from `test_results.json`
- Generated images such as confusion matrices and training curves
- Checkpoint names, sizes, timestamps, and paths
- Full flattened experiment configuration

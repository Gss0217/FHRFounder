# FHR visualization demo

Download or clone the repository. From its root, run the following with Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, select **Example 1**, and click **运行预测** (Run prediction).
The waveform and its Grad-CAM are displayed on the same sample-index scale.
The browser loads Plotly from cdn.plot.ly and needs internet access for the charts.
The server runs locally. Example 1 is generated from a mathematical formula.
The included deterministic toy model illustrates the interface and Grad-CAM workflow.
Its scores have no clinical meaning. Research checkpoints and clinical recordings are
excluded from this release. The server does not save uploaded signals.

## Files

- `app.py` implements the local API, synthetic sample and demonstration model.
- `static/index.html` contains the interface.
- `requirements.txt` lists the Python dependencies.

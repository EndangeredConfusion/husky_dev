# Transformer inference assets

For the current 86 Field laptop simulation and live commands, see the [demo guide](../../docs/demo/README.md).


These four files are the matched model bundle previously deployed on Jetson:

| File | Purpose |
|---|---|
| `model.pt` | Trained checkpoint, approximately 20 MB |
| `config.json` | Model configuration |
| `ad_transformer.py` | Model architecture |
| `ad_online.py` | Online context, input preparation and normalization |

All four are tracked directly in Git. Do not mix them with another training run.
Hashes and the tested Jetson runtime are recorded in
[`model_manifest.json`](../../docs/transformer/model_manifest.json).

The GPU virtual environment is not included. Follow the
[deployment guide](../../docs/transformer/README.md) for setup. ROS launch files
default to `~/husky_ws/models/transformer`; if your checkout is `~/husky_dev`, pass
`model_dir:=$HOME/husky_dev/models/transformer`. The simulation runner finds this
directory relative to its repository, or accepts `--model-dir` explicitly.

Adding these files does not enable a robot controller.

# `metrics.jsonl` - training progress log

Training scripts append **one JSON object per line** to `<run_dir>/metrics.jsonl`. The VoxMorph
Training Lab tails this file to draw live charts, so it works for local runs and for files synced
from a remote GPU box.

```json
{"t": 1765580000.1, "step": 100, "epoch": 0, "lr": 0.0003, "loss": {"total": 1.23, "mel": 0.9, "adv": 0.2}}
{"t": 1765580100.4, "step": 500, "epoch": 1, "val": {"mel": 0.81, "cer": 0.21, "spk_sim": 0.74}}
{"t": 1765580101.0, "step": 500, "event": "checkpoint", "path": "ckpt/step_500.pt"}
{"t": 1765580999.0, "step": 12000, "event": "export", "path": "export/voice.vxm"}
{"t": 1765581000.0, "step": 12000, "event": "done"}
```

* `t` unix seconds, `step` global step (required on every line).
* `loss` / `val` - maps of scalar series; any keys, each key becomes a chart series.
* `event` - one of `start`, `checkpoint`, `export`, `done`, `error` (with `"message"`).
  `start` may carry `"config": {...}` with the full training configuration.

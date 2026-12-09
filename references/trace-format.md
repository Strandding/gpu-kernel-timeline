# Rendering paired timelines

Use Python 3.10+ and Matplotlib. The renderer reads interval files on a CPU. Capturing GPU events is a separate step covered in [capture.md](capture.md).

Normalize raw marks into CSV with these fields:

| Field | Interpretation |
| --- | --- |
| `arm,capture` | Backend ID and replay ID. Each replay contains the plotted intervals for one CTA. |
| `sm,cta` | SM and CTA identifiers within that replay. Include split or persistent work identity when required to isolate one logical work item. |
| `tile` | Integer logical tile consumed by the operation. Label a QK–PV pipeline's PV by its own tile index. |
| `worker,row` | Warp/warpgroup and logical display lane IDs. Use a shared lane vocabulary. A backend without a corresponding stage can leave its lane blank. |
| `operation,kind` | Short source-region name and color category. Default categories are `copy`, `shared`, `qk`, `pv`, `softmax`, `fp32`, `layout`, and `wait`. |
| `begin,end` | Integer timestamps in one unit and clock domain. Pair begin and end for each operation, preserving the raw stamps and probe map. |

One CSV row, using synthetic coordinates:

```csv
arm,capture,sm,cta,tile,worker,row,operation,kind,begin,end
a,rep0,7,83,234,c1,mma,QK submit,qk,101202,101460
```

Provide a JSON plot spec. JSON object key order defines panel, row, and sublane order. Provide one anchor interval per listed tile in each complete capture. List tiles in execution order. For a window comprising four intervals, list five tile boundaries. For cadence estimates use consecutive, equally sized logical tiles.

```json
{
  "title": "Matched prefill dependency timeline",
  "scope": "Fixed 32K replay, layer 24, single CTA per backend",
  "arms": {"a": "A · Fine-grained cache", "b": "B · Per-tensor cache"},
  "rows": {
    "load": "Global copy submission",
    "shared": "Shared-memory transform",
    "mma": "Tensor Core submission",
    "softmax": "Softmax / SFU + FP32",
    "math": "Score math / FP32",
    "layout": "Address / cast / pack",
    "wait": "Explicit dependency waits"
  },
  "workers": {"p": "producer", "c1": "consumer 1", "c2": "consumer 2"},
  "anchor": {"worker": "c1", "operation": "QK submit"},
  "tiles": [234, 233, 232, 231, 230],
  "note": "Software windows. Full-kernel probe impact: A +1.5%, B +0.1%."
}
```

Optional fields `unit`, `colors`, and `kinds` set the time unit, override category colors by key, and supply legend text by key. Use a descriptive `scope` and record actual probe impact in `note`. The example values are illustrative.

```bash
python scripts/plot_timeline.py intervals.csv spec.json --output overview
python scripts/plot_timeline.py intervals.csv spec.json --output zoom --tiles 233 232 --margin 300 --label-operations
```

Both commands produce PDF and PNG. The renderer checks interval order, CTA/SM scope, and anchor uniqueness, and selects the capture nearest the median per backend. It prints which capture was used and identifies incomplete captures. Save the spec, normalized intervals, and raw marks alongside the results so the selection and window can be reproduced.

With `--label-operations`, every visible bar gets an operation label. Narrow bars and labels shifted to make room use leader lines. The optional spec field `operation_labels` maps a raw operation to a shorter display name, for example `{"WGMMA PV ready": "Wait PV"}`. Keep the raw operation names in the CSV. If a lane is too crowded, select a shorter window or use shorter labels.

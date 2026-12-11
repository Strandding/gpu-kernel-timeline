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
a,rep0,7,83,234,c1,qk,QK submit,qk,101202,101460
```

Provide a JSON plot spec. JSON object key order defines panel, row, and sublane order. Provide one anchor interval per listed tile in each complete capture. List tiles in execution order. For a window comprising four intervals, list five tile boundaries. For cadence estimates use consecutive, equally sized logical tiles.

For a dependency-focused figure, prefer rows ordered by the observed stages of one logical tile, such as page lookup → K/V transfer and readiness → QK → score correction and softmax → P packing and handoff → PV. This lets the reader follow that tile diagonally. In a crowded zoom, consider emphasizing the focal tile while keeping neighboring tiles visible so overlap remains legible. Keep the measured horizontal positions and actual parallel branches. Row adjacency does not imply a dependency. A fixed worker or resource layout is fine when it makes a comparison clearer.

```json
{
  "title": "Matched prefill dependency timeline",
  "scope": "Fixed 32K replay, layer 24, single CTA per backend",
  "arms": {"a": "A · Fine-grained cache", "b": "B · Per-tensor cache"},
  "rows": {
    "load": "Global copy submission",
    "shared": "Shared-memory transform",
    "wait_kv": "Wait for K/V readiness",
    "qk": "QK submission",
    "math": "Score math / FP32",
    "softmax": "Softmax / SFU + FP32",
    "layout": "P cast / pack",
    "handoff": "Wait for P handoff",
    "pv": "PV submission"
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

## Submission and completion overlays

Use the same sublane for a launch and its matched readiness window. Draw a light solid bar for measured submission, a darker dashed interval in the same hue for possible in-flight work, and a point or tick for observed readiness. Keep explicit waits on their own row. Use a separate marker for a pending test when it narrows the completion bracket. The dashed interval can include queueing and time after hardware completion. Give the interval and any bracket their own labels.

For an [early-wait readiness estimate](capture.md#estimate-wgmma-readiness-with-an-early-wait-replay) projected onto the normal trace, start the dashed line at the end of the matching submission bar. End it at the estimated readiness point and use a hollow marker in the same color. Leave the normal wait bar at its measured position on the wait row. Label the hollow marker as an estimate from a separate replay. Save both replay IDs, their submit and wait marks, and the projected endpoint so the line length can be audited.

For an overview plus zoom, keep the same trace, row order, sublanes, and time origin. Shade the zoom interval in both panels, label the events that start and end it, and disclose different horizontal scales. If the zoom includes extra context, say so. Mark continuations outside the view with an arrow and label which endpoint is off-screen. If the trace lacks the endpoint, label that evidence gap at submission.

When the figure compares cycle length, show the next anchor for each worker and label the start-to-start interval. Keep the measured stages after the release on their own rows. If the first consumer use of a published tile falls after that cycle, extend the overview or provide a matched continuation on the same timebase. Show where the scale or data is actually consumed. Label material unprobed spans as unmeasured and preserve that distinction when interpreting idle time or critical-path exposure.

Before delivery, inspect the exported PDF or PNG at viewing size. Check the visible submissions in **each** panel against the matched raw marks or explicit endpoint labels. Label every visible solid and dashed segment with the operation and, where tiles are interleaved, its actual KV tile. Use leader lines for crowded or short segments. Check that the figure's legend distinguishes a possible in-flight interval, a completion bracket, and an observed readiness mark. The renderer's `--label-operations` covers source intervals; a custom overlay needs its own labels and pairing check.

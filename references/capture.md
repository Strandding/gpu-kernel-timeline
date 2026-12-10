# Capturing CUDA kernel dependencies

## Select equivalent logical work

Use a production trace or dispatch log to identify the kernel actually used. Nsight Systems locates launches, stream order, gaps, and whole-kernel duration. Nsight Compute can identify stall PCs, source, and instruction mix. A warp sample count measures sampling frequency. For the ordering within a CTA, use a source-instrumented replay.

Select a stable logical request, layer, Query span, and KV window. Numerical CTA IDs in two persistent kernels can map to different queries. A tile of 128 rows could represent 16 positions × 8 heads in one backend and 128 positions × 1 head in another. Record both spans and align on their shared logical start and head. Keep the Key tile window and mask context consistent. For split attention, record split identity and whether timing includes the merge.

## Mark software boundaries

Build an isolated copy of the exact production source and retain the actual dispatch. Use one stable leader per participating warp or warpgroup. Select a CTA and tile window before writing trace records. For a bounded trace, preallocate slots indexed by logical tile, worker, and event so the probes need no atomic append.

```cuda
struct Stamp {
    unsigned long long cycles;
    unsigned sm;
    unsigned valid;
};

__device__ inline void stamp(volatile Stamp* slot) {
    unsigned long long now;
    unsigned sm;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(now) :: "memory");
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    slot->cycles = now;
    slot->sm = sm;
    slot->valid = 1;
}
```

Synchronize the replay before reading slots. Validate that each interval's marks came from the same CTA and end follows begin. Treat `%clock64` as an SM-local timebase. For a cross-SM plot, obtain and validate a shared clock and state its units. A compiler clobber affects compiler ordering. Async completion still requires the kernel's real wait or barrier. Check SASS placement if a movement across a target instruction would change interpretation.

| Work | Probe points |
| --- | --- |
| K/V transfers | Mark page lookup, copy submission, and the consumer's readiness wait separately. Identify the actual copy mechanism, including TMA or `cp.async`. |
| QK and PV | Mark submission, intervening work, and explicit result wait separately. Map QK and PV to their own logical tiles. The latter can consume the preceding round's P. |
| Softmax and conversion | Record score scaling/correction, row-max reduction, exp/sum, probability scale/range protection, and cast/repack at the detail needed. Label mixed SFU/FP32 regions accordingly. |
| Synchronization | Name the dependency, such as readiness, slot reuse, or outstanding WGMMA. Separate the wait from neighboring arithmetic. |

A wait returning records when software observed readiness. Hardware can complete earlier. A bar between asynchronous submission and readiness is a software observation window. Blank space indicates a portion of the window with no plotted observation.

## Close the dependency chain

For a cycle or throughput diagnosis, choose a repeatable per-worker anchor, such as QK submission. Capture it in two consecutive iterations for every worker in the comparison. Add probes for work after result readiness and slot release up to the next anchor. For prefill this can include FP32 PV accumulation, P-range protection, FP8 conversion and packing, O rescaling, the next operand readiness check, and the next scheduler handoff. Derive the probe list from the dispatched branch.

If a producer becomes ready earlier, trace the first consumer use of that same logical tile. Follow both the metadata and the data if they are used at different points. For example, `V(232)` can first be consumed by folding its scale into `P(232)` and then by `PV(232)` in a later loop iteration. Match the buffer stage and barrier generation across workers. A producer wait can shrink while consumer cadence is unchanged.

## Pair submission and readiness

Inventory the submissions shown in each viewport before placing probes. Key each pair by replay, logical CTA work item and split where applicable, operation, and the KV tile actually used. Include the warpgroup for MMA. For copies with separate producer and consumer workers, follow the buffer, stage, and barrier phase. Nearby time or a common loop iteration is insufficient for pairing. For example, a round that submits QK for tile 233 can submit PV for tile 234 while the producer submits TMA for tile 231.

- **TMA.** Sample the correct barrier generation with an available nonblocking barrier test, such as `mbarrier.test_wait.parity` on Hopper. Timestamp around the test on an existing worker, then continue the original schedule. A pending sample and the first later ready sample bracket completion from the pending test's start to the ready test's end. With only a ready sample, retain the upper bound. For a path that transposes V in shared memory, identify raw TMA arrival and transposed V publication as separate events.
- **WGMMA.** Mark commit, entry to the original group wait, and its return. Associate the wait's completion guarantee with the actual outstanding group and the wait depth. If independent work delays that check, use the early-wait replay below to narrow the readiness window.

Probe every distinct operation and tile whose possible execution is drawn. If an endpoint is beyond the viewport, recover it from the same capture or extend capture coverage. Keep unobserved endpoints explicit. Measure overhead for the original binary and, where possible, for the instrumented binary with recording enabled and disabled. This separates code-generation changes from the cost of writing marks.

## Estimate WGMMA readiness with an early-wait replay

1. **Capture the normal schedule.** Record the end of submission after commit, the boundaries of the independent work of interest, and the original wait's entry and return. Use separate marks for subphases such as row max and exp/sum if the question concerns overlap with softmax.
2. **Add a selectable early wait.** Use the same instrumented binary for normal and early-wait modes when possible. On matching inputs and the same logical CTA, enable the extra wait for one warpgroup and one target operation at a time. Place it after the corresponding commit and before the independent work. The whole warpgroup must execute the wait uniformly. Only the elected timestamp writer needs to store marks. Use a wait depth that covers the target group. A `wgmma.wait_group<0>()` drains every outstanding committed group for that warpgroup, so verify which work it covers before attributing the return to one PV. Preserve the normal mode's original wait and synchronization.
3. **Measure relative to the matched submit.** Stamp immediately before and after the added wait. Sweep a few early offsets if needed, including a later wait to estimate the idle-wait and probe cost. When an early wait takes appreciably longer, entry and return constrain when the target became ready in that replay. Repeat each mode, retain the raw marks, and use a representative submit-end-to-return difference, such as the median of five replays. Report how the estimate was selected. Validate output and other returned state such as LSE against normal mode, and inspect SASS if placement or instruction order matters.
4. **Project the estimate onto the normal trace.** For each matching warpgroup and tile, add `early_wait_return - early_replay_submit_end` to `normal_replay_submit_end`. Keep the original wait at its measured coordinates. If the normal trace already confirms readiness earlier, use that observed bound. If the match is ambiguous or the replay materially changes the work leading to submission, show it separately.

The projected point is a readiness estimate from a perturbed replay. It does not expose when the Tensor Core started or finished. To argue that independent work began while the result was still pending, compare its normal start with an early probe that actually blocked and check that the histories match up to the probe. A projected line intersecting a source region alone cannot establish simultaneous Tensor Core and SFU execution.

## Validate numerics and runtime

- Use identical inputs and launch contracts for release, detailed, and sparse builds. Compare returned tensors and numerical state from each instrumented backend against its own release. Confirm the deployed kernel symbol and record build differences or forced dispatches.
- Keep warmup, cache regime, graph mode, and work fixed. Repeat with alternating order where possible. Report per-run timings or a range. If probes perturb timing, compare a traced binary with marks disabled to distinguish code-generation changes from active recording. An unchanged full-kernel time alone does not establish unperturbed timing on the observed CTA.
- For a cadence check, start with four marks per selected worker and tile, around QK submission and around its explicit wait. Use matched marking sites across backends. Inspect register use, spills, compiler warnings, or SASS if needed. Dense instrumentation can change WGMMA scheduling.
- For service replay, match scheduling signatures and generated work. Complete forward time, kernel-duration sums, and local CTA timings describe different scopes. Retain the raw data and select a representative steady-state capture for the display.

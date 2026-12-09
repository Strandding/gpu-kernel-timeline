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

## Validate numerics and runtime

- Use identical inputs and launch contracts for release, detailed, and sparse builds. Compare returned tensors and numerical state from each instrumented backend against its own release. Confirm the deployed kernel symbol and record build differences or forced dispatches.
- Keep warmup, cache regime, graph mode, and work fixed. Repeat with alternating order where possible. Report per-run timings or a range. If probes perturb timing, compare a traced binary with marks disabled to distinguish code-generation changes from active recording. An unchanged full-kernel time alone does not establish unperturbed timing on the observed CTA.
- For a cadence check, start with four marks per selected worker and tile, around QK submission and around its explicit wait. Use matched marking sites across backends. Inspect register use, spills, compiler warnings, or SASS if needed. Dense instrumentation can change WGMMA scheduling.
- For service replay, match scheduling signatures and generated work. Complete forward time, kernel-duration sums, and local CTA timings describe different scopes. Retain the raw data and select a representative steady-state capture for the display.

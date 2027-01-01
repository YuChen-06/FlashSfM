# AMD ROCm/HIP backend (experimental)

Measured on an AMD Radeon 780M (`gfx1103`, wave32) with ROCm 10.2.0,
HIP 7.17 and PyTorch 2.16.0+rocm10.2. The HIP backend builds and passes the
SfM regression suite; it is not yet at CUDA parity for every accuracy check.

## Build and test

```bash
HIP_ARCH=gfx1103 ./build_hip.sh
FLASHSFM_BACKEND=hip PYTHONPATH=. python tests/test_hip_sfm.py
FLASHSFM_BACKEND=hip PYTHONPATH=. python tests/test_hip_boundaries.py
```

The library is loaded only when `FLASHSFM_BACKEND=hip`; CUDA remains the
default. The build rejects non-wave32 architectures, and both GPU API entry
points reject wave64 devices at runtime.

## Validation summary (gfx1103, serial GPU runs)

- **Synthetic GT (14 views):** 14/14 registered, focal error < 0.2%, rotation
  error < 0.07 deg, 3/3 repeated runs pass.
- **Mip-NeRF 360 SfM-only benchmark (9 scenes × fastest/fine × 3 runs):**
  18/18 configurations, 54/54 timed runs, no failures. Aggregate AUC@1/@5 is
  88.98/97.73 (fastest) and 91.14/98.20 (fine), close to the upstream reference
  numbers (different GPU, not a same-host CUDA comparison). Fastest `bicycle`
  registers 193/194 views in 3/3 runs; the other configurations register all
  views. Peak sampled process RSS is 0.70-1.13 GiB.
- **Temple (16 views, GT focal 1520.4): FAIL (accuracy).** All 16 images
  register, but focal error and rotation error exceed the strict thresholds
  (e.g. clean-apply runs: focal +3.1% to +17.1%, rotation max 3.75–15.2 deg).
  The root cause is unproven without a same-host CUDA baseline.
- **Memory:** repeated in-process synthetic runs return PyTorch allocator
  cached blocks to 0 MiB after releasing results and `empty_cache()`. Direct
  HIP allocations and cached SIFT contexts are not covered by those counters.

See the repository's associated validation report/logs for per-scene numbers
and hardware details.

## Known limitations

- Only offline SfM is ported. The Gaussian trainer remains the CUDA InstantGS
  backend; `try_it.py` / photo-to-Gaussian scripts still need CUDA.
- HIP is wave32-only (gfx10xx/gfx11xx/gfx12xx).
- Temple accuracy is not yet reliable; Mip-NeRF 360 per-scene means are below
  the upstream CUDA results and run-to-run variance has not been fully
  characterized on a second AMD GPU.
- The frontend validates device focal tensors with host synchronizations in
  `two_view`; this is a small synchronization cost on the hot path.

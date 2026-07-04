# SSA-CPP — System Spectral Analysis Toolkit

A modern C++20 implementation of the *System Spectral Analysis* pipeline
(SRAD v2.0) for stationary and non-stationary signal analysis, following the
system-spectral-analysis paradigm associated with L. F. Chernogor.

The toolkit provides a reusable library, a full command-line application, and
dependency-free PNG figure export. It has **no third-party dependencies** — the
FFT, JSON parser and PNG encoder are all implemented in-tree.

## Features

- **Core data model** — `SamplingInfo`, `RealSignal`, `ComplexSignal`,
  `AnalyticSignal`, `TimeFrequencyMatrix`.
- **Input** — CSV real time-series reader and binary interleaved I/Q reader
  (`U8 / I8 / I16 / F32 / F64`) with DC removal and normalization.
- **Preprocessing** — peak/RMS/z-score normalizer, DC removal, polynomial
  detrender, FFT-based Hilbert transform and analytic-signal builder.
- **Generation** — tones, multi-tone, linear/quadratic/exponential chirps,
  Gaussian pulses, Morlet/Haar/Mexican-Hat atoms, Kravchenko–Rvachev atomic
  functions, and a multi-component `SignalComposer`.
- **Windows** — rectangular, Hann, Hamming, Blackman, Gaussian (energy-normalized).
- **Transforms** (`ITimeFrequencyTransform`):
  Gabor/STFT, Adaptive Fourier (Chernogor min-entropy window), Continuous
  Wavelet (Morlet/Haar/Mexican-Hat), Wigner–Ville, and the Cohen-class
  Choi–Williams and Born–Jordan distributions.
- **Synchrosqueezing** — optional frequency reassignment (FSST/WSST) for the
  STFT, adaptive-Fourier and wavelet transforms, sharpening ridges into thin
  instantaneous-frequency curves (enable with `--sst`).
- **Features** — energy marginals, ridge map / local maxima, instantaneous
  frequency, spectral centroid, bandwidth, time-frequency entropy and sparsity.
- **Digital filters** — direct-form **FIR** and transposed Direct-Form II **IIR**
  with user coefficients, plus adaptive **LMS/NLMS**, **RLS** and a scalar
  **Kalman** filter.
- **Export** — CSV, JSON, binary, `report.md`, and **PNG heatmaps**.

## Build

```bash
cmake --preset linux-release      # or: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build            # run the test suite (built-in + GoogleTest)
```

Requires a C++20 compiler and CMake ≥ 3.20. The test suite combines the
self-contained `ssa_tests` binary with a **GoogleTest** suite (`ssa_gtests`,
fetched automatically via `FetchContent`); every case is registered with CTest.
For a fully offline build, disable the GoogleTest suite with
`-DSSA_USE_GTEST=OFF`.

## CLI usage

Figures are always written as PNG heatmaps into a `Figures/` folder that is
**created inside the output directory given on the command line** (created
automatically if it does not exist). Pass `--no-figures` to disable.

```bash
# Generate a synthetic signal (+ signal figure)
ssa-cli generate --type linear-chirp --f0 20 --f1 400 --duration 2 --fs 2000 --out chirp.csv

# Full pipeline on a CSV signal -> results/ + results/Figures/
ssa-cli analyze --input chirp.csv --input-type csv-real --fs auto --all --out results

# Full pipeline on a raw I/Q dump
ssa-cli analyze --input rtl_dump.iq --input-type iq --iq-format u8 --fs 2048000 --all --out results

# A single transform
ssa-cli transform --input chirp.csv --input-type csv-real --method wigner-ville --out wvd.csv

# Synchrosqueezed transforms (sharper ridges) via --sst
ssa-cli transform --input chirp.csv --method wavelet-morlet --sst --out wsst.csv
ssa-cli analyze  --input chirp.csv --all --sst --out results_sst

# Digital filtering (FIR / IIR / LMS / RLS / Kalman) of a CSV signal
ssa-cli filter --input chirp.csv --type fir --b 0.25,0.5,0.25 --out fir.csv
ssa-cli filter --input chirp.csv --type iir --b 0.1 --a 1,-0.9 --out iir.csv
ssa-cli filter --input chirp.csv --type lms --taps 16 --mu 0.5 --nlms --out lms.csv
ssa-cli filter --input chirp.csv --type rls --taps 16 --lambda 0.99 --out rls.csv
ssa-cli filter --input chirp.csv --type kalman --q 1e-4 --r 1e-2 --out kalman.csv

# JSON-configured batch run
ssa-cli batch --config examples/analysis_config.json --out results

# Reference demonstration scenario (composite signal, all transforms)
ssa-cli demo --out results_demo
```

### Figure options

These apply to `analyze`, `transform`, `batch` and `demo`:

| Option | Values | Description |
|---|---|---|
| `--y-axis` | `frequency` (default), `period` | Plot frequency (Hz) or period (`T = 1/f`, seconds) on Y |
| `--y-scale` | `linear` (default), `log` | Linear or logarithmic Y axis |
| `--freq-unit` | `auto` (default), `hz`, `khz`, `mhz` | Frequency tick unit (period mode auto-scales s/ms/µs) |
| `--no-colorbar` | flag | Disable the per-panel colour bar |

```bash
# Logarithmic frequency axis with kHz ticks and a colour bar
ssa-cli analyze --input rtl_dump.iq --input-type iq --iq-format u8 --fs 2048000 \
        --all --y-scale log --freq-unit mhz --out results

# Period axis (seconds) instead of frequency, log-scaled
ssa-cli demo --out results_demo --y-axis period --y-scale log
```

Run `ssa-cli help` for the complete option list.

## Repository layout

```
include/ssa/{core,io,preprocessing,generation,windows,transforms,features,filters,pipeline,util}
src/...            # implementations mirroring the headers
apps/ssa-cli/      # command-line application
tests/             # built-in suite + tests/gtest/ GoogleTest suite
examples/          # sample JSON configuration
cmake/             # compiler options
```

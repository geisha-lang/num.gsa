# AGENTS.md — Architecture & Maintenance Rules (`num.gsa`)

Geisha-idiomatic CPU numerical arrays, BLAS/LAPACK linear algebra, NaN-aware statistics, and `.npy` I/O.

## Design Boundaries

- **CPU numerical layer only**: No reverse-mode autograd (belongs in `tensor.gsa`), no GPU shader/kernel compilation (belongs in `kernel.gsa`), no SQL/DataFrame relational engine (belongs in `tabular.gsa`).
- **Zero custom C code**: Keep all array kernels, sorting, statistics, and `.npy` parsing in pure Geisha (`ForeignPtr` / `ScopedPtr` / `std.simd`). Use direct `extern noalloc` bindings + `[[target.native.when]]` in `geisha.toml` for platform BLAS/LAPACK.
- **Geisha Taste**:
  - Zero `Mk*` constructor prefixes; use single-constructor record shorthands (`Cholesky`, `Eigh`, `Svd`, `Lstsq`, `NpyHeader`).
  - No silent broadcasting or silent `NaN` swallowing on singular/non-SPD systems: return `Result _ NumErr`.
  - Keep `NdArray a` strictly immutable; isolate in-place writes to `MutNdArray a`.
  - Always check NaN via `isNan64` / `isNan32` (`!(x == x)`), never `x != x`.

## Verification

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 geisha check
MACOSX_DEPLOYMENT_TARGET=14.0 geisha verify
MACOSX_DEPLOYMENT_TARGET=14.0 geisha test
```

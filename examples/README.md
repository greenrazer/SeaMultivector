# Example timings

Lower is better. Bold is fastest in the row.

## By backend

Choose with `--backend cpu|simd|gpu`. The last column is the fastest non-GA method each example measures.

| Example | Measured | Cpu | Simd | Gpu | Cpu + rayon | Simd + rayon | Fastest other way |
|---|---|---:|---:|---:|---:|---:|---|
| [apollonius](apollonius.rs) | per problem | 200 ns | 206 ns | 175 ns | 198 ns | 198 ns | **70 ns**, elimination |
| [derivatives](derivatives.rs) | 2048 points | 205 ms | 183 ms | **106 ms** | 130 ms | 122 ms | 862 ms, finite differences |
| [inversion](inversion.rs) | per sphere | 10.9 ns | 11.3 ns | 0.19 ns¹ | 11.3 ns | 11.1 ns | 3.24 ns, formula |
| [kaleidoscope](kaleidoscope.rs) | 1M points | 347 ms | 304 ms | 376 ms | 322 ms | 334 ms | **52 ms**, by hand |
| [mother](mother.rs) | per sample | 37.0 ns | 36.7 ns | 48.4 ns | 38.1 ns | 37.4 ns | **6.0 ns**, 4 × 4 matrices |
| [paths](paths.rs) | k = 18 | **703 ms** | 731 ms | 1.3 s | 698 ms | 710 ms | ~21 days, colour coding |
| [quadrics](quadrics.rs) | 2.07M rays | 2.78 s | **2.76 s** | 3.41 s | 2.82 s | 2.79 s | — |
| [relativity](relativity.rs) | 409,600 rays | 4.10 ms | 4.13 ms | 5.65 ms | 4.29 ms | 4.33 ms | **3.24 ms**, 4 × 4 matrices |
| [skeleton](skeleton.rs) | 480k compositions | 3.78 ms | 2.11 ms | **0.80 ms** | 2.16 ms | 2.38 ms | 2.55 ms, glam |
| [tesseracts](tesseracts.rs) | per composition | 26.3 ns | 18.6 ns | **2.7 ns** | 8.3 ns | 7.3 ns | 8.2 ns, 4 × 5 matrices |

¹ Probably doesn't wait for the GPU to finish.

## One value at a time

These work on single values, so they have no backend to choose.

| Example | Measured | Seagrass | Fastest other way |
|---|---|---:|---:|
| [rigid_bodies](rigid_bodies.rs) | one step in 2D | 1.4 µs | **0.04 µs**, matrices, rotation only |
| | one step in 3D | 1.9 µs | **0.10 µs**, matrices, rotation only |
| | one step in 4D | 3.2 µs | **0.15 µs**, matrices, rotation only |
| [robot_arm](robot_arm.rs) | solving six angles | 5.6 µs | **0.83 µs**, nalgebra `Isometry3` |
| [fuel_tank](fuel_tank.rs) | per sample, with the search for a broken sensor | 26 µs | **0.16 µs**, normal equations, one fit |
| [orbits](orbits.rs) | one place at a given time | 0.90 µs | **0.22 µs**, ellipse formulas |
| [echoes](echoes.rs) | locate one source from six matched arrivals | 5.70 µs | **0.016 µs**, 3D normal equations |
| [skewers](skewers.rs) | find the crossings for four wires | 2.83 µs | **0.26 µs**, 3D plane intersections |

The last two rows are medians of three release runs and exclude rendering. For `echoes`, both methods use the same fixed microphone positions and start after echo matching. For `skewers`, both methods cover the same sweep through two, one and zero solutions.

## By library

One CPU thread, same kernel and size. n/a: algebra not supported. ≈: extrapolated.

| Example | Seagrass | clifford (Rust) | geometric_algebra | ultraviolet | klein (C++) | ganja.js | kingdon (Py) | clifford (Py) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| apollonius | **200 ns** | 2.0 µs | n/a | n/a | n/a | 2.3 µs | 284 ns | 1.4 µs |
| derivatives | **205 ms** | ≈ 17 min | n/a | n/a | n/a | ≈ 83 min | 1.8 s | n/a |
| inversion | **10.9 ns** | 42.6 ns | n/a | n/a | n/a | 6.0 µs | 233 ns | 2.0 µs |
| kaleidoscope | 347 ms | **68 ms** | 110 ms | n/a | n/a | 489 ms | 727 ms | 5.4 s |
| mother | **37 ns** | ≈ 348 µs | n/a | n/a | n/a | ≈ 1.2 ms | 2.2 µs | ≈ 7.5 µs |
| paths | **703 ms** | 14.4 s | n/a | n/a | n/a | 13.9 s | 10.6 s | n/a |
| quadrics (one fit) | **0.15 ms** | 169 ms | n/a | n/a | n/a | 5.6 ms | 92 ms | timeout |
| relativity | 4.10 ms | 7.78 ms | n/a | n/a | n/a | 89.5 ms | **2.18 ms** | 157 ms |
| skeleton | 3.78 ms | 5.49 ms | 5.1 ms | 4.95 ms | **2.44 ms** | 39.1 ms | 6.13 ms | 94 ms |
| tesseracts | **26.3 ns** | 1.1 µs | n/a | n/a | n/a | 519 ns | 58.6 ns | 367 ns |

g3 doesn't build, so it's left out.

## Setup

AMD Ryzen 9 5900X, RTX 3090, Windows 11, release builds, single runs (±10%).

```text
cargo run --release --features simd,gpu,[rayon] --example <name> -- --backend cpu|simd|gpu
```

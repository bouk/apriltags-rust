# apriltags-rust

AprilTag detection in Rust (crate `apriltag`). This is a port of the
detection part of the AprilTag C library, from the `faster3` branch of
[BuildMonumental/apriltag](https://github.com/BuildMonumental/apriltag/tree/faster3).
The port came by way of a port to [Goose](https://github.com/aardappel/goose),
and it keeps the design of that port. Pose estimation is not included.

- All detector parameters of the C library are available.
- The output is identical to the C library, bit for bit: ids, hamming,
  decision margin, center, corners and homography, and the number of quad
  candidates. `test/run.sh` and `bench/compare.sh` check this. The
  reference is the C library compiled with `-ffp-contract=off`. A C build
  that contracts `a * b + c` into FMA instructions (the gcc default) gives
  different last bits in some coordinates.
- It has base, AVX2 and AVX-512 versions of its hot loops, selected at
  run time, and it uses worker threads.
- It needs Rust 1.100 or later: the arrays of a frame use the `Allocator`
  API (`Vec<T, &Stack>`), which that release made stable.
- It needs a Unix system (`mmap`). The SIMD versions are for x86-64; other
  processors run the base version. On aarch64 the compiler vectorizes the
  base version with NEON, and the run-length encoding has a NEON path.

## Use

```rust
let mut td = apriltag::Detector::new();
td.nthreads = 4;
td.add_family(apriltag::tag36h11(), 2);

// Gray pixels, one byte each, rows `stride` bytes apart.
td.detect(&pixels, width, height, stride);
for d in &td.detections {
    println!("{} {} {} {}", td.family_name(d), d.id, d.c[0], d.c[1]);
}
```

`examples/minimal.rs` is a complete program. `src/bin/apriltag_demo.rs` is
a port of the C `apriltag_demo`, with the same options.

### Detector

| Field | Default | Description |
|---|---|---|
| `nthreads` | 1 | Threads to use. 1 runs everything on the calling thread. |
| `quad_decimate` | 2.0 | Find quads on an image decimated by this factor (1.5 or an integer). Corners are refined on the full image. |
| `quad_sigma` | 0.0 | Gaussian blur of the decimated image (sigma). A negative value sharpens. |
| `refine_edges` | true | Refine the quad edges on the full-resolution image. |
| `decode_sharpening` | 0.25 | How much to sharpen the sampled bits before decoding. |
| `debug` | false | Write `debug_preprocess.pnm` and `debug_threshold.pnm`. |
| `qtp.min_cluster_pixels` | 24 | Reject quads with fewer boundary points. |
| `qtp.max_nmaxima` | 10 | Corner candidates to examine per cluster. |
| `qtp.cos_critical_rad` | cos(10°) | Reject quads with corners that are almost straight. |
| `qtp.max_line_fit_mse` | 10.0 | Reject quads where a line fit has a larger mean squared error. |
| `qtp.min_white_black_diff` | 5 | Tiles with less contrast are not thresholded. |
| `qtp.deglitch` | false | Apply a morphological open/close to the thresholded image. |

### Functions

| Function | Description |
|---|---|
| `Detector::new()` | A detector with the default parameters and no family. |
| `add_family(fam, bits_corrected) -> bool` | Add a family. `bits_corrected` is 0 to 3. Returns false for a bad value, or if 16 families are already added. |
| `clear_families()` | Remove all families. |
| `detect(pixels, width, height, stride)` | Detect tags. The result replaces `detections`. |
| `detect_image(&GrayImage)` | The same, for an image that owns its pixels. |
| `family_name(&Detection) -> &str` | The name of the family of a detection. |
| `shutdown()` | Stop the worker threads. They start again on the next `detect`. |
| `read_pnm(path, &mut im) -> bool`, `decode_pnm(data, &mut im) -> bool` | Read a binary PGM or PPM (color becomes gray as in the C library). |
| `write_pgm(path, pixels, width, height) -> bool` | Write a PGM. |
| `family_by_name(name) -> Option<Family>` | Find a built-in family by name. |

Families: `tag16h5`, `tag25h9`, `tag36h10`, `tag36h11`, `tagCircle21h7`,
`tagCircle49h12`, `tagCustom48h12`, `tagStandard41h12`, `tagStandard52h13`.
For your own family, fill a `Family` struct.

A `Detection` has `family` (index in the order of `add_family`), `id`,
`hamming`, `decision_margin`, the homography `h` (3x3, row major), the
center `c` and the corners `p` (counter-clockwise from tag coordinate
(-1, -1)). The detections are in the same order as in the C library.
`nquads` is the number of quad candidates and `timing` holds the time for
each stage, in seconds. With `nthreads > 1` the fit jobs also refine,
sample and look up their quads, so `fit_quads` includes that work and
`decode` holds only making the detections.

### Notes

- **Input.** `detect` never changes the input pixels. (The C library blurs
  the input in place when `quad_decimate` is 1 and `quad_sigma` is not 0.)
- **Threads.** The worker pool starts on the first `detect` with
  `nthreads > 1` and stays alive between frames.
- **Output with threads.** As in the C library, the output depends on
  `nthreads` (the union-find and the cluster table follow the C task
  split). It does not depend on timing: the same image and `nthreads`
  always give the same result. The C library with real threads does not
  have this property: its tasks race, and two runs can give different
  results. The reference for `nthreads > 1` is therefore the C library
  with its tasks run one after the other, in task order.
- **SIMD level.** `APRILTAG_SIMD=0` (base) or `1` (AVX2) selects a lower
  level for tests. Rust does not contract `a * b + c`, so all levels give
  the same bits.

## Build and test

```sh
cargo build --release
cargo test --release
test/run.sh                                   # 18 cases against C output in test/golden
bench/compare.sh <refdump> target/release/apriltag_demo   # 64 cases against a C build
```

`refdump` is `bench/refdump.c`, built against the C library with
`-march=native -ffp-contract=off`. In the C library's
`common/workerpool.c`, make `workerpool_run` always call
`workerpool_run_single` for this build (see the note on threads above).

`target/release/apriltag_demo -q -t <n> -i 10 --timing bench/images/synth_*.pgm`
prints the ms per image and the time of each stage.

## Memory: data stacks

Goose has no heap. Each dynamic value is on a data stack: a region of
2 GB of address space that the system commits on use. Growth moves the top
of the stack, and the end of a scope puts the top back. `src/stack.rs`
gives the same to Rust collections through the `Allocator` trait:

- `Stack` is one such region (`mmap` with `MAP_NORESERVE`). Where the
  system gives no region, it uses chunks from the global allocator.
- `allocate` moves the top up. `deallocate` of the top block moves it
  down: Rust drops locals in reverse order, so a scope gives its memory
  back as it ends. When the last block is released, the stack is empty.
- `grow` of the top block moves the top only. The data does not move.
- `Stacks` is the set of stacks of one thread (8 lanes). The code selects
  the lane: lane 0 for scratch arrays of a known size, one lane for each
  array that grows while other arrays are allocated.

Each thread (the caller's, through the `Detector`, and each worker) has its
own `Stacks`. After the first frames, the arrays of a frame need no call
to the system allocator, and each frame uses the same pages again. The
detector keeps three large buffers between frames in plain `Vec`s, and the
pool keeps its shared buffers.

## Performance

AMD EPYC Genoa (AVX-512), 16 cores, ms per image: the median of 5 runs of
10 iterations each, with the runs of the two programs in turns. Goose
port: clang 21. Rust: 1.100, the default portable build (no `target-cpu`).
Only the synthetic images are in this repository.

| Images | Threads | Goose port | Rust | Rust vs Goose |
|---|---|---|---|---|
| 10 synthetic, 1920x1080 | 1 | 13.15 | 12.51 | −5% |
| 10 synthetic, 1920x1080 | 4 | 4.07 | 3.83 | −6% |
| 10 synthetic, 1920x1080 | 8 | 2.40 | 2.24 | −6% |
| 10 synthetic, 1920x1080 | 16 | 1.80 | 1.58 | −12% |
| 3 photos, 799x533 | 1 | 1.72 | 1.66 | −4% |
| 3 photos, 799x533 | 4 | 0.82 | 0.67 | −18% |
| 3 photos, 799x533 | 8 | 0.62 | 0.52 | −18% |
| 3 photos, 799x533 | 16 | 0.74 | 0.55 | −27% |
| 2 photos, 3088x2064 | 1 | 13.92 | 12.87 | −8% |
| 2 photos, 3088x2064 | 4 | 4.72 | 4.27 | −10% |
| 2 photos, 3088x2064 | 8 | 2.73 | 2.45 | −10% |
| 2 photos, 3088x2064 | 16 | 2.10 | 1.88 | −11% |
| 1 photo, 3088x2064, tagStandard52h13 | 1 | 20.51 | 19.31 | −6% |
| 1 photo, 3088x2064, tagStandard52h13 | 4 | 6.50 | 5.93 | −9% |
| 1 photo, 3088x2064, tagStandard52h13 | 8 | 3.98 | 3.67 | −8% |
| 1 photo, 3088x2064, tagStandard52h13 | 16 | 3.05 | 2.78 | −9% |

The values change by approximately 5% between runs. The table is from
before the bucket sort of the cluster keys, which made the quad fit stage
4-7% faster at 1 thread.

## License

BSD 2-Clause, the license of the AprilTag C library (see `LICENSE`).

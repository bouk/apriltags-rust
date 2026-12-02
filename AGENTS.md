# Agent instructions

A Rust port of AprilTag detection (C library, `faster3` branch; crate
`apriltag`, Rust 1.100 or later). The output must stay bit-identical to
the C library. Read README.md first.

## Build

`cargo build --release`. The build and
`cargo clippy --release --all-targets` must have zero warnings. Format
with `cargo fmt`.

## Verify

Do these after each change:

1. `cargo test --release` and `test/run.sh` (C output in `test/golden`).
   Also run `test/run.sh` with `APRILTAG_SIMD=0` and `APRILTAG_SIMD=1`
   (the base and AVX2 versions), and with `target/debug/apriltag_demo`:
   the debug build checks the indices of the unchecked loads and stores
   (`at`, `set` in `src/simd.rs`).
2. `bench/compare.sh <refdump> target/release/apriltag_demo` (64 cases)
   against a C build made with `-march=native -ffp-contract=off`. It also
   compares the number of quad candidates: the golden files do not. The
   golden cases do not cover all inputs, so always run this for a change
   to the run, union-find or cluster code.

Do not use a C build with FP contraction (the gcc default) as the
reference: FMA changes the last bits.

The reference C build must run its worker tasks in order: in
`common/workerpool.c`, make `workerpool_run` always call
`workerpool_run_single`. With real threads the C tasks race, and the C
output changes from run to run.

`--hex-detections` and `--hex` take a file name. Always give it: in
`--hex-detections test/images/*.pgm`, the first image becomes the output
file, and the program writes over it.

To make new golden files, build `bench/refdump.c` against the C library
and run it for each line in `test/cases.txt` with `--hex`.

## Benchmark

`target/release/apriltag_demo -q -t <n> -i 10 --timing bench/images/synth_*.pgm`
prints the ms per image and the time of each stage. Run it 3 times or
more: the noise is approximately 5%.

## Rules

- Frame arrays go on the data stacks (`src/stack.rs`): `Vec<T, &Stack>`
  from `filled`, `with_cap` or `Vec::new_in`. Do not use the global
  allocator in `detect` or in a task. An array that grows while other
  arrays are allocated needs its own lane of `Stacks`, or the capacity up
  front: only the top block of a stack grows in place.
- A function that `simd_fn!` defines gets the instruction set of its
  version only for code that is inlined: mark its helpers
  `#[inline(always)]`.
- The number of union-find tasks and the cluster hash size must follow
  the C library's task split for the thread count: they decide the
  representatives and the cluster order. The job sizes of the other
  stages are free.
- The key sort of a cluster must give exactly the order of the C merge
  sort, including the order of keys with equal angles. Test any change to
  it against `keysort4` on all clusters of the bench images. Clusters of
  `RADIX_MIN` points or more use `bucket_sort` (`src/quads.rs`), with
  `keysort_blocks` as the fallback.
- Use `unsafe` only where a measurement shows that the safe form is
  slower. Loops with indices that the compiler can prove from the slice
  lengths use plain indexing (make slices of the exact length first).
  The unchecked loads and stores that stay are at indices from data: the
  radix scatter, the run-length encoding, `emit_row`, the union-find,
  the gradient gather and the edge refinement gather. Bounds checks on
  all of them cost 17% in the threshold stage, 12% in decode and 5% in
  the quad fit. A safe `pt_of_bits` and a saturating cast in `ctrunc`
  were not kept (hot paths, no gain to remove them). A build that fuses
  `a * b + c` into FMA gave no gain (within the noise), so the code has
  none and the output stays bit-identical.
- Results must not depend on which thread does a job, or in which order
  results arrive: merge them by job index.

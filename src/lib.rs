//! AprilTag detection: a Rust port of the detection part of the AprilTag C
//! library (`faster3` branch), by way of a port to Goose. The output is
//! identical to that library's, bit for bit.
//!
//! ```no_run
//! let mut td = apriltag::Detector::new();
//! td.nthreads = 4;
//! td.add_family(apriltag::tag36h11(), 2);
//! # let (pixels, width, height, stride) = (vec![0u8; 64], 8, 8, 8);
//! // Gray pixels, one byte each, rows `stride` bytes apart.
//! td.detect(&pixels, width, height, stride);
//! for d in &td.detections {
//!     println!("{} {} {} {}", td.family_name(d), d.id, d.c[0], d.c[1]);
//! }
//! ```
//!
//! The arrays of a frame are on data stacks in the style of Goose
//! ([`stack`]), built on the `Allocator` API that Rust 1.100 made stable.
// The comparisons keep the form of the C library (`!(a < b)` is true for
// NaN), and the loops keep the index form of the Goose source.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::chunks_exact_to_as_chunks,
    clippy::needless_bool,
    clippy::needless_late_init,
    clippy::int_plus_one,
    clippy::manual_range_contains,
    clippy::collapsible_else_if,
    clippy::type_complexity
)]

mod clusters;
mod decode;
mod detector;
mod families;
mod image;
mod pool;
mod quads;
mod simd;
pub mod stack;
mod threshold;
mod types;
mod unionfind;

pub use detector::Detector;
pub use families::*;
pub use image::{GrayImage, decode_pnm, read_pnm, write_pgm};
pub use types::{Detection, Family, QuadThreshParams, Timing};

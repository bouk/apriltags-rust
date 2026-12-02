//! Shared types.

use std::borrow::Cow;

/// A tag family: the code words and the bit layout of a tag.
#[derive(Clone, Debug)]
pub struct Family {
    pub name: String,
    pub codes: Cow<'static, [u64]>,
    pub nbits: i32,
    pub h: i32,
    pub width_at_border: i32,
    pub total_width: i32,
    pub reversed_border: bool,
    /// The bit locations, in tag coordinates, most significant bit first.
    pub bit_x: Vec<i32>,
    pub bit_y: Vec<i32>,
}

/// Parameters of the quad detection stage. The defaults are those of the
/// C library.
#[derive(Clone, Copy, Debug)]
pub struct QuadThreshParams {
    /// Reject quads with fewer than this many boundary points.
    pub min_cluster_pixels: i32,
    /// How many corner candidates to consider when segmenting a cluster.
    pub max_nmaxima: i32,
    /// Not used by the detector; kept for parity with the C library.
    pub critical_rad: f32,
    /// Reject quads whose corners are close to straight (cos of the angle).
    pub cos_critical_rad: f32,
    /// Reject quads where a line fit has a mean squared error above this.
    pub max_line_fit_mse: f32,
    /// Tiles with less contrast than this are not thresholded.
    pub min_white_black_diff: i32,
    /// Apply a morphological open/close to the thresholded image.
    pub deglitch: bool,
}

impl Default for QuadThreshParams {
    fn default() -> Self {
        QuadThreshParams {
            min_cluster_pixels: 24,
            max_nmaxima: 10,
            critical_rad: 0.0,
            cos_critical_rad: (10.0 * std::f64::consts::PI / 180.0).cos() as f32,
            max_line_fit_mse: 10.0,
            min_white_black_diff: 5,
            deglitch: false,
        }
    }
}

/// One detected tag. `family` is the index of the family in the detector,
/// in the order the families were added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub family: i32,
    pub id: i32,
    pub hamming: i32,
    pub decision_margin: f32,
    /// The 3x3 homography (row major) from tag coordinates ([-1, 1]) to
    /// image pixels.
    pub h: [f64; 9],
    /// The center of the tag, in pixels.
    pub c: [f64; 2],
    /// The corners, counter-clockwise, starting at tag coordinate (-1, -1).
    pub p: [[f64; 2]; 4],
}

/// Time spent in each stage of the last detection, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub decimate: f64,
    pub blur: f64,
    pub threshold: f64,
    pub unionfind: f64,
    pub clusters: f64,
    pub fit_quads: f64,
    pub decode: f64,
    pub reconcile: f64,
    pub total: f64,
}

/// A row run of equal thresholded pixels. `end` is inclusive.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Run {
    pub start: u16,
    pub end: u16,
    pub v: u8,
}

/// A union-find node: its parent, and for a root the size of the tree.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UfNode {
    pub parent: u32,
    pub size: u32,
}

/// A boundary point between a black and a white pixel. The coordinates
/// are twice the actual value.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Pt {
    pub x: u16,
    pub y: u16,
    pub gx: i16,
    pub gy: i16,
}

/// The Pt with these bytes (x, y, gx, gy in 16-bit parts, low first).
#[inline(always)]
pub(crate) fn pt_of_bits(v: u64) -> Pt {
    // SAFETY: Pt is 8 bytes of integers.
    unsafe { std::mem::transmute::<[u8; 8], Pt>(v.to_le_bytes()) }
}

/// A quad candidate.
#[derive(Clone, Copy, Default)]
pub(crate) struct Quad {
    pub p: [[f32; 2]; 4],
    pub reversed_border: bool,
    pub h: [f64; 9],
}

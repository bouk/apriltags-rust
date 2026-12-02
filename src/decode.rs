//! Tag decoding: edge refinement, homography, bit sampling, code lookup,
//! and the removal of overlapping detections.
//! The arithmetic mirrors the C library's AVX2 build bit for bit.

use crate::simd::{at, prefetch, set, simd_fn};
use crate::stack::{SVec, Stack, filled};
use crate::types::{Detection, Family, Quad};

/// C's (int) conversion of a double on x86-64: truncation, with
/// INT_MIN for NaN and values out of range.
#[inline(always)]
fn ctrunc(x: f64) -> i64 {
    if x > -2147483649.0 && x < 2147483648.0 {
        // SAFETY: x is finite and in the range of i64.
        return unsafe { x.to_int_unchecked::<i64>() };
    }
    -2147483648
}

// ---------------------------------------------------------------------
// Quick decode: the codes are split into 4 chunks; a code within the
// maximum hamming distance matches the received code exactly in at least
// one chunk. Each chunk has a table of the code ids per chunk value.

#[derive(Clone, Copy)]
pub(crate) struct QuickDecode {
    maxhamming: u32,
    chunk_size: usize,
    capacity: usize,
    // where this family's tables start in the detector's arrays
    off_base: usize,
    ids_base: usize,
}

/// The quick decode tables of all families of a detector.
#[derive(Default)]
pub(crate) struct QdTables {
    pub offsets: Vec<u32>,
    pub ids: Vec<u16>,
    /// the code of each entry of ids
    pub codes: Vec<u64>,
}

pub(crate) fn quick_decode_init(fam: &Family, maxhamming: u32, t: &mut QdTables) -> QuickDecode {
    let nbits = fam.nbits as usize;
    let ncodes = fam.codes.len();
    let chunk_size = nbits.div_ceil(4);
    let capacity = 1usize << chunk_size;
    let mask = (capacity - 1) as u64;
    let qd = QuickDecode { maxhamming, chunk_size, capacity, off_base: t.offsets.len(), ids_base: t.ids.len() };
    t.offsets.resize(t.offsets.len() + 4 * (capacity + 1), 0);
    t.ids.resize(t.ids.len() + 4 * ncodes, 0);
    t.codes.resize(t.codes.len() + 4 * ncodes, 0);
    let off = &mut t.offsets[qd.off_base..];
    let idv = &mut t.ids[qd.ids_base..];
    let cv = &mut t.codes[qd.ids_base..];
    for &code in fam.codes.iter() {
        for j in 0..4 {
            let val = ((code >> (j * chunk_size)) & mask) as usize;
            off[j * (capacity + 1) + val + 1] += 1;
        }
    }
    for j in 0..4 {
        for v in 0..capacity {
            off[j * (capacity + 1) + v + 1] += off[j * (capacity + 1) + v];
        }
    }
    let mut cursor = off.to_vec();
    for (i, &code) in fam.codes.iter().enumerate() {
        for j in 0..4 {
            let val = ((code >> (j * chunk_size)) & mask) as usize;
            let c = j * (capacity + 1) + val;
            idv[j * ncodes + cursor[c] as usize] = i as u16;
            cv[j * ncodes + cursor[c] as usize] = code;
            cursor[c] += 1;
        }
    }
    qd
}

/// Rotate a code by 90 degrees.
fn rotate90(w0: u64, nbits: u32) -> u64 {
    let mut p = nbits;
    let mut l = 0;
    if nbits % 4 == 1 {
        p = nbits - 1;
        l = 1;
    }
    let w = ((w0 >> l) << (p / 4 + l)) | (w0 >> (3 * p / 4 + l) << l) | (w0 & l as u64);
    if nbits >= 64 { w } else { w & ((1u64 << nbits) - 1) }
}

/// What a lookup needs of a family.
#[derive(Clone, Copy)]
pub(crate) struct FamLookup {
    pub qd: QuickDecode,
    pub ncodes: usize,
    pub nbits: u32,
}

/// A code lookup in one u32: the id, the hamming distance (255: no match)
/// and the rotation.
#[inline(always)]
fn pack_lookup(id: u32, hamming: u32, rotation: u32) -> u32 {
    id | hamming << 16 | rotation << 24
}

#[inline(always)]
pub(crate) fn unpack_lookup(v: u32) -> (i32, i32, i32) {
    ((v & 0xffff) as i32, ((v >> 16) & 0xff) as i32, (v >> 24) as i32)
}

/// Look up a received code: the id, hamming distance and rotation
/// (pack_lookup), with hamming 255 when nothing matches.
fn quick_decode_codeword(lk: &FamLookup, t: &QdTables, rcode0: u64) -> u32 {
    let qd = &lk.qd;
    let mut rcode = rcode0;
    let mask = (qd.capacity - 1) as u64;
    for ridx in 0..4 {
        for i in 0..4 {
            let val = ((rcode >> (i * qd.chunk_size)) & mask) as usize;
            let ob = qd.off_base + i * (qd.capacity + 1) + val;
            let base = qd.ids_base + i * lk.ncodes;
            let start = base + t.offsets[ob] as usize;
            let end = base + t.offsets[ob + 1] as usize;
            // the codes of a chunk value are next to each other
            for j in start..end {
                let hamming = (t.codes[j] ^ rcode).count_ones();
                if hamming <= qd.maxhamming {
                    return pack_lookup(t.ids[j] as u32, hamming, ridx);
                }
            }
        }
        rcode = rotate90(rcode, lk.nbits);
    }
    pack_lookup(65535, 255, 0)
}

// ---------------------------------------------------------------------
// Homography.

/// The homography from the four correspondences (tag x, tag y, image x,
/// image y). None when the system is singular.
fn homography_compute2(c: &[[f64; 4]; 4]) -> Option<[f64; 9]> {
    let mut a = [0.0f64; 72];
    for i in 0..4 {
        let r0 = 18 * i;
        let r1 = r0 + 9;
        a[r0] = c[i][0];
        a[r0 + 1] = c[i][1];
        a[r0 + 2] = 1.0;
        a[r0 + 6] = -c[i][0] * c[i][2];
        a[r0 + 7] = -c[i][1] * c[i][2];
        a[r0 + 8] = c[i][2];
        a[r1 + 3] = c[i][0];
        a[r1 + 4] = c[i][1];
        a[r1 + 5] = 1.0;
        a[r1 + 6] = -c[i][0] * c[i][3];
        a[r1 + 7] = -c[i][1] * c[i][3];
        a[r1 + 8] = c[i][3];
    }
    for col in 0..8 {
        let mut max_val = 0.0;
        let mut max_idx = usize::MAX;
        for row in col..8 {
            let v = a[row * 9 + col].abs();
            if v > max_val {
                max_val = v;
                max_idx = row;
            }
        }
        if max_idx == usize::MAX {
            return None;
        }
        if max_val < 1e-10 {
            return None;
        }
        if max_idx != col {
            for i in col..9 {
                a.swap(col * 9 + i, max_idx * 9 + i);
            }
        }
        for i in col + 1..8 {
            let f = a[i * 9 + col] / a[col * 9 + col];
            a[i * 9 + col] = 0.0;
            for j in col + 1..9 {
                a[i * 9 + j] -= f * a[col * 9 + j];
            }
        }
    }
    for col in (0..8).rev() {
        let mut sum = 0.0;
        for i in col + 1..8 {
            sum += a[col * 9 + i] * a[i * 9 + 8];
        }
        a[col * 9 + 8] = (a[col * 9 + 8] - sum) / a[col * 9 + col];
    }
    Some([a[8], a[17], a[26], a[35], a[44], a[53], a[62], a[71], 1.0])
}

/// Is the 3x3 matrix invertible by the C library's PLU decomposition?
fn matd_invertible(m: &[f64; 9]) -> bool {
    let mut lu = *m;
    for j in 0..3 {
        for i in 0..3 {
            let kmax = i.min(j);
            let mut acc = 0.0;
            for k in 0..kmax {
                acc += lu[i * 3 + k] * lu[k * 3 + j];
            }
            lu[i * 3 + j] -= acc;
        }
        let mut p = j;
        for i in j + 1..3 {
            if lu[i * 3 + j].abs() > lu[p * 3 + j].abs() {
                p = i;
            }
        }
        if p != j {
            for k in 0..3 {
                lu.swap(p * 3 + k, j * 3 + k);
            }
        }
        let lujj = lu[j * 3 + j];
        if lujj.abs() < 1e-8 {
            return false;
        }
        if lujj != 0.0 {
            let inv = 1.0 / lujj;
            for i in j + 1..3 {
                lu[i * 3 + j] *= inv;
            }
        }
    }
    true
}

fn quad_update_homography(q: &mut Quad) -> bool {
    let mut corr = [[0.0f64; 4]; 4];
    for i in 0..4 {
        corr[i][0] = if i == 0 || i == 3 { -1.0 } else { 1.0 };
        corr[i][1] = if i == 0 || i == 1 { -1.0 } else { 1.0 };
        corr[i][2] = q.p[i][0] as f64;
        corr[i][3] = q.p[i][1] as f64;
    }
    let Some(h) = homography_compute2(&corr) else { return false };
    q.h = h;
    matd_invertible(&h)
}

#[inline(always)]
fn homography_project(h: &[f64; 9], x: f64, y: f64) -> (f64, f64) {
    let xx = h[0] * x + h[1] * y + h[2];
    let yy = h[3] * x + h[4] * y + h[5];
    let zz = h[6] * x + h[7] * y + h[8];
    (xx / zz, yy / zz)
}

// ---------------------------------------------------------------------
// Bit sampling.

/// The gray value model intensity = C0*x + C1*y + C2, fit by least squares.
#[derive(Default)]
struct GrayModel {
    a: [f64; 9],
    b: [f64; 3],
    c: [f64; 3],
}

impl GrayModel {
    #[inline(always)]
    fn add(&mut self, x: f64, y: f64, gray: f64) {
        self.a[0] += x * x;
        self.a[1] += x * y;
        self.a[2] += x;
        self.a[4] += y * y;
        self.a[5] += y;
        self.a[8] += 1.0;
        self.b[0] += x * gray;
        self.b[1] += y * gray;
        self.b[2] += gray;
    }

    /// mat33_sym_solve: Cholesky, lower triangular inverse, two products.
    #[inline(always)]
    fn solve(&mut self) {
        let a = self.a;
        let mut l = [0.0f64; 9];
        l[0] = a[0].sqrt();
        l[3] = a[1] / l[0];
        l[6] = a[2] / l[0];
        l[4] = (a[4] - l[3] * l[3]).sqrt();
        l[7] = (a[5] - l[3] * l[6]) / l[4];
        l[8] = (a[8] - l[6] * l[6] - l[7] * l[7]).sqrt();
        let mut m = [0.0f64; 9];
        m[0] = 1.0 / l[0];
        m[3] = -l[3] * m[0] / l[4];
        m[4] = 1.0 / l[4];
        m[6] = (-l[6] * m[0] - l[7] * m[3]) / l[8];
        m[7] = -l[7] * m[4] / l[8];
        m[8] = 1.0 / l[8];
        let b = self.b;
        let t0 = m[0] * b[0];
        let t1 = m[3] * b[0] + m[4] * b[1];
        let t2 = m[6] * b[0] + m[7] * b[1] + m[8] * b[2];
        self.c[0] = m[0] * t0 + m[3] * t1 + m[6] * t2;
        self.c[1] = m[4] * t1 + m[7] * t2;
        self.c[2] = m[8] * t2;
    }
}

/// A gray image of w x h pixels, rows s bytes apart.
#[derive(Clone, Copy)]
pub(crate) struct ImView {
    pub w: usize,
    pub h: usize,
    pub s: usize,
}

/// The bilinear value at (px, py), or -1.0 outside the image.
#[inline(always)]
fn value_for_pixel(im: &[u8], v: &ImView, px: f64, py: f64) -> f64 {
    let x1 = ctrunc((px - 0.5).floor());
    let x2 = ctrunc((px - 0.5).ceil());
    let x = px - 0.5 - x1 as f64;
    let y1 = ctrunc((py - 0.5).floor());
    let y2 = ctrunc((py - 0.5).ceil());
    let y = py - 0.5 - y1 as f64;
    if x1 < 0 || x2 >= v.w as i64 || y1 < 0 || y2 >= v.h as i64 {
        return -1.0;
    }
    let r1 = y1 as usize * v.s;
    let r2 = y2 as usize * v.s;
    let c1 = x1 as usize;
    let c2 = x2 as usize;
    im[r1 + c1] as f64 * (1.0 - x) * (1.0 - y) + im[r1 + c2] as f64 * x * (1.0 - y) + im[r2 + c1] as f64 * (1.0 - x) * y + im[r2 + c2] as f64 * x * y
}

/// What quad_sample needs of a family.
#[derive(Clone, Copy)]
pub(crate) struct FamGeom {
    wab: i32,
    total_width: i32,
    nbits: usize,
    pub reversed_border: bool,
    bit_x: [i32; 64],
    bit_y: [i32; 64],
}

pub(crate) fn fam_geom(fam: &Family) -> FamGeom {
    let mut g = FamGeom {
        wab: fam.width_at_border,
        total_width: fam.total_width,
        nbits: fam.nbits as usize,
        reversed_border: fam.reversed_border,
        bit_x: [0; 64],
        bit_y: [0; 64],
    };
    g.bit_x[..g.nbits].copy_from_slice(&fam.bit_x[..g.nbits]);
    g.bit_y[..g.nbits].copy_from_slice(&fam.bit_y[..g.nbits]);
    g
}

/// The scratch that quad_sample needs for these families.
pub(crate) fn sample_scratch_size(geoms: &[FamGeom]) -> usize {
    let tw = geoms.iter().map(|g| g.total_width.max(1) as usize).max().unwrap_or(1);
    2 * tw * tw
}

/// The border sample lines of quad_sample, 5 values each:
/// { x0, y0, dx, dy, white }.
#[inline(always)]
fn border_patterns(wab: i32) -> [f32; 40] {
    let hi = (wab as f64 + 0.5) as f32;
    let lo = (wab as f64 - 0.5) as f32;
    [
        -0.5, 0.5, 0.0, 1.0, 1.0, //
        0.5, 0.5, 0.0, 1.0, 0.0, //
        hi, 0.5, 0.0, 1.0, 1.0, //
        lo, 0.5, 0.0, 1.0, 0.0, //
        0.5, -0.5, 1.0, 0.0, 1.0, //
        0.5, 0.5, 1.0, 0.0, 0.0, //
        0.5, hi, 1.0, 0.0, 1.0, //
        0.5, lo, 1.0, 0.0, 0.0,
    ]
}

/// C's fmin of two floats widened to double.
#[inline(always)]
fn fmin(a: f32, b: f32) -> f64 {
    let x = a as f64;
    let y = b as f64;
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x < y { x } else { y }
}

simd_fn! {
    /// Sample the bits of one quad for one family: the decision margin and
    /// the code read, or None if the border has the wrong polarity.
    /// `values` is scratch of sample_scratch_size entries.
    fn quad_sample(fam: &FamGeom, decode_sharpening: f64, im: &[u8], v: &ImView, q: &Quad, values: &mut [f64]) -> Option<(f32, u64)> {
        let w = v.w as i64;
        let h = v.h as i64;
        let wab = fam.wab;
        let wabf = wab as f32;
        let patterns = border_patterns(wab);
        let mut white = GrayModel::default();
        let mut black = GrayModel::default();
        let hm = &q.h;
        for pi in 0..8 {
            let is_white = patterns[pi * 5 + 4] != 0.0;
            for i in 0..wab {
                let tagx01 = ((patterns[pi * 5] + i as f32 * patterns[pi * 5 + 2]) / wabf) as f64;
                let tagy01 = ((patterns[pi * 5 + 1] + i as f32 * patterns[pi * 5 + 3]) / wabf) as f64;
                let tagx = 2.0 * (tagx01 - 0.5);
                let tagy = 2.0 * (tagy01 - 0.5);
                let pzz = hm[6] * tagx + hm[7] * tagy + hm[8];
                let px = (hm[0] * tagx + hm[1] * tagy + hm[2]) / pzz;
                let py = (hm[3] * tagx + hm[4] * tagy + hm[5]) / pzz;
                let ix = ctrunc(px);
                let iy = ctrunc(py);
                if ix < 0 || iy < 0 || ix >= w || iy >= h {
                    continue;
                }
                let val = im[iy as usize * v.s + ix as usize] as f64;
                if is_white {
                    white.add(tagx, tagy, val);
                } else {
                    black.add(tagx, tagy, val);
                }
            }
        }
        if wab > 1 {
            white.solve();
            black.solve();
        } else {
            white.solve();
            black.c[0] = 0.0;
            black.c[1] = 0.0;
            black.c[2] = black.b[2] / 4.0;
        }
        let wi = white.c[0] * 0.0 + white.c[1] * 0.0 + white.c[2];
        let bi = black.c[0] * 0.0 + black.c[1] * 0.0 + black.c[2];
        if (wi - bi < 0.0) != fam.reversed_border {
            return None;
        }

        let tw = fam.total_width as usize;
        let (vals, sharp) = values[..2 * tw * tw].split_at_mut(tw * tw);
        vals.fill(0.0);
        let min_coord = (wab - fam.total_width) / 2;
        let nbits = fam.nbits;
        for i in 0..nbits {
            let bity = fam.bit_y[i];
            let bitx = fam.bit_x[i];
            let tagx01 = (bitx as f64 + 0.5) / wab as f64;
            let tagy01 = (bity as f64 + 0.5) / wab as f64;
            let tagx = 2.0 * (tagx01 - 0.5);
            let tagy = 2.0 * (tagy01 - 0.5);
            let zz = hm[6] * tagx + hm[7] * tagy + hm[8];
            let px = (hm[0] * tagx + hm[1] * tagy + hm[2]) / zz;
            let py = (hm[3] * tagx + hm[4] * tagy + hm[5]) / zz;
            let val = value_for_pixel(im, v, px, py);
            if val == -1.0 {
                continue;
            }
            let thresh = ((black.c[0] * tagx + black.c[1] * tagy + black.c[2]) + (white.c[0] * tagx + white.c[1] * tagy + white.c[2])) / 2.0;
            vals[tw * (bity - min_coord) as usize + (bitx - min_coord) as usize] = val - thresh;
        }

        // sharpen with the kernel {0,-1,0; -1,4,-1; 0,-1,0}, in the C
        // library's tap order (zero taps add nothing)
        for y in 0..tw {
            for x in 0..tw {
                let mut acc = 0.0;
                if y > 0 {
                    acc += -vals[(y - 1) * tw + x];
                }
                if x > 0 {
                    acc += -vals[y * tw + x - 1];
                }
                acc += vals[y * tw + x] * 4.0;
                if x + 1 < tw {
                    acc += -vals[y * tw + x + 1];
                }
                if y + 1 < tw {
                    acc += -vals[(y + 1) * tw + x];
                }
                sharp[y * tw + x] = acc;
            }
        }
        for (v, &s) in vals.iter_mut().zip(sharp.iter()) {
            *v += decode_sharpening * s;
        }

        let mut black_score: f32 = 0.0;
        let mut white_score: f32 = 0.0;
        let mut black_count: f32 = 1.0;
        let mut white_count: f32 = 1.0;
        let mut rcode: u64 = 0;
        for i in 0..nbits {
            let bity = fam.bit_y[i];
            let bitx = fam.bit_x[i];
            rcode <<= 1;
            let v = vals[(bity - min_coord) as usize * tw + (bitx - min_coord) as usize];
            if v > 0.0 {
                white_score = (white_score as f64 + v) as f32;
                white_count += 1.0;
                rcode |= 1;
            } else {
                black_score = (black_score as f64 - v) as f32;
                black_count += 1.0;
            }
        }
        let margin = fmin(white_score / white_count, black_score / black_count) as f32;
        Some((margin, rcode))
    }
}

// ---------------------------------------------------------------------
// Edge refinement: move each edge to the strongest gradient along its
// normal, sampled in the full-resolution image.

#[inline(always)]
fn bilinear1(im: &[u8], s: usize, xi: i64, yi: i64, a: f64, b: f64) -> f64 {
    let i = yi as usize * s + xi as usize;
    (1.0 - a) * (1.0 - b) * im[i] as f64 + a * (1.0 - b) * im[i + 1] as f64 + (1.0 - a) * b * im[i + s] as f64 + a * b * im[i + s + 1] as f64
}

/// The 2x2 pixels at i, in the order (0,0), (1,0), (0,1), (1,1), or zeros
/// if they are not all in the image.
#[inline(always)]
fn pixels_at(im: &[u8], s: usize, i: usize) -> [f64; 4] {
    if i.wrapping_add(s + 1) < im.len() && i < im.len() {
        // SAFETY: i + s + 1 is in the image, and so are the three smaller indices.
        return unsafe { [at(im, i) as f64, at(im, i + 1) as f64, at(im, i + s) as f64, at(im, i + s + 1) as f64] };
    }
    [0.0; 4]
}

/// Both sample points inside the image: (int)x in [0, w-1) for both
/// coordinates, without branches.
#[inline(always)]
fn in_box(x1: f64, y1: f64, x2: f64, y2: f64, wl: f64, hl: f64) -> bool {
    (x1 > -1.0) & (x1 < wl) & (y1 > -1.0) & (y1 < hl) & (x2 > -1.0) & (x2 < wl) & (y2 > -1.0) & (y2 < hl)
}

/// An integral double in [0, 2^31) as an integer: 2^52 added to it puts
/// it in the low bits.
#[inline(always)]
fn low_int(t: f64) -> usize {
    ((t + 4503599627370496.0).to_bits() & 0xffffffff) as usize
}

/// trunc(x) clamped to [0, tmax], NaN giving 0, as an integer.
#[inline(always)]
fn index_of(t: f64, tmax: f64) -> usize {
    let c = if t >= 0.0 { t } else { 0.0 };
    let c2 = if c <= tmax { c } else { tmax };
    low_int(c2)
}

/// The weight of one step: (g2 - g1)^2, or 0.0 where a sample point is
/// outside the image or g1 < g2. Arithmetic as in the C library's AVX2
/// lanes.
#[inline(always)]
fn lane_weight(im: &[u8], s: usize, x0: f64, y0: f64, nx: f64, ny: f64, n: f64, wl: f64, hl: f64, wmax: f64, hmax: f64) -> f64 {
    let x1 = x0 + (n + 1.0) * nx - 0.5;
    let y1 = y0 + (n + 1.0) * ny - 0.5;
    let x2 = x0 + (n - 1.0) * nx - 0.5;
    let y2 = y0 + (n - 1.0) * ny - 0.5;
    let ok = in_box(x1, y1, x2, y2, wl, hl);
    let tx1 = x1.trunc();
    let ty1 = y1.trunc();
    let tx2 = x2.trunc();
    let ty2 = y2.trunc();
    let p = pixels_at(im, s, index_of(ty1, hmax) * s + index_of(tx1, wmax));
    let q = pixels_at(im, s, index_of(ty2, hmax) * s + index_of(tx2, wmax));
    let a1 = x1 - tx1;
    let b1 = y1 - ty1;
    let a2 = x2 - tx2;
    let b2 = y2 - ty2;
    let na1 = 1.0 - a1;
    let nb1 = 1.0 - b1;
    let na2 = 1.0 - a2;
    let nb2 = 1.0 - b2;
    let g1 = ((na1 * nb1) * p[0] + (a1 * nb1) * p[1]) + ((na1 * b1) * p[2] + (a1 * b1) * p[3]);
    let g2 = ((na2 * nb2) * q[0] + (a2 * nb2) * q[1]) + ((na2 * b2) * q[2] + (a2 * b2) * q[3]);
    let d = g2 - g1;
    if ok && !(g1 < g2) { d * d } else { 0.0 }
}

/// The scratch of refine_edges for one decimation factor: n = vsteps
/// steps of a search line, and m = n + 8 sample points.
pub(crate) struct RefineBuf<'a> {
    range: i64,
    max_steps: usize,
    vsteps: usize,
    /// the weight of each step
    wgt: SVec<'a, f64>,
    /// each step's n = -range + 0.25 * k
    ns: SVec<'a, f64>,
    /// the offset of each sample point: -range - 1 + 0.25 * j
    mjt: SVec<'a, f64>,
    fa: SVec<'a, f64>,
    fb: SVec<'a, f64>,
    g: SVec<'a, f64>,
    idx: SVec<'a, usize>,
    pk: SVec<'a, u32>,
}

impl<'a> RefineBuf<'a> {
    pub fn new(st: &'a Stack, quad_decimate: f32) -> Self {
        let range = (quad_decimate + 1.0) as i64;
        let max_steps = (2 * 4 * range + 1).max(0) as usize;
        let n = max_steps - max_steps % 4;
        let m = n + 8;
        let rf = -range as f64;
        let mut ns = filled(st, n, 0.0);
        for (k, v) in ns.iter_mut().enumerate() {
            *v = rf + 0.25 * k as f64;
        }
        let rm = rf - 1.0;
        let mut mjt = filled(st, m, 0.0);
        for (j, v) in mjt.iter_mut().enumerate() {
            *v = rm + 0.25 * j as f64;
        }
        RefineBuf {
            range,
            max_steps,
            vsteps: n,
            wgt: filled(st, n, 0.0),
            ns,
            mjt,
            fa: filled(st, m, 0.0),
            fb: filled(st, m, 0.0),
            g: filled(st, m, 0.0),
            idx: filled(st, m, 0),
            pk: filled(st, m, 0),
        }
    }
}

/// The weights of steps 0..n-1 of one sample point, all inside the image,
/// into buf.wgt. Same arithmetic as lane_weight, step by step, so the
/// loops vectorize apart from the pixel loads.
///
/// The second point of step k, x0 + (n - 1) * nx - 0.5, is the first
/// point of step k - 8: n - 1 and (n - 2) + 1 are the same multiple of
/// 0.25, exactly. So the bilinear values of the points
/// x0 + (rf - 1 + 0.25 * j) * nx - 0.5, j in 0..n+8, give g1 (j = k + 8)
/// and g2 (j = k) of every step: n + 8 values instead of 2n.
#[inline(always)]
fn refine_batch(im: &[u8], s: usize, x0: f64, y0: f64, nx: f64, ny: f64, buf: &mut RefineBuf) {
    let n = buf.vsteps;
    let m = n + 8;
    let (wgt, mjt, fa, fb, g, idx, pk) =
        (&mut buf.wgt[..n], &buf.mjt[..m], &mut buf.fa[..m], &mut buf.fb[..m], &mut buf.g[..m], &mut buf.idx[..m], &mut buf.pk[..m]);
    for j in 0..m {
        let mj = mjt[j];
        let x = x0 + mj * nx - 0.5;
        let y = y0 + mj * ny - 0.5;
        let tx = x.trunc();
        let ty = y.trunc();
        fa[j] = x - tx;
        fb[j] = y - ty;
        idx[j] = low_int(ty).wrapping_mul(s).wrapping_add(low_int(tx));
    }
    // the four pixels in one u32: (0,0), (1,0), (0,1) and (1,1) in bytes 0 to 3
    if im.len() > s + 1 {
        // 0 <= i < lim, so i + s + 1 < im.len
        let lim = im.len() - 1 - s;
        let p = im.as_ptr();
        for j in 0..m {
            let i = idx[j];
            pk[j] = if i < lim {
                // SAFETY: bytes i, i + 1, i + s and i + s + 1 are in the image.
                unsafe { (p.add(i) as *const u16).read_unaligned() as u32 | ((p.add(i + s) as *const u16).read_unaligned() as u32) << 16 }
            } else {
                0
            };
        }
        if cfg!(target_endian = "big") {
            for v in pk.iter_mut() {
                *v = (*v >> 8 & 0x00ff00ff) | (*v << 8 & 0xff00ff00);
            }
        }
    } else {
        pk.fill(0);
    }
    for j in 0..m {
        let a = fa[j];
        let b = fb[j];
        let na = 1.0 - a;
        let nb = 1.0 - b;
        let p = pk[j];
        let p00 = (p & 255) as f64;
        let p01 = ((p >> 8) & 255) as f64;
        let p10 = ((p >> 16) & 255) as f64;
        let p11 = (p >> 24) as f64;
        g[j] = ((na * nb) * p00 + (a * nb) * p01) + ((na * b) * p10 + (a * b) * p11);
    }
    for k in 0..n {
        // SAFETY: k + 8 < m.
        unsafe {
            let g1 = at(g, k + 8);
            let g2 = at(g, k);
            let d = g2 - g1;
            set(wgt, k, if !(g1 < g2) { d * d } else { 0.0 });
        }
    }
}

/// The weighted sums of refine_edges over the first vsteps steps of one
/// sample point (a multiple of 4), 4 steps at a time as the C library's
/// AVX2 code does: lane l takes the steps congruent to l mod 4.
/// Out-of-bounds lanes and lanes with g1 < g2 add 0.0, which leaves the
/// sums as skipping them would (the sums are never -0.0). (int)x is in
/// [0, k) exactly when -1 < x < k, and then x - (int)x is x - trunc(x).
#[inline(always)]
fn refine_lanes(im: &[u8], v: &ImView, x0: f64, y0: f64, nx: f64, ny: f64, buf: &mut RefineBuf) -> (f64, f64) {
    let s = v.s;
    let vsteps = buf.vsteps;
    let wl = (v.w as i64 - 1) as f64;
    let hl = (v.h as i64 - 1) as f64;
    let wmax = (v.w as i64 - 2) as f64;
    let hmax = (v.h as i64 - 2) as f64;
    let rf = -buf.range as f64;
    let mut mn = [0.0f64; 4];
    let mut mc = [0.0f64; 4];
    let mut step = 0;
    // x1, y1, x2 and y2 are monotonic in the step (each operation rounds
    // monotonically), so when the first and the last step are inside the
    // image, all steps are: no per-step bounds tests or clamps needed
    let nf = rf + 0.25 * (vsteps as i64 - 1) as f64;
    if vsteps > 0
        && in_box(x0 + (rf + 1.0) * nx - 0.5, y0 + (rf + 1.0) * ny - 0.5, x0 + (rf - 1.0) * nx - 0.5, y0 + (rf - 1.0) * ny - 0.5, wl, hl)
        && in_box(x0 + (nf + 1.0) * nx - 0.5, y0 + (nf + 1.0) * ny - 0.5, x0 + (nf - 1.0) * nx - 0.5, y0 + (nf - 1.0) * ny - 0.5, wl, hl)
    {
        refine_batch(im, s, x0, y0, nx, ny, buf);
        for (w4, n4) in buf.wgt[..vsteps].chunks_exact(4).zip(buf.ns[..vsteps].chunks_exact(4)) {
            for l in 0..4 {
                mn[l] += w4[l] * n4[l];
                mc[l] += w4[l];
            }
        }
        step = vsteps;
    }
    while step < vsteps {
        for l in 0..4 {
            let n = rf + 0.25 * (step + l) as f64;
            let w = lane_weight(im, s, x0, y0, nx, ny, n, wl, hl, wmax, hmax);
            mn[l] += w * n;
            mc[l] += w;
        }
        step += 4;
    }
    ((mn[0] + mn[2]) + (mn[1] + mn[3]), (mc[0] + mc[2]) + (mc[1] + mc[3]))
}

const PREFETCH_AHEAD: i64 = 2;

/// Prefetch the pixels along the search line of one sample point: steps
/// -range-1 to range+1, two pixels apart, each with the row below (which
/// covers the rows between the steps).
#[inline(always)]
fn prefetch_line(im: &[u8], v: &ImView, x0: f64, y0: f64, nx: f64, ny: f64, range: i64) {
    let mut k = -range - 1;
    while k <= range + 1 {
        let x = x0 + k as f64 * nx - 0.5;
        let y = y0 + k as f64 * ny - 0.5;
        k += 2;
        if !(x >= 0.0 && y >= 0.0 && x < 1.0e9 && y < 1.0e9) {
            continue;
        }
        // rounded, not truncated: one pixel off does not matter here
        let i = low_int(y) * v.s + low_int(x);
        prefetch(im, i);
        prefetch(im, i + v.s);
    }
}

simd_fn! {
    fn refine_edges(im: &[u8], v: &ImView, q: &mut Quad, buf: &mut RefineBuf) {
        let w = v.w as i64;
        let h = v.h as i64;
        let mut lines = [[0.0f64; 4]; 4];
        let range = buf.range;
        let step_length = 0.25;
        let max_steps = buf.max_steps;
        let delta = 0.5;
        let vsteps = buf.vsteps;
        for edge in 0..4 {
            let a = edge;
            let b = (edge + 1) & 3;
            let mut nx = (q.p[b][1] - q.p[a][1]) as f64;
            let mut ny = (-q.p[b][0] + q.p[a][0]) as f64;
            let mag = (nx * nx + ny * ny).sqrt();
            nx /= mag;
            ny /= mag;
            if q.reversed_border {
                nx = -nx;
                ny = -ny;
            }
            let (pax, pay, pbx, pby) = (q.p[a][0] as f64, q.p[a][1] as f64, q.p[b][0] as f64, q.p[b][1] as f64);
            let nsamples = 16.max(ctrunc(mag / 8.0));
            let mut mx = 0.0;
            let mut my = 0.0;
            let mut mxx = 0.0;
            let mut mxy = 0.0;
            let mut myy = 0.0;
            let mut nn = 0.0;
            for si in 0..nsamples {
                let alpha = (1.0 + si as f64) / (nsamples + 1) as f64;
                let x0 = alpha * pax + (1.0 - alpha) * pbx;
                let y0 = alpha * pay + (1.0 - alpha) * pby;
                // the pixels of a later sample point, to hide cache misses
                let pa = (1.0 + (si + PREFETCH_AHEAD) as f64) / (nsamples + 1) as f64;
                prefetch_line(im, v, pa * pax + (1.0 - pa) * pbx, pa * pay + (1.0 - pa) * pby, nx, ny, range);
                let (lsum, lcount) = refine_lanes(im, v, x0, y0, nx, ny, buf);
                let mut mn = 0.0 + lsum;
                let mut mcount = 0.0 + lcount;
                for step in vsteps..max_steps {
                    let n = -range as f64 + step_length * step as f64;
                    let x1 = x0 + (n + 1.0) * nx - delta;
                    let y1 = y0 + (n + 1.0) * ny - delta;
                    let x1i = ctrunc(x1);
                    let y1i = ctrunc(y1);
                    if x1i < 0 || x1i + 1 >= w || y1i < 0 || y1i + 1 >= h {
                        continue;
                    }
                    let x2 = x0 + (n - 1.0) * nx - delta;
                    let y2 = y0 + (n - 1.0) * ny - delta;
                    let x2i = ctrunc(x2);
                    let y2i = ctrunc(y2);
                    if x2i < 0 || x2i + 1 >= w || y2i < 0 || y2i + 1 >= h {
                        continue;
                    }
                    let g1 = bilinear1(im, v.s, x1i, y1i, x1 - x1i as f64, y1 - y1i as f64);
                    let g2 = bilinear1(im, v.s, x2i, y2i, x2 - x2i as f64, y2 - y2i as f64);
                    if g1 < g2 {
                        continue;
                    }
                    let weight = (g2 - g1) * (g2 - g1);
                    mn += weight * n;
                    mcount += weight;
                }
                if mcount == 0.0 {
                    continue;
                }
                let n0 = mn / mcount;
                let bestx = x0 + n0 * nx;
                let besty = y0 + n0 * ny;
                mx += bestx;
                my += besty;
                mxx += bestx * bestx;
                mxy += bestx * besty;
                myy += besty * besty;
                nn += 1.0;
            }
            let ex = mx / nn;
            let ey = my / nn;
            let cxx = mxx / nn - ex * ex;
            let cxy = mxy / nn - ex * ey;
            let cyy = myy / nn - ey * ey;
            let normal_theta = 0.5 * ((-2.0 * cxy) as f32).atan2((cyy - cxx) as f32) as f64;
            lines[edge][0] = ex;
            lines[edge][1] = ey;
            lines[edge][2] = (normal_theta as f32).cos() as f64;
            lines[edge][3] = (normal_theta as f32).sin() as f64;
        }
        for i in 0..4 {
            let j = (i + 1) & 3;
            let a00 = lines[i][3];
            let a01 = -lines[j][3];
            let a10 = -lines[i][2];
            let a11 = lines[j][2];
            let b0 = -lines[i][0] + lines[j][0];
            let b1 = -lines[i][1] + lines[j][1];
            let det = a00 * a11 - a10 * a01;
            if det.abs() > 0.001 {
                let w00 = a11 / det;
                let w01 = -a01 / det;
                let l0 = w00 * b0 + w01 * b1;
                q.p[j][0] = (lines[i][0] + l0 * a00) as f32;
                q.p[j][1] = (lines[i][1] + l0 * a10) as f32;
            }
        }
    }
}

/// What the decode of a list of quads needs. The decode image is w x h,
/// s bytes per row.
#[derive(Clone, Copy)]
pub(crate) struct DecodeParams {
    pub quad_decimate: f32,
    pub refine: bool,
    pub decode_sharpening: f64,
    pub w: usize,
    pub h: usize,
    pub s: usize,
}

/// The decode results of quads, in quad order: hok per quad (1: the quad
/// has a homography), and per quad and family status (1: sampled), the
/// decision margin and the code lookup (see unpack_lookup).
pub(crate) struct DecodeOut<'a> {
    pub hok: SVec<'a, u8>,
    pub status: SVec<'a, u8>,
    pub margins: SVec<'a, f32>,
    pub lookups: SVec<'a, u32>,
}

impl<'a> DecodeOut<'a> {
    /// For nq quads and nf families. `st` must not be the scratch stack
    /// of decode_quad_list.
    pub fn new(st: &'a Stack, nq: usize, nf: usize) -> Self {
        DecodeOut {
            hok: Vec::with_capacity_in(nq, st),
            status: Vec::with_capacity_in(nq * nf, st),
            margins: Vec::with_capacity_in(nq * nf, st),
            lookups: Vec::with_capacity_in(nq * nf, st),
        }
    }
}

/// Scale the quads to the full image, refine them (optionally), find
/// their homographies, sample their bits and look up the codes; append
/// the results.
pub(crate) fn decode_quad_list(
    st: &Stack,
    qs: &mut [Quad],
    dp: &DecodeParams,
    geoms: &[FamGeom],
    looks: &[FamLookup],
    tabs: &QdTables,
    pix: &[u8],
    out: &mut DecodeOut,
) {
    let mut scratch = filled(st, sample_scratch_size(geoms), 0.0f64);
    if dp.quad_decimate > 1.0 {
        let f = dp.quad_decimate;
        for q in qs.iter_mut() {
            for j in 0..4 {
                q.p[j][0] *= f;
                q.p[j][1] *= f;
            }
        }
    }
    let view = ImView { w: dp.w, h: dp.h, s: dp.s };
    assert!(dp.h > 0 && pix.len() >= (dp.h - 1) * dp.s + dp.w && dp.s >= dp.w);
    let mut rbuf = RefineBuf::new(st, dp.quad_decimate);
    for q in qs.iter_mut() {
        if dp.refine {
            refine_edges(pix, &view, q, &mut rbuf);
        }
        let ok = quad_update_homography(q);
        out.hok.push(ok as u8);
        for (g, lk) in geoms.iter().zip(looks) {
            let mut r = None;
            if ok && g.reversed_border == q.reversed_border {
                r = quad_sample(g, dp.decode_sharpening, pix, &view, q, &mut scratch);
            }
            let (margin, rcode) = r.unwrap_or((0.0, 0));
            out.status.push(r.is_some() as u8);
            out.margins.push(margin);
            out.lookups.push(if r.is_some() { quick_decode_codeword(lk, tabs, rcode) } else { 0 });
        }
    }
}

pub(crate) fn make_detection(fi: usize, id: i32, hamming: i32, rotation: i32, margin: f32, qh: &[f64; 9]) -> Detection {
    let theta = rotation as f64 * std::f64::consts::PI / 2.0;
    let c = theta.cos();
    let s = theta.sin();
    let r = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
    let mut hm = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += qh[i * 3 + k] * r[k * 3 + j];
            }
            hm[i * 3 + j] = acc;
        }
    }
    let mut d = Detection { family: fi as i32, id, hamming, decision_margin: margin, h: hm, c: [0.0; 2], p: [[0.0; 2]; 4] };
    let (cx, cy) = homography_project(&hm, 0.0, 0.0);
    d.c = [cx, cy];
    for i in 0..4 {
        let tcx = if i == 1 || i == 2 { 1.0 } else { -1.0 };
        let tcy = if i < 2 { 1.0 } else { -1.0 };
        let (px, py) = homography_project(&hm, tcx, tcy);
        d.p[i] = [px, py];
    }
    d
}

// ---------------------------------------------------------------------
// Overlap test of two quadrilaterals (g2d_polygon_overlaps_polygon).

struct G2dLine {
    p: [f64; 2],
    u: [f64; 2],
}

fn g2d_line(p0: [f64; 2], p1: [f64; 2]) -> G2dLine {
    let mut u = [p1[0] - p0[0], p1[1] - p0[1]];
    let mag = ((u[0] * u[0] + u[1] * u[1]) as f32).sqrt() as f64;
    u[0] /= mag;
    u[1] /= mag;
    G2dLine { p: p0, u }
}

fn g2d_coord(l: &G2dLine, q: [f64; 2]) -> f64 {
    (q[0] - l.p[0]) * l.u[0] + (q[1] - l.p[1]) * l.u[1]
}

fn g2d_intersect(la: &G2dLine, lb: &G2dLine) -> Option<[f64; 2]> {
    let m00 = la.u[0];
    let m01 = -lb.u[0];
    let m10 = la.u[1];
    let m11 = -lb.u[1];
    let det = m00 * m11 - m01 * m10;
    if det.abs() < 0.00000001 {
        return None;
    }
    let i00 = m11 / det;
    let i01 = -m01 / det;
    let b00 = lb.p[0] - la.p[0];
    let b10 = lb.p[1] - la.p[1];
    let x00 = i00 * b00 + i01 * b10;
    Some([la.u[0] * x00 + la.p[0], la.u[1] * x00 + la.p[1]])
}

fn g2d_segments_intersect(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    let la = g2d_line(a0, a1);
    let lb = g2d_line(b0, b1);
    let Some(t) = g2d_intersect(&la, &lb) else { return false };
    let a = g2d_coord(&la, la.p);
    let b = g2d_coord(&la, a1);
    let c = g2d_coord(&la, t);
    if (c < a && c < b) || (c > a && c > b) {
        return false;
    }
    let a = g2d_coord(&lb, lb.p);
    let b = g2d_coord(&lb, b1);
    let c = g2d_coord(&lb, t);
    if (c < a && c < b) || (c > a && c > b) {
        return false;
    }
    true
}

fn g2d_contains_point(poly: &[[f64; 2]; 4], q: [f64; 2]) -> bool {
    let mut last_quadrant = 0;
    let mut quad_acc = 0;
    for i in 0..5 {
        let p = poly[i % 4];
        let quadrant = if p[0] < q[0] {
            if p[1] < q[1] { 2 } else { 1 }
        } else if p[1] < q[1] {
            3
        } else {
            0
        };
        if i > 0 {
            let dq = quadrant - last_quadrant;
            if dq == -3 || dq == 1 {
                quad_acc += 1;
            } else if dq == -1 || dq == 3 {
                quad_acc -= 1;
            } else if dq == -2 || dq == 2 {
                let p0 = poly[i - 1];
                let nx = p[1] - q[1];
                let ny = -p[0] + q[0];
                let dot = nx * (p0[0] - q[0]) + ny * (p0[1] - q[1]);
                if dot < 0.0 {
                    quad_acc -= 2;
                } else {
                    quad_acc += 2;
                }
            }
        }
        last_quadrant = quadrant;
    }
    quad_acc >= 2 || quad_acc <= -2
}

fn g2d_overlaps(pa: &[[f64; 2]; 4], pb: &[[f64; 2]; 4]) -> bool {
    for ia in 0..4 {
        for ib in 0..4 {
            if g2d_segments_intersect(pa[ia], pa[(ia + 1) % 4], pb[ib], pb[(ib + 1) % 4]) {
                return true;
            }
        }
    }
    let qb = [(pb[0][0] + pb[1][0] + pb[2][0]) / 3.0, (pb[0][1] + pb[1][1] + pb[2][1]) / 3.0];
    if g2d_contains_point(pa, qb) {
        return true;
    }
    let qa = [(pa[0][0] + pa[1][0] + pa[2][0]) / 3.0, (pa[0][1] + pa[1][1] + pa[2][1]) / 3.0];
    g2d_contains_point(pb, qa)
}

fn prefer_smaller(pref: i32, q0: f64, q1: f64) -> i32 {
    if pref != 0 {
        return pref;
    }
    if q0 < q1 {
        return -1;
    }
    if q1 < q0 {
        return 1;
    }
    0
}

/// Remove overlapping detections of the same tag, keeping the better one.
pub(crate) fn reconcile(dets: &mut Vec<Detection>) {
    let mut i0 = 0;
    while i0 < dets.len() {
        let mut removed0 = false;
        let mut i1 = i0 + 1;
        while i1 < dets.len() {
            let d0 = dets[i0];
            let d1 = dets[i1];
            if d0.id != d1.id || d0.family != d1.family {
                i1 += 1;
                continue;
            }
            if g2d_overlaps(&d0.p, &d1.p) {
                let mut pref = 0;
                pref = prefer_smaller(pref, d0.hamming as f64, d1.hamming as f64);
                pref = prefer_smaller(pref, -(d0.decision_margin as f64), -(d1.decision_margin as f64));
                for i in 0..4 {
                    pref = prefer_smaller(pref, d0.p[i][0], d1.p[i][0]);
                    pref = prefer_smaller(pref, d0.p[i][1], d1.p[i][1]);
                }
                if pref < 0 {
                    dets.remove(i1);
                    continue;
                } else {
                    dets.remove(i0);
                    removed0 = true;
                    break;
                }
            }
            i1 += 1;
        }
        if !removed0 {
            i0 += 1;
        }
    }
}

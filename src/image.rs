//! Image preprocessing: decimation, gaussian blur, sharpening, and PGM I/O.
//! The arithmetic mirrors the C library's AVX2 build bit for bit.

use crate::simd::simd_fn;
use crate::stack::{Stack, filled};

/// The size of the image that decimation makes.
pub(crate) fn decimated_size(width: usize, height: usize, ffactor: f32) -> (usize, usize) {
    if ffactor == 1.5 {
        return (width / 3 * 2, height / 3 * 2);
    }
    let factor = (ffactor as usize).max(1);
    if factor == 2 {
        return (width / 2, height / 2);
    }
    (1 + (width - 1) / factor, 1 + (height - 1) / factor)
}

/// Decimate `src` (rows `stride` bytes apart) into `out` (rows `ow` bytes
/// apart), rows [sy0, sy1) of the output. The factor is 1.5, 2 (2x2 box
/// filter), or an integer (point sampling).
pub(crate) fn decimate_rows(src: &[u8], stride: usize, ffactor: f32, out: &mut [u8], ow: usize, sy0: usize, sy1: usize) {
    if ffactor == 1.5 {
        let mut sy = sy0;
        while sy < sy1 {
            let y = sy / 2 * 3;
            let mut x = 0;
            let mut sx = 0;
            while sx < ow {
                let a = src[y * stride + x] as i32;
                let b = src[y * stride + x + 1] as i32;
                let c = src[y * stride + x + 2] as i32;
                let d = src[(y + 1) * stride + x] as i32;
                let e = src[(y + 1) * stride + x + 1] as i32;
                let f = src[(y + 1) * stride + x + 2] as i32;
                let g = src[(y + 2) * stride + x] as i32;
                let h = src[(y + 2) * stride + x + 1] as i32;
                let i = src[(y + 2) * stride + x + 2] as i32;
                out[sy * ow + sx] = ((4 * a + 2 * b + 2 * d + e) / 9) as u8;
                out[sy * ow + sx + 1] = ((4 * c + 2 * b + 2 * f + e) / 9) as u8;
                out[(sy + 1) * ow + sx] = ((4 * g + 2 * d + 2 * h + e) / 9) as u8;
                out[(sy + 1) * ow + sx + 1] = ((4 * i + 2 * f + 2 * h + e) / 9) as u8;
                x += 3;
                sx += 2;
            }
            sy += 2;
        }
        return;
    }
    let factor = (ffactor as usize).max(1);
    if factor == 2 {
        for sy in sy0..sy1 {
            decimate2_row(
                &src[2 * sy * stride..2 * sy * stride + 2 * ow],
                &src[(2 * sy + 1) * stride..(2 * sy + 1) * stride + 2 * ow],
                &mut out[sy * ow..(sy + 1) * ow],
            );
        }
        return;
    }
    for sy in sy0..sy1 {
        let row = &src[sy * factor * stride..];
        let o = &mut out[sy * ow..(sy + 1) * ow];
        for (sx, v) in o.iter_mut().enumerate() {
            *v = row[sx * factor];
        }
    }
}

simd_fn! {
    /// One output row of the 2x2 box filter. The C library's AVX2 path
    /// rounds twice (vertical average, then the pair average) for the part
    /// of the row that is a multiple of 32 pixels wide, and computes the
    /// exact rounded mean for the rest.
    pub(crate) fn decimate2_row(r0: &[u8], r1: &[u8], o: &mut [u8]) {
        let n = o.len();
        assert!(r0.len() == 2 * n && r1.len() == 2 * n);
        let nv = n - n % 32;
        let (ov, ot) = o.split_at_mut(nv);
        let (a, at) = r0.split_at(2 * nv);
        let (b, bt) = r1.split_at(2 * nv);
        for ((o, a), b) in ov.iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
            let v0 = (a[0] as u16 + b[0] as u16 + 1) >> 1;
            let v1 = (a[1] as u16 + b[1] as u16 + 1) >> 1;
            *o = ((v0 + v1 + 1) >> 1) as u8;
        }
        for ((o, a), b) in ot.iter_mut().zip(at.chunks_exact(2)).zip(bt.chunks_exact(2)) {
            let s = a[0] as u16 + a[1] as u16 + b[0] as u16 + b[1] as u16 + 2;
            *o = (s >> 2) as u8;
        }
    }
}

/// The 1D convolution of the C library. `parallel` selects the variant of
/// image_u8_parallel.c (used for images of 65536 pixels or more), which
/// convolves one more output pixel than the single-threaded image_u8.c.
fn convolve(x: &[u8], y: &mut [u8], k: &[u8], parallel: bool) {
    let sz = x.len() as i64;
    let ksz = k.len() as i64;
    assert!(y.len() == x.len());
    let mut i = 0;
    while i < ksz / 2 && i < sz {
        y[i as usize] = x[i as usize];
        i += 1;
    }
    let n = if parallel { sz - ksz + 1 } else { sz - ksz };
    for i in 0..n.max(0) as usize {
        let mut acc: u32 = 0;
        for (j, &kv) in k.iter().enumerate() {
            acc += kv as u32 * x[i + j] as u32;
        }
        y[k.len() / 2 + i] = (acc >> 8) as u8;
    }
    let tail = if parallel { sz - ksz / 2 } else { sz - ksz + ksz / 2 };
    for i in tail.max(0)..sz {
        y[i as usize] = x[i as usize];
    }
}

/// Gaussian blur in place, as image_u8_gaussian_blur_parallel.
fn gaussian_blur(st: &Stack, im: &mut [u8], w: usize, h: usize, sigma: f64, ksz: usize) {
    if sigma == 0.0 {
        return;
    }
    let mut dk = filled(st, ksz, 0.0f64);
    for (i, d) in dk.iter_mut().enumerate() {
        let x = -((ksz / 2) as i64) + i as i64;
        let t = x as f64 / sigma;
        *d = (-0.5 * (t * t)).exp();
    }
    let mut acc = 0.0;
    for &v in dk.iter() {
        acc += v;
    }
    let mut k = filled(st, ksz, 0u8);
    for i in 0..ksz {
        k[i] = (dk[i] / acc * 255.0) as u8;
    }

    let parallel = w * h >= 65536;
    let mut tmp = filled(st, w.max(h), 0u8);
    let mut tmp2 = filled(st, h, 0u8);
    for y in 0..h {
        let row = &mut im[y * w..(y + 1) * w];
        tmp[..w].copy_from_slice(row);
        convolve(&tmp[..w], row, &k, parallel);
    }
    for x in 0..w {
        for y in 0..h {
            tmp[y] = im[y * w + x];
        }
        convolve(&tmp[..h], &mut tmp2[..h], &k, parallel);
        for y in 0..h {
            im[y * w + x] = tmp2[y];
        }
    }
}

/// The kernel size of blur_or_sharpen; 1 or less does nothing.
pub(crate) fn blur_kernel_size(quad_sigma: f32) -> usize {
    if quad_sigma == 0.0 {
        return 0;
    }
    let mut ksz = (4.0 * quad_sigma.abs()) as usize;
    if (ksz & 1) == 0 {
        ksz += 1;
    }
    ksz
}

/// Blur (sigma > 0) or sharpen (sigma < 0) as the detector's quad_sigma
/// does. Returns false if the kernel is too small to change anything.
pub(crate) fn blur_or_sharpen(st: &Stack, im: &mut [u8], w: usize, h: usize, quad_sigma: f32) -> bool {
    let ksz = blur_kernel_size(quad_sigma);
    if ksz <= 1 {
        return false;
    }
    let sigma = quad_sigma.abs() as f64;
    if quad_sigma > 0.0 {
        gaussian_blur(st, im, w, h, sigma, ksz);
        return true;
    }
    let mut orig = Vec::with_capacity_in(w * h, st);
    orig.extend_from_slice(&im[..w * h]);
    gaussian_blur(st, im, w, h, sigma, ksz);
    sharpen_with(&mut im[..w * h], &orig);
    true
}

simd_fn! {
    fn sharpen_with(im: &mut [u8], orig: &[u8]) {
        assert!(orig.len() == im.len());
        for (v, &o) in im.iter_mut().zip(orig) {
            let x = 2 * (o as i32) - *v as i32;
            *v = x.clamp(0, 255) as u8;
        }
    }
}

/// A gray image that owns its pixels, as read from a file.
#[derive(Clone, Debug, Default)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

fn skip_pnm_space(data: &[u8], at: &mut usize) {
    while *at < data.len() {
        let c = data[*at];
        if c == b'#' {
            while *at < data.len() && data[*at] != b'\n' {
                *at += 1;
            }
        } else if c == b' ' || c == b'\n' || c == b'\r' || c == b'\t' {
            *at += 1;
        } else {
            return;
        }
    }
}

fn read_pnm_int(data: &[u8], at: &mut usize) -> usize {
    skip_pnm_space(data, at);
    let mut v: usize = 0;
    while *at < data.len() && data[*at].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add((data[*at] - b'0') as usize);
        *at += 1;
    }
    v
}

/// Decode a binary PGM (P5) or PPM (P6) image; color is converted to gray
/// as the C library does ((r + g + g + b) / 4). Returns false on bad data.
pub fn decode_pnm(data: &[u8], out: &mut GrayImage) -> bool {
    if data.len() < 2 || data[0] != b'P' {
        return false;
    }
    let kind = data[1];
    if kind != b'5' && kind != b'6' {
        return false;
    }
    let mut at = 2;
    let w = read_pnm_int(data, &mut at);
    let h = read_pnm_int(data, &mut at);
    let maxval = read_pnm_int(data, &mut at);
    at += 1;
    if w == 0 || h == 0 || maxval != 255 || at > data.len() {
        return false;
    }
    let ch = if kind == b'5' { 1 } else { 3 };
    let Some(need) = w.checked_mul(h).and_then(|n| n.checked_mul(ch)) else { return false };
    if data.len() - at < need {
        return false;
    }
    out.width = w;
    out.height = h;
    out.pixels.clear();
    if ch == 1 {
        out.pixels.extend_from_slice(&data[at..at + w * h]);
    } else {
        out.pixels.extend(data[at..at + need].chunks_exact(3).map(|p| ((p[0] as i32 + p[1] as i32 + p[1] as i32 + p[2] as i32) / 4) as u8));
    }
    true
}

/// Read a PGM/PPM file. Returns false if the file is missing or not a
/// binary PGM/PPM with 8-bit samples.
pub fn read_pnm(path: &str, out: &mut GrayImage) -> bool {
    match std::fs::read(path) {
        Ok(data) => decode_pnm(&data, out),
        Err(_) => false,
    }
}

/// Write a gray image as a binary PGM file.
pub fn write_pgm(path: &str, pixels: &[u8], width: usize, height: usize) -> bool {
    let mut out = format!("P5\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(&pixels[..width * height]);
    std::fs::write(path, out).is_ok()
}

//! Adaptive thresholding and row run-length encoding.
//!
//! The image is cut into 4x4 tiles. Each pixel is compared against the
//! mid-range of the 3x3 tile neighborhood around its tile. Tiles with too
//! little contrast become 127 ("unknown"). Each row is then encoded as runs
//! of equal non-127 pixels over columns [0, w-2]; the last column never
//! takes part in runs.

use crate::simd::{set, simd_fn};
use crate::stack::{SVec, Stack, filled};
use crate::types::Run;

simd_fn! {
    /// Min and max of each 4x4 tile of one tile row. The four slices are
    /// the tile row's pixel rows, cut to 4*tw pixels.
    fn tile_minmax_row(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], mx: &mut [u8], mn: &mut [u8]) {
        let tw = mx.len();
        assert!(mn.len() == tw && r0.len() == 4 * tw && r1.len() == 4 * tw && r2.len() == 4 * tw && r3.len() == 4 * tw);
        let it = r0.chunks_exact(4).zip(r1.chunks_exact(4)).zip(r2.chunks_exact(4)).zip(r3.chunks_exact(4));
        for ((((a, b), c), d), (hi, lo)) in it.zip(mx.iter_mut().zip(mn.iter_mut())) {
            let h0 = a[0].max(a[1]).max(a[2].max(a[3])).max(b[0].max(b[1]).max(b[2].max(b[3])));
            let h1 = c[0].max(c[1]).max(c[2].max(c[3])).max(d[0].max(d[1]).max(d[2].max(d[3])));
            let l0 = a[0].min(a[1]).min(a[2].min(a[3])).min(b[0].min(b[1]).min(b[2].min(b[3])));
            let l1 = c[0].min(c[1]).min(c[2].min(c[3])).min(d[0].min(d[1]).min(d[2].min(d[3])));
            *hi = h0.max(h1);
            *lo = l0.min(l1);
        }
    }
}

simd_fn! {
    /// 3-wide horizontal max/min of one tile row (edges use what exists).
    fn tile_hblur_row(mx: &[u8], mn: &[u8], omx: &mut [u8], omn: &mut [u8]) {
        let tw = mx.len();
        assert!(mn.len() == tw && omx.len() == tw && omn.len() == tw && tw > 0);
        if tw == 1 {
            omx[0] = mx[0];
            omn[0] = mn[0];
            return;
        }
        omx[0] = mx[0].max(mx[1]);
        omn[0] = mn[0].min(mn[1]);
        for (o, m) in omx[1..tw - 1].iter_mut().zip(mx.windows(3)) {
            *o = m[0].max(m[1]).max(m[2]);
        }
        for (o, m) in omn[1..tw - 1].iter_mut().zip(mn.windows(3)) {
            *o = m[0].min(m[1]).min(m[2]);
        }
        omx[tw - 1] = mx[tw - 2].max(mx[tw - 1]);
        omn[tw - 1] = mn[tw - 2].min(mn[tw - 1]);
    }
}

simd_fn! {
    fn vmax3(a: &[u8], b: &[u8], c: &[u8], o: &mut [u8]) {
        let n = o.len();
        assert!(a.len() == n && b.len() == n && c.len() == n);
        for (((o, &a), &b), &c) in o.iter_mut().zip(a).zip(b).zip(c) {
            *o = a.max(b).max(c);
        }
    }
}

simd_fn! {
    fn vmin3(a: &[u8], b: &[u8], c: &[u8], o: &mut [u8]) {
        let n = o.len();
        assert!(a.len() == n && b.len() == n && c.len() == n);
        for (((o, &a), &b), &c) in o.iter_mut().zip(a).zip(b).zip(c) {
            *o = a.min(b).min(c);
        }
    }
}

simd_fn! {
    /// The per-pixel thresholds of one tile row: thr[x] is the threshold
    /// of pixel column x, flat[x] is 1 where the tile has too little
    /// contrast (output 127). Columns past the last whole tile use the
    /// last tile and are never flat. With `allow_flat` false no column is
    /// flat (the rows below the last whole tile row).
    fn expand_thresholds(mx: &[u8], mn: &[u8], diff: i32, allow_flat: bool, thr: &mut [u8], flat: &mut [u8]) {
        let tw = mx.len();
        let w = thr.len();
        assert!(mn.len() == tw && flat.len() == w && 4 * tw <= w && tw > 0);
        let (tv, tt) = thr.split_at_mut(4 * tw);
        let (fv, ft) = flat.split_at_mut(4 * tw);
        for (((t4, f4), &hi), &lo) in tv.chunks_exact_mut(4).zip(fv.chunks_exact_mut(4)).zip(mx).zip(mn) {
            let hi = hi as i32;
            let lo = lo as i32;
            let t = (lo + (hi - lo) / 2) as u8;
            let f = (allow_flat && hi - lo < diff) as u8;
            t4.fill(t);
            f4.fill(f);
        }
        let hi = mx[tw - 1] as i32;
        let lo = mn[tw - 1] as i32;
        tt.fill((lo + (hi - lo) / 2) as u8);
        ft.fill(0);
    }
}

simd_fn! {
    fn threshold_row(src: &[u8], thr: &[u8], flat: &[u8], out: &mut [u8]) {
        let w = out.len();
        assert!(src.len() == w && thr.len() == w && flat.len() == w);
        for (((o, &s), &t), &f) in out.iter_mut().zip(src).zip(thr).zip(flat) {
            let v: u8 = if s > t { 255 } else { 0 };
            *o = if f != 0 { 127 } else { v };
        }
    }
}

/// Threshold `im` (w x h, rows `s` bytes apart) into `out` (rows w bytes
/// apart). Requires w >= 4 and h >= 4.
pub(crate) fn threshold_image(st: &Stack, im: &[u8], w: usize, h: usize, s: usize, diff: i32, out: &mut [u8]) {
    threshold_band(st, im, 0, w, h, s, diff, 0, h / 4, out);
}

/// The rows of tile rows [ty0, ty1) of the thresholded image; the last
/// tile row also takes the rows below the last whole tile row. `im` holds
/// image rows from row0 on (rows s bytes apart), at least those of tile
/// rows ty0-1 to ty1 that exist; `out` gets the band's rows, w bytes apart.
pub(crate) fn threshold_band(st: &Stack, im: &[u8], row0: usize, w: usize, h: usize, s: usize, diff: i32, ty0: usize, ty1: usize, out: &mut [u8]) {
    let tw = w / 4;
    let th = h / 4;
    // tile rows t0..t1 (exclusive) take part
    let t0 = ty0.saturating_sub(1);
    let t1 = (ty1 + 1).min(th);
    let nt = t1 - t0;
    let mut mx = filled(st, tw * nt, 0u8);
    let mut mn = filled(st, tw * nt, 0u8);
    for k in 0..nt {
        let y = 4 * (t0 + k) - row0;
        tile_minmax_row(
            &im[y * s..y * s + 4 * tw],
            &im[(y + 1) * s..(y + 1) * s + 4 * tw],
            &im[(y + 2) * s..(y + 2) * s + 4 * tw],
            &im[(y + 3) * s..(y + 3) * s + 4 * tw],
            &mut mx[k * tw..(k + 1) * tw],
            &mut mn[k * tw..(k + 1) * tw],
        );
    }
    // 3x3 max/min over the tile grid, done as a horizontal then a
    // vertical pass (both exclude cells outside the grid)
    let mut hmx = filled(st, tw * nt, 0u8);
    let mut hmn = filled(st, tw * nt, 0u8);
    for k in 0..nt {
        let a = k * tw;
        let b = a + tw;
        tile_hblur_row(&mx[a..b], &mn[a..b], &mut hmx[a..b], &mut hmn[a..b]);
    }
    for ty in ty0..ty1 {
        let k = ty - t0;
        let up = ty.saturating_sub(1) - t0;
        let dn = (ty + 1).min(th - 1) - t0;
        vmax3(&hmx[up * tw..(up + 1) * tw], &hmx[k * tw..(k + 1) * tw], &hmx[dn * tw..(dn + 1) * tw], &mut mx[k * tw..(k + 1) * tw]);
        vmin3(&hmn[up * tw..(up + 1) * tw], &hmn[k * tw..(k + 1) * tw], &hmn[dn * tw..(dn + 1) * tw], &mut mn[k * tw..(k + 1) * tw]);
    }

    let mut thr = filled(st, w, 0u8);
    let mut flat = filled(st, w, 0u8);
    let ob = 4 * ty0;
    for ty in ty0..ty1 {
        let k = ty - t0;
        expand_thresholds(&mx[k * tw..(k + 1) * tw], &mn[k * tw..(k + 1) * tw], diff, true, &mut thr, &mut flat);
        for dy in 0..4 {
            let y = 4 * ty + dy;
            let iy = y - row0;
            threshold_row(&im[iy * s..iy * s + w], &thr, &flat, &mut out[(y - ob) * w..(y - ob + 1) * w]);
        }
    }
    if ty1 == th && 4 * th < h {
        let k = th - 1 - t0;
        expand_thresholds(&mx[k * tw..(k + 1) * tw], &mn[k * tw..(k + 1) * tw], diff, false, &mut thr, &mut flat);
        for y in 4 * th..h {
            let iy = y - row0;
            threshold_row(&im[iy * s..iy * s + w], &thr, &flat, &mut out[(y - ob) * w..(y - ob + 1) * w]);
        }
    }
}

/// The image rows of tile rows [ty0, ty1) (with the rows below the last
/// whole tile row for the last band).
pub(crate) fn band_rows(h: usize, ty0: usize, ty1: usize) -> (usize, usize) {
    let th = h / 4;
    let y1 = if ty1 == th { h } else { 4 * ty1 };
    (4 * ty0, y1)
}

/// The 3x3 dilate-then-erode of the C library's deglitch option. The
/// border rows and columns of the intermediate image are zero, as there.
pub(crate) fn deglitch(st: &Stack, t: &mut [u8], w: usize, h: usize) {
    let mut tmp = filled(st, w * h, 0u8);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut m: u8 = 0;
            for yy in y - 1..y + 2 {
                for xx in x - 1..x + 2 {
                    m = m.max(t[yy * w + xx]);
                }
            }
            tmp[y * w + x] = m;
        }
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut m: u8 = 255;
            for yy in y - 1..y + 2 {
                for xx in x - 1..x + 2 {
                    m = m.min(tmp[yy * w + xx]);
                }
            }
            t[y * w + x] = m;
        }
    }
}

/// The changes of 64 pixels: bit i is 1 where a[i] != b[i].
/// SAFETY (all versions): a and b point at 64 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn ne64_v4(a: *const u8, b: *const u8) -> u64 {
    use std::arch::x86_64::*;
    // SAFETY: the caller's contract.
    unsafe { _mm512_cmpneq_epu8_mask(_mm512_loadu_si512(a as *const _), _mm512_loadu_si512(b as *const _)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ne64_v3(a: *const u8, b: *const u8) -> u64 {
    use std::arch::x86_64::*;
    // SAFETY: the caller's contract.
    unsafe {
        let lo = _mm256_cmpeq_epi8(_mm256_loadu_si256(a as *const _), _mm256_loadu_si256(b as *const _));
        let hi = _mm256_cmpeq_epi8(_mm256_loadu_si256(a.add(32) as *const _), _mm256_loadu_si256(b.add(32) as *const _));
        !((_mm256_movemask_epi8(lo) as u32 as u64) | ((_mm256_movemask_epi8(hi) as u32 as u64) << 32))
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn ne64_base(a: *const u8, b: *const u8) -> u64 {
    use std::arch::x86_64::*;
    let mut m = 0u64;
    for q in 0..4 {
        // SAFETY: the caller's contract; SSE2 is part of x86-64.
        let e = unsafe { _mm_cmpeq_epi8(_mm_loadu_si128(a.add(16 * q) as *const _), _mm_loadu_si128(b.add(16 * q) as *const _)) };
        // SAFETY: SSE2 is part of x86-64.
        m |= (unsafe { _mm_movemask_epi8(e) } as u16 as u64) << (16 * q);
    }
    !m
}

#[cfg(target_arch = "aarch64")]
unsafe fn ne64_base(a: *const u8, b: *const u8) -> u64 {
    use std::arch::aarch64::*;
    // NEON has no movemask: weight the lanes of each 8-byte half with
    // 1, 2, .., 128 and add pairs three times, which gives byte i of the
    // result from lanes 8i .. 8i + 8.
    const W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: the caller's contract; NEON is part of aarch64.
    unsafe {
        let wt = vld1q_u8(W.as_ptr());
        let ne = |q: usize| vandq_u8(vmvnq_u8(vceqq_u8(vld1q_u8(a.add(16 * q)), vld1q_u8(b.add(16 * q)))), wt);
        let t = vpaddq_u8(vpaddq_u8(ne(0), ne(1)), vpaddq_u8(ne(2), ne(3)));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(t, t)))
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn ne64_base(a: *const u8, b: *const u8) -> u64 {
    let mut m = 0u64;
    for i in 0..64 {
        // SAFETY: the caller's contract.
        m |= (unsafe { *a.add(i) != *b.add(i) } as u64) << i;
    }
    m
}

macro_rules! change_masks_body {
    ($row:ident, $pb:ident, $ne:ident) => {{
        let n = $row.len() - 1;
        let nb = n.div_ceil(64);
        assert!($pb.len() == nb);
        let full = n / 64;
        let p = $row.as_ptr();
        for k in 0..full {
            // SAFETY: bytes 64k .. 64k + 64 exist: 64k + 64 <= n < row.len().
            $pb[k] = unsafe { $ne(p.add(64 * k + 1), p.add(64 * k)) };
        }
        if full < nb {
            if n >= 64 {
                // the last 64 changes, moved down to the block's bits
                // SAFETY: bytes n - 64 .. n exist.
                let m = unsafe { $ne(p.add(n - 63), p.add(n - 64)) };
                $pb[full] = m >> (64 * full - (n - 64));
            } else {
                let mut m = 0u64;
                for i in 0..n {
                    m |= (($row[i + 1] != $row[i]) as u64) << i;
                }
                $pb[full] = m;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
fn change_masks_v4(row: &[u8], pb: &mut [u64]) {
    change_masks_body!(row, pb, ne64_v4)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn change_masks_v3(row: &[u8], pb: &mut [u64]) {
    change_masks_body!(row, pb, ne64_v3)
}

/// Bit i of word k of `pb` is 1 where row[64k + i + 1] differs from
/// row[64k + i], for 64k + i < n = row.len() - 1; the other bits are 0.
#[inline]
fn change_masks(row: &[u8], pb: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    match crate::simd::level() {
        // SAFETY: level() found the features.
        2 => return unsafe { change_masks_v4(row, pb) },
        1 => return unsafe { change_masks_v3(row, pb) },
        _ => {}
    }
    change_masks_body!(row, pb, ne64_base)
}

/// The runs of one thresholded row (pixels [0, w-2]) into `out` (at least
/// row.len - 1 entries). Returns the number of runs. pb is scratch:
/// row.len / 64 + 1 words.
pub(crate) fn rle_row(row: &[u8], out: &mut [Run], pb: &mut [u64]) -> usize {
    let xmax = row.len() - 2;
    assert!(out.len() > xmax);
    // the changes 64 pixels at a time, as bit masks: block k is x in
    // 1 + 64k .. 64k + 64; the last block has zeros past xmax
    let nb = xmax.div_ceil(64);
    change_masks(&row[..xmax + 1], &mut pb[..nb]);
    let mut n = 0;
    let mut start = 0;
    let mut v = row[0];
    for (k, &word) in pb[..nb].iter().enumerate() {
        let x = 1 + 64 * k;
        let mut m = word;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let cx = x + b;
            // no branch on 127 (it alternates with the other values)
            // SAFETY: there are at most xmax changes, so n <= xmax < out.len(); and cx <= xmax.
            unsafe {
                set(out, n, Run { start: start as u16, end: (cx - 1) as u16, v });
                n += (v != 127) as usize;
                start = cx;
                v = *row.get_unchecked(cx);
            }
        }
    }
    if v != 127 {
        out[n] = Run { start: start as u16, end: xmax as u16, v };
        n += 1;
    }
    n
}

/// Run-length encode all rows. row_off gets h+1 entries: row y's runs are
/// runs[row_off[y]..row_off[y+1]].
pub(crate) fn rle_image(st: &Stack, t: &[u8], w: usize, h: usize, runs: &mut SVec<Run>, row_off: &mut SVec<u32>) {
    let mut pb = filled(st, w / 64 + 1, 0u64);
    let mut buf = filled(st, w, Run::default());
    row_off.push(0);
    for y in 0..h {
        let n = rle_row(&t[y * w..(y + 1) * w], &mut buf, &mut pb);
        runs.extend_from_slice(&buf[..n]);
        row_off.push(runs.len() as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::change_masks;

    /// change_masks against a bit-by-bit loop, on rows of all lengths
    /// around the 64-pixel blocks, with few and with many changes.
    #[test]
    fn change_masks_matches_scalar() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in 2usize..300 {
            for density in [2, 16, 256] {
                let row: Vec<u8> = (0..len).map(|_| if rnd() % density == 0 { [0, 127, 255][(rnd() % 3) as usize] } else { 0 }).collect();
                let n = len - 1;
                let mut pb = vec![0u64; n.div_ceil(64)];
                change_masks(&row, &mut pb);
                for (k, &word) in pb.iter().enumerate() {
                    for i in 0..64 {
                        let x = 64 * k + i;
                        let want = x < n && row[x + 1] != row[x];
                        assert_eq!(word >> i & 1 == 1, want, "len {len} bit {x}");
                    }
                }
            }
        }
    }
}

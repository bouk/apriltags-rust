//! Quad fitting: sort each cluster's points by angle, find the four
//! corners as maxima of the line-fit error, and fit four lines.
//! The arithmetic mirrors the C library's AVX2 build bit for bit.

use crate::simd::{at, prefetch, set, simd_fn};
use crate::stack::{SVec, Stack, filled};
use crate::types::{Pt, Quad, QuadThreshParams};

/// A line fit between two maxima: the normal, the error and the mean
/// squared error.
#[derive(Clone, Copy, Default)]
struct PairFit {
    nx: f64,
    ny: f64,
    err: f64,
    mse: f64,
}

/// Scratch arrays reused for every cluster.
struct QuadScratch<'a> {
    keys: SVec<'a, u64>,
    tmp: SVec<'a, u64>,
    bh: SVec<'a, u64>,
    rk: SVec<'a, u64>,
    mx: SVec<'a, f64>,
    my: SVec<'a, f64>,
    mxx: SVec<'a, f64>,
    mxy: SVec<'a, f64>,
    myy: SVec<'a, f64>,
    mw: SVec<'a, f64>,
    errs: SVec<'a, f64>,
    yfilt: SVec<'a, f64>,
    wbuf: SVec<'a, f64>,
    // the image index of each point (point_centers)
    cidx: SVec<'a, i32>,
    maxima: SVec<'a, usize>,
    maxima_errs: SVec<'a, f64>,
    // the pair fits of quad_segment_maxima
    memo: SVec<'a, PairFit>,
    ferr: SVec<'a, f64>,
    // the pair moments and fits in SoA form: 11 arrays of nm * nm (pair_lines)
    pf: SVec<'a, f64>,
    pidx: SVec<'a, usize>,
    // the bucket of each key, and the bucket counts (bucket_sort)
    bk: SVec<'a, u32>,
    cnt: SVec<'a, u32>,
}

impl<'a> QuadScratch<'a> {
    /// Scratch for clusters of at most n points.
    fn new(st: &'a Stack, n: usize, max_nmaxima: usize) -> Self {
        let nn = max_nmaxima.min(64).pow(2);
        QuadScratch {
            keys: filled(st, n, 0),
            tmp: filled(st, n, 0),
            bh: filled(st, n, 0),
            rk: filled(st, n, 0),
            mx: filled(st, n, 0.0),
            my: filled(st, n, 0.0),
            mxx: filled(st, n, 0.0),
            mxy: filled(st, n, 0.0),
            myy: filled(st, n, 0.0),
            mw: filled(st, n, 0.0),
            errs: filled(st, n, 0.0),
            yfilt: filled(st, n, 0.0),
            wbuf: filled(st, n, 0.0),
            cidx: filled(st, n, 0),
            maxima: filled(st, n, 0),
            maxima_errs: filled(st, n, 0.0),
            memo: filled(st, nn, PairFit::default()),
            ferr: filled(st, nn, 0.0),
            pf: filled(st, 11 * nn, 0.0),
            pidx: filled(st, nn, 0),
            bk: filled(st, n, 0),
            cnt: filled(st, n.next_power_of_two().max(4 * BUCKET_MIN_K), 0),
        }
    }
}

// ---------------------------------------------------------------------
// The angle sort. Keys are (order-preserving slope bits << 32) | ~index.
// The leaf networks compare the high words only and never swap ties; the
// merges compare full keys and take the right run on ties. This exact
// structure decides the order of equal slopes.

#[inline(always)]
fn key_swap(k: &mut [u64], a: usize, b: usize) {
    if (k[a] >> 32) > (k[b] >> 32) {
        k.swap(a, b);
    }
}

fn key_network_sort(k: &mut [u64]) {
    match k.len() {
        0 | 1 => {}
        2 => key_swap(k, 0, 1),
        3 => {
            key_swap(k, 0, 1);
            key_swap(k, 1, 2);
            key_swap(k, 0, 1);
        }
        4 => {
            key_swap(k, 0, 1);
            key_swap(k, 2, 3);
            key_swap(k, 0, 2);
            key_swap(k, 1, 3);
            key_swap(k, 1, 2);
        }
        _ => {
            key_swap(k, 0, 1);
            key_swap(k, 3, 4);
            key_swap(k, 1, 2);
            key_swap(k, 0, 1);
            key_swap(k, 0, 3);
            key_swap(k, 2, 4);
            key_swap(k, 1, 2);
            key_swap(k, 2, 3);
            key_swap(k, 1, 2);
        }
    }
}

/// The smaller of two keys, without a branch: merge comparisons are coin
/// flips, so a select beats a mispredicted branch.
#[inline(always)]
fn key_select(take_a: bool, av: u64, bv: u64) -> u64 {
    let m = (take_a as u64).wrapping_neg();
    (av & m) | (bv & !m)
}

fn key_merge(a: &[u64], b: &[u64], out: &mut [u64]) {
    assert!(out.len() == a.len() + b.len());
    let mut ap = 0;
    let mut bp = 0;
    let mut o = 0;
    while ap < a.len() && bp < b.len() && o < out.len() {
        let av = a[ap];
        let bv = b[bp];
        let ta = av < bv;
        out[o] = key_select(ta, av, bv);
        o += 1;
        ap += ta as usize;
        bp += !ta as usize;
    }
    if ap < a.len() {
        out[ap + bp..].copy_from_slice(&a[ap..]);
    } else if bp < b.len() {
        out[ap + bp..].copy_from_slice(&b[bp..]);
    }
}

/// What key_merge(key_merge(l1, l2), key_merge(r1, r2)) gives, in one pass.
fn key_merge4(l1: &[u64], l2: &[u64], r1: &[u64], r2: &[u64], out: &mut [u64]) {
    assert!(out.len() == l1.len() + l2.len() + r1.len() + r2.len());
    let (mut i1, mut i2, mut i3, mut i4, mut o) = (0, 0, 0, 0, 0);
    while i1 < l1.len() && i2 < l2.len() && i3 < r1.len() && i4 < r2.len() && o < out.len() {
        let v1 = l1[i1];
        let v2 = l2[i2];
        let v3 = r1[i3];
        let v4 = r2[i4];
        let lt1 = v1 < v2;
        let rt1 = v3 < v4;
        let lv = key_select(lt1, v1, v2);
        let rv = key_select(rt1, v3, v4);
        let tl = lv < rv;
        out[o] = key_select(tl, lv, rv);
        o += 1;
        i1 += (tl & lt1) as usize;
        i2 += (tl & !lt1) as usize;
        i3 += (!tl & rt1) as usize;
        i4 += (!tl & !rt1) as usize;
    }
    // some run is empty
    let (n1, n2, n3, n4) = (l1.len(), l2.len(), r1.len(), r2.len());
    while (i1 < n1 || i2 < n2) && (i3 < n3 || i4 < n4) {
        let lt1 = i1 < n1 && (i2 >= n2 || l1[i1] < l2[i2]);
        let rt1 = i3 < n3 && (i4 >= n4 || r1[i3] < r2[i4]);
        let lv = if lt1 { l1[i1] } else { l2[i2] };
        let rv = if rt1 { r1[i3] } else { r2[i4] };
        if lv < rv {
            out[o] = lv;
            o += 1;
            if lt1 {
                i1 += 1;
            } else {
                i2 += 1;
            }
        } else {
            out[o] = rv;
            o += 1;
            if rt1 {
                i3 += 1;
            } else {
                i4 += 1;
            }
        }
    }
    if i1 < n1 || i2 < n2 {
        key_merge(&l1[i1..], &l2[i2..], &mut out[o..]);
    } else {
        key_merge(&r1[i3..], &r2[i4..], &mut out[o..]);
    }
}

/// Sort the keys exactly as keysort4 does, without its merges.
/// keysort4's leaves (at most 5 keys) are sorted by the high 32 bits only,
/// so keys with equal high parts can stay out of order in a leaf. Its
/// merges take the smallest head by the full key. Such a merge keeps each
/// "block" of a sequence together (a key larger than all keys before it,
/// and the smaller keys after it) and orders the blocks by their first
/// key; merges of merges do the same. So the result is the leaf keys
/// ordered by (first key of their block, position in the leaf). A block
/// lies inside a run of equal high parts, and a leaf spans fewer than 5
/// positions. So the result is the full-key order, except in runs of
/// equal high parts with keys less than 5 positions apart: those runs are
/// put in leaf-block order.
/// tmp, bh and rk are scratch of the same length as a. The result is in rk
/// (return 1) or tmp (return 2); a keeps the input.
fn keysort_blocks(a: &[u64], tmp: &mut [u64], bh: &mut [u64], rk: &mut [u64]) -> u8 {
    let n = a.len();
    assert!(n > 0 && tmp.len() == n && bh.len() == n && rk.len() == n);
    let mut h = [0u32; 1024];
    radix_histograms(a, &mut h);
    let hk0 = (a[0] >> 32) as u32;
    // the sorted keys go to rk or tmp; a keeps the input
    let mut at = 0;
    for d in 0..4 {
        let dig = ((hk0 >> (8 * d)) & 255) as usize;
        if h[256 * d + dig] as usize == n {
            continue;
        }
        let cnt: &[u32; 256] = (&h[256 * d..256 * (d + 1)]).try_into().unwrap();
        let shift = 32 + 8 * d;
        if at == 0 {
            // backwards: equal high parts end in ascending ~index order
            radix_pass_back(a, rk, cnt, shift);
            at = 1;
        } else if at == 1 {
            radix_pass(rk, tmp, cnt, shift);
            at = 2;
        } else {
            radix_pass(tmp, rk, cnt, shift);
            at = 1;
        }
    }
    if at == 0 {
        // all high parts are equal: the full-key order is the reverse
        for (r, &k) in rk.iter_mut().zip(a.iter().rev()) {
            *r = k;
        }
        at = 1;
    }
    if at == 1 {
        fix_runs(rk, a, tmp, bh);
    } else {
        fix_runs(tmp, a, rk, bh);
    }
    at
}

/// Put the runs of res (in full-key order) that have keys in one leaf in
/// leaf-block order. orig is the input; ent and bh are scratch.
fn fix_runs(res: &mut [u64], orig: &[u64], ent: &mut [u64], bh: &mut [u64]) {
    let mut i = 1;
    while i < res.len() {
        // keys of one run less than 5 positions apart differ by less than
        // 5; other keys rarely do, and are checked here
        if res[i].wrapping_sub(res[i - 1]) >= 5 {
            i += 1;
            continue;
        }
        let x = res[i - 1];
        if (x >> 32) != (res[i] >> 32) {
            i += 1;
            continue;
        }
        let mut s = i - 1;
        while s > 0 && (res[s - 1] >> 32) == (x >> 32) {
            s -= 1;
        }
        let mut e = i + 1;
        while e < res.len() && (res[e] >> 32) == (x >> 32) {
            e += 1;
        }
        order_run(orig, &mut res[s..e], &mut ent[..e - s], &mut bh[..e - s]);
        i = e + 1;
    }
}

/// The leaf of keysort4 over positions 0..n that holds position p, as
/// (start << 8) | length. keysort4 splits in four while half the range has
/// more than 5 positions, then keysort splits in two down to 5 or fewer;
/// this follows the same splits down to p.
fn leaf_of(n: i64, p: i64) -> (i64, i64) {
    // without branches on p: the CPU cannot predict which part holds p
    let mut lo = 0;
    let mut sz = n;
    while sz / 2 > 5 {
        // the four parts of keysort4 start at 0, a1, asz and b1
        let asz = sz / 2;
        let a1 = asz / 2;
        let b1 = asz + (sz - asz) / 2;
        let r = p - lo;
        let c1 = (r >= a1) as i64;
        let c2 = (r >= asz) as i64;
        let c3 = (r >= b1) as i64;
        let s = c1 * a1 + c2 * (asz - a1) + c3 * (b1 - asz);
        let e = a1 + c1 * (asz - a1) + c2 * (b1 - asz) + c3 * (sz - b1);
        lo += s;
        sz = e - s;
    }
    // keysort from here on: halves
    while sz > 5 {
        let asz = sz / 2;
        let c = (p - lo >= asz) as i64;
        lo += c * asz;
        sz = asz + c * (sz - 2 * asz);
    }
    (lo, sz)
}

#[inline(always)]
fn key_index(k: u64) -> i64 {
    !(k as u32) as i64
}

const HI: u64 = 0xffffffff00000000;

/// Order one run of equal high parts. r holds the run's keys in full-key
/// order (descending index); orig the input keys. ent and bh are scratch
/// of r's length. The keys go to ent in leaf order from the last leaf to
/// the first, which is close to the result, so the insertion sort by block
/// start is short.
fn order_run(orig: &[u64], r: &mut [u64], ent: &mut [u64], bh: &mut [u64]) {
    let hi = r[0] & HI;
    let mut m = 0;
    let mut k = 0;
    while k < r.len() {
        // a leaf spans at most 5 positions: a key with no next key of the
        // run within 4 positions is alone in its leaf
        if k + 1 == r.len() || key_index(r[k]) - key_index(r[k + 1]) >= 5 {
            ent[m] = r[k];
            bh[m] = r[k];
            m += 1;
            k += 1;
            continue;
        }
        let (lo, ln) = leaf_of(orig.len() as i64, key_index(r[k]));
        // the run's keys in this leaf follow in r
        let mut k1 = k + 1;
        while k1 < r.len() && key_index(r[k1]) >= lo {
            k1 += 1;
        }
        if k1 == k + 1 {
            ent[m] = r[k];
            bh[m] = r[k];
            m += 1;
        } else {
            // the leaf's order after its network sort, and the blocks
            let mut lf = [0u64; 5];
            let ln = ln as usize;
            lf[..ln].copy_from_slice(&orig[lo as usize..lo as usize + ln]);
            key_network_sort(&mut lf[..ln]);
            let mut top: u64 = 0;
            let mut first = true;
            for &key in &lf[..ln] {
                if (key & HI) != hi {
                    continue;
                }
                if first || key > top {
                    top = key;
                }
                first = false;
                ent[m] = key;
                bh[m] = top;
                m += 1;
            }
        }
        k = k1;
    }
    // stable insertion sort by block start
    for t in 1..m {
        let e = ent[t];
        let b = bh[t];
        let mut j = t;
        while j > 0 && bh[j - 1] > b {
            ent[j] = ent[j - 1];
            bh[j] = bh[j - 1];
            j -= 1;
        }
        ent[j] = e;
        bh[j] = b;
    }
    r.copy_from_slice(&ent[..m]);
}

fn radix_histograms(a: &[u64], h: &mut [u32; 1024]) {
    for &k in a {
        let hk = (k >> 32) as u32;
        h[(hk & 255) as usize] += 1;
        h[256 + ((hk >> 8) & 255) as usize] += 1;
        h[512 + ((hk >> 16) & 255) as usize] += 1;
        h[768 + (hk >> 24) as usize] += 1;
    }
}

#[inline(always)]
fn radix_starts(cnt: &[u32; 256]) -> [u32; 256] {
    let mut pos = [0u32; 256];
    let mut at: u32 = 0;
    for i in 0..256 {
        pos[i] = at;
        at += cnt[i];
    }
    pos
}

/// radix_pass, reading the source from its end.
fn radix_pass_back(src: &[u64], dst: &mut [u64], cnt: &[u32; 256], shift: usize) {
    assert!(src.len() == dst.len());
    let mut pos = radix_starts(cnt);
    for &k in src.iter().rev() {
        let d = ((k >> shift) & 255) as usize;
        // SAFETY: cnt is the histogram of this digit of src, so each position is below src.len().
        unsafe { set(dst, pos[d] as usize, k) };
        pos[d] += 1;
    }
}

/// One stable counting pass on the 8-bit digit at `shift`.
fn radix_pass(src: &[u64], dst: &mut [u64], cnt: &[u32; 256], shift: usize) {
    assert!(src.len() == dst.len());
    let mut pos = radix_starts(cnt);
    for &k in src {
        let d = ((k >> shift) & 255) as usize;
        // SAFETY: cnt is the histogram of this digit of src, so each position is below src.len().
        unsafe { set(dst, pos[d] as usize, k) };
        pos[d] += 1;
    }
}

/// The four parts of keysort4 of both arrays.
type Parts<'a> = [&'a mut [u64]; 4];
fn split4<'a>(a: &'a mut [u64], a1: usize, asz: usize, b1: usize) -> Parts<'a> {
    let (l, r) = a.split_at_mut(asz);
    let (p1, p2) = l.split_at_mut(a1);
    let (p3, p4) = r.split_at_mut(b1 - asz);
    [p1, p2, p3, p4]
}

/// keysort with two merge levels fused into one pass. The splits and
/// therefore the result are those of keysort.
fn keysort4(a: &mut [u64], b: &mut [u64], to_b: bool) {
    let sz = a.len();
    assert!(b.len() == sz);
    if sz <= 5 {
        key_network_sort(a);
        if to_b {
            b.copy_from_slice(a);
        }
        return;
    }
    let asz = sz / 2;
    let bsz = sz - asz;
    if asz <= 5 {
        keysort(a, b, to_b);
        return;
    }
    let a1 = asz / 2;
    let b1 = asz + bsz / 2;
    {
        let pa = split4(a, a1, asz, b1);
        let pb = split4(b, a1, asz, b1);
        for (x, y) in pa.into_iter().zip(pb) {
            keysort4(x, y, !to_b);
        }
    }
    if to_b {
        key_merge4(&a[..a1], &a[a1..asz], &a[asz..b1], &a[b1..], b);
    } else {
        key_merge4(&b[..a1], &b[a1..asz], &b[asz..b1], &b[b1..], a);
    }
}

/// Sort `a` into itself (to_b false, `b` is scratch) or into `b`
/// (to_b true, `a` is clobbered).
fn keysort(a: &mut [u64], b: &mut [u64], to_b: bool) {
    let sz = a.len();
    if sz <= 5 {
        key_network_sort(a);
        if to_b {
            b.copy_from_slice(a);
        }
        return;
    }
    let asz = sz / 2;
    {
        let (al, ar) = a.split_at_mut(asz);
        let (bl, br) = b.split_at_mut(asz);
        keysort(al, bl, !to_b);
        keysort(ar, br, !to_b);
    }
    if to_b {
        key_merge(&a[..asz], &a[asz..], b);
    } else {
        key_merge(&b[..asz], &b[asz..], a);
    }
}

#[inline(always)]
fn slope_sort_key(slope: f32) -> u64 {
    let bits = slope.to_bits();
    let sgn = ((bits as i32) >> 31) as u32;
    (bits ^ (sgn | 0x80000000)) as u64
}

/// The sort key of a point: its pseudo-angle around the center, then the
/// complemented index. Every step is a select or one rounded operation, so
/// the vector versions give the same bits.
#[inline(always)]
fn point_key(dx: f32, dy: f32, idx: usize) -> u64 {
    // quadrants[dy > 0][dx > 0] = {{-65536, 0}, {131072, 65536}}
    let qlo: f32 = if dx > 0.0 { 0.0 } else { -65536.0 };
    let qhi: f32 = if dx > 0.0 { 65536.0 } else { 131072.0 };
    let quadrant = if dy > 0.0 { qhi } else { qlo };
    // if dy < 0, negate both; then if dx < 0, rotate by 90 degrees
    let dyneg = dy < 0.0;
    let fx = if dyneg { -dx } else { dx };
    let fy = if dyneg { -dy } else { dy };
    let dxneg = fx < 0.0;
    let ndx = if dxneg { fy } else { fx };
    let ndy = if dxneg { -fx } else { fy };
    (slope_sort_key(quadrant + ndy / ndx) << 32) | (!(idx as u32)) as u64
}

simd_fn! {
    /// The keys of all points, and the dot product of the offsets from the
    /// center with the gradients: 8 lanes for the multiple-of-8 part
    /// (summed as the C library's AVX2 code does), then the rest in order.
    fn point_keys(pts: &[Pt], cx: f32, cy: f32, keys: &mut [u64]) -> f32 {
        let sz = pts.len();
        assert!(keys.len() == sz);
        let nv = sz - sz % 8;
        let mut lanes = [0.0f32; 8];
        let (pv, pt) = pts.split_at(nv);
        let (kv, kt) = keys.split_at_mut(nv);
        for (c, (p8, k8)) in pv.chunks_exact(8).zip(kv.chunks_exact_mut(8)).enumerate() {
            for l in 0..8 {
                let p = p8[l];
                let dx = p.x as f32 - cx;
                let dy = p.y as f32 - cy;
                lanes[l] += dx * p.gx as f32 + dy * p.gy as f32;
                k8[l] = point_key(dx, dy, 8 * c + l);
            }
        }
        let mut dot = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
        for (i, (p, k)) in pt.iter().zip(kt.iter_mut()).enumerate() {
            let dx = p.x as f32 - cx;
            let dy = p.y as f32 - cy;
            dot += dx * p.gx as f32 + dy * p.gy as f32;
            *k = point_key(dx, dy, nv + i);
        }
        dot
    }
}

/// A bucket number for a key, in 0..4k, that does not decrease when the
/// key increases. The key holds the float v = quadrant + slope (see
/// point_key), with the quadrants 65536 apart and the slope >= 0. The
/// slope t goes to t / (1 + t) in [0, 1): for points at angle a in a
/// quadrant this is sin a / (sin a + cos a), almost linear in a. Each step
/// is a rounded operation that does not decrease with v.
#[inline(always)]
fn key_bucket(key: u64, kf: f32, k: i32) -> u32 {
    let hb = (key >> 32) as u32;
    // the inverse of slope_sort_key
    let v = f32::from_bits(if hb & 0x80000000 != 0 { hb ^ 0x80000000 } else { !hb });
    let q = (v >= 0.0) as i32 + (v >= 65536.0) as i32 + (v >= 131072.0) as i32;
    let t = v - (-65536.0 + 65536.0 * q as f32);
    let i = ((t / (1.0 + t)) * kf) as i32;
    (q * k + i.clamp(0, k - 1)) as u32
}

simd_fn! {
    fn key_buckets(keys: &[u64], kf: f32, k: i32, bk: &mut [u32]) {
        assert!(bk.len() == keys.len());
        for (b, &key) in bk.iter_mut().zip(keys) {
            *b = key_bucket(key, kf, k);
        }
    }
}

const BUCKET_MIN_K: usize = 16;
/// The insertion sort of bucket_sort stops after this many moves per key
/// (the keys are then far from bucket order: the radix sort is faster).
const BUCKET_MOVES: usize = 4;

/// Sort the keys of a (in full-key order) into out: one counting pass by
/// bucket (bk, from key_buckets, in 0..cnt.len()), then an insertion sort,
/// which moves keys only inside a bucket. The result does not depend on
/// the buckets; only the time does. Returns false, with out not sorted,
/// if the insertion sort needs too many moves.
fn bucket_sort(a: &[u64], bk: &[u32], cnt: &mut [u32], out: &mut [u64]) -> bool {
    let n = a.len();
    assert!(bk.len() == n && out.len() == n && n < u32::MAX as usize);
    cnt.fill(0);
    for &b in bk {
        cnt[b as usize] += 1;
    }
    let mut first = 0;
    for c in cnt.iter_mut() {
        let v = *c;
        *c = first;
        first += v;
    }
    // from the end: keys with equal high parts get ascending ~index order
    for i in (0..n).rev() {
        // SAFETY: bk[i] < cnt.len() (checked in the counting loop), and the
        // positions of a bucket are below the sum of all counts, n.
        unsafe {
            let c = cnt.get_unchecked_mut(at(bk, i) as usize);
            set(out, *c as usize, at(a, i));
            *c += 1;
        }
    }
    let mut moves = 0;
    for i in 1..n {
        // SAFETY: 0 < j <= i < n.
        unsafe {
            let k = at(out, i);
            if k < at(out, i - 1) {
                let mut j = i;
                while j > 0 && at(out, j - 1) > k {
                    set(out, j, at(out, j - 1));
                    j -= 1;
                }
                set(out, j, k);
                moves += i - j;
                if moves > BUCKET_MOVES * n {
                    return false;
                }
            }
        }
    }
    true
}

simd_fn! {
    /// The bounding box of the points: xmin, xmax, ymin, ymax.
    fn point_bounds(pts: &[Pt]) -> (u16, u16, u16, u16) {
        let mut xmin: u16 = 0xffff;
        let mut xmax: u16 = 0;
        let mut ymin: u16 = 0xffff;
        let mut ymax: u16 = 0;
        for p in pts {
            xmin = xmin.min(p.x);
            xmax = xmax.max(p.x);
            ymin = ymin.min(p.y);
            ymax = ymax.max(p.y);
        }
        (xmin, xmax, ymin, ymax)
    }
}

// ---------------------------------------------------------------------
// Line fitting over the cumulative moments.

/// The cumulative moments of a cluster, in key order.
#[derive(Clone, Copy)]
struct Moments<'a> {
    mx: &'a [f64],
    my: &'a [f64],
    mxx: &'a [f64],
    mxy: &'a [f64],
    myy: &'a [f64],
    w: &'a [f64],
}

/// Fit a line to points [i0, i1] (wrapping). Returns the line parameters
/// (Ex, Ey, nx, ny) and the mean squared error.
fn fit_line(m: Moments, sz: usize, i0: usize, i1: usize) -> ([f64; 4], f64) {
    let (mut mx, mut my, mut mxx, mut mxy, mut myy, mut w);
    if i0 < i1 {
        mx = m.mx[i1];
        my = m.my[i1];
        mxx = m.mxx[i1];
        mxy = m.mxy[i1];
        myy = m.myy[i1];
        w = m.w[i1];
        if i0 > 0 {
            mx -= m.mx[i0 - 1];
            my -= m.my[i0 - 1];
            mxx -= m.mxx[i0 - 1];
            mxy -= m.mxy[i0 - 1];
            myy -= m.myy[i0 - 1];
            w -= m.w[i0 - 1];
        }
    } else {
        mx = m.mx[sz - 1] - m.mx[i0 - 1];
        my = m.my[sz - 1] - m.my[i0 - 1];
        mxx = m.mxx[sz - 1] - m.mxx[i0 - 1];
        mxy = m.mxy[sz - 1] - m.mxy[i0 - 1];
        myy = m.myy[sz - 1] - m.myy[i0 - 1];
        w = m.w[sz - 1] - m.w[i0 - 1];
        mx += m.mx[i1];
        my += m.my[i1];
        mxx += m.mxx[i1];
        mxy += m.mxy[i1];
        myy += m.myy[i1];
        w += m.w[i1];
    }
    let ex = mx / w;
    let ey = my / w;
    let cxx = mxx / w - ex * ex;
    let cxy = mxy / w - ex * ey;
    let cyy = myy / w - ey * ey;
    let root = (((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy) as f32).sqrt() as f64;
    let eig_small = 0.5 * (cxx + cyy - root);
    let eig = 0.5 * (cxx + cyy + root);
    let nx1 = cxx - eig;
    let ny1 = cxy;
    let m1 = nx1 * nx1 + ny1 * ny1;
    let nx2 = cxy;
    let ny2 = cyy - eig;
    let m2 = nx2 * nx2 + ny2 * ny2;
    let (nx, ny, mm) = if m1 > m2 { (nx1, ny1, m1) } else { (nx2, ny2, m2) };
    let length = (mm as f32).sqrt() as f64;
    let mut lp = [ex, ey, 0.0, 0.0];
    if !(length.abs() < 1e-12) {
        lp[2] = nx / length;
        lp[3] = ny / length;
    }
    (lp, eig_small)
}

/// fit_line's error for a window of nn points with these moments.
#[inline(always)]
fn moment_error(mx: f64, my: f64, mxx: f64, mxy: f64, myy: f64, w: f64, nn: f64) -> f64 {
    let ex = mx / w;
    let ey = my / w;
    let cxx = mxx / w - ex * ex;
    let cxy = mxy / w - ex * ey;
    let cyy = myy / w - ey * ey;
    let d = cxx - cyy;
    let root = ((d * d + 4.0 * (cxy * cxy)) as f32).sqrt() as f64;
    nn * (0.5 * (cxx + cyy - root))
}

simd_fn! {
    /// The window errors of the middle windows lo..=hi (no wrap), as
    /// fit_line's error.
    fn window_errors(amx: &[f64], amy: &[f64], amxx: &[f64], amxy: &[f64], amyy: &[f64], aw: &[f64], errs: &mut [f64], ksz: usize, lo: usize, hi: usize) {
        let nn = (2 * ksz + 1) as f64;
        let sz = errs.len();
        assert!(amx.len() == sz && amy.len() == sz && amxx.len() == sz && amxy.len() == sz && amyy.len() == sz && aw.len() == sz);
        assert!(lo >= ksz + 1 && hi + ksz < sz);
        if hi < lo {
            return;
        }
        let n = hi - lo + 1;
        let u0 = lo + ksz;
        let l0 = lo - ksz - 1;
        for k in 0..n {
            // SAFETY: u0 + k <= hi + ksz < sz, and l0 + k < lo + k <= hi.
            unsafe {
                let e = moment_error(
                    at(amx, u0 + k) - at(amx, l0 + k),
                    at(amy, u0 + k) - at(amy, l0 + k),
                    at(amxx, u0 + k) - at(amxx, l0 + k),
                    at(amxy, u0 + k) - at(amxy, l0 + k),
                    at(amyy, u0 + k) - at(amyy, l0 + k),
                    at(aw, u0 + k) - at(aw, l0 + k),
                    nn,
                );
                set(errs, lo + k, e);
            }
        }
    }
}

/// The window errors of the first and last windows, which wrap around
/// (and the first unwrapped one, which starts at 0): the moments as
/// fit_line sums them, then fit_line's error, for all at once.
fn edge_errors(m: Moments, errs: &mut [f64], ksz: usize, mid_lo: usize, mid_hi: usize) {
    let sz = errs.len();
    let mut mom = [[0.0f64; 64]; 6];
    let mut pos = [0usize; 64];
    let arr = [m.mx, m.my, m.mxx, m.mxy, m.myy, m.w];
    let mut n = 0;
    for i in 0..mid_lo {
        let i1 = i + ksz;
        if i < ksz {
            let j = i + sz - ksz;
            for (o, a) in mom.iter_mut().zip(arr) {
                o[n] = (a[sz - 1] - a[j - 1]) + a[i1];
            }
        } else if i > ksz {
            let i0 = i - ksz;
            for (o, a) in mom.iter_mut().zip(arr) {
                o[n] = a[i1] - a[i0 - 1];
            }
        } else {
            for (o, a) in mom.iter_mut().zip(arr) {
                o[n] = a[i1];
            }
        }
        pos[n] = i;
        n += 1;
    }
    for i in mid_hi + 1..sz {
        let i0 = i - ksz;
        let i1 = i + ksz - sz;
        for (o, a) in mom.iter_mut().zip(arr) {
            o[n] = (a[sz - 1] - a[i0 - 1]) + a[i1];
        }
        pos[n] = i;
        n += 1;
    }
    let mut out = [0.0f64; 64];
    let [mx, my, mxx, mxy, myy, w] = &mom;
    moment_errors(&mx[..n], &my[..n], &mxx[..n], &mxy[..n], &myy[..n], &w[..n], (2 * ksz + 1) as f64, &mut out[..n]);
    for k in 0..n {
        errs[pos[k]] = out[k];
    }
}

simd_fn! {
    /// fit_line's error for windows of nn points with these moments.
    fn moment_errors(amx: &[f64], amy: &[f64], amxx: &[f64], amxy: &[f64], amyy: &[f64], aw: &[f64], nn: f64, out: &mut [f64]) {
        let n = out.len();
        assert!(amx.len() == n && amy.len() == n && amxx.len() == n && amxy.len() == n && amyy.len() == n && aw.len() == n);
        for k in 0..n {
            // SAFETY: k < n, the length of all slices.
            unsafe {
                let e = moment_error(at(amx, k), at(amy, k), at(amxx, k), at(amxy, k), at(amyy, k), at(aw, k), nn);
                set(out, k, e);
            }
        }
    }
}

simd_fn! {
    /// The 7-tap gaussian low-pass of the window errors, wrapping around.
    fn filter_errors(errs: &[f64], y: &mut [f64], kern: &[f64; 7]) {
        let sz = errs.len();
        assert!(y.len() == sz && sz >= 7);
        for (o, e) in y[3..sz - 3].iter_mut().zip(errs.windows(7)) {
            let mut acc = e[0] * kern[0];
            acc += e[1] * kern[1];
            acc += e[2] * kern[2];
            acc += e[3] * kern[3];
            acc += e[4] * kern[4];
            acc += e[5] * kern[5];
            acc += e[6] * kern[6];
            *o = acc;
        }
        for e in 0..6 {
            let iy = if e < 3 { e } else { sz - 6 + e };
            let mut acc = 0.0;
            let mut j = if iy >= 3 { iy - 3 } else { iy + sz - 3 };
            for kv in kern {
                acc += errs[j] * kv;
                j += 1;
                if j == sz {
                    j = 0;
                }
            }
            y[iy] = acc;
        }
    }
}

/// exp(-j*j/2) for j in [-3, 3], rounded to f32 as the C library does.
fn qsm_kernel() -> [f64; 7] {
    let mut k = [0.0; 7];
    for (i, v) in k.iter_mut().enumerate() {
        let j = i as i64 - 3;
        *v = (-((j * j) as f64) / 2.0).exp() as f32 as f64;
    }
    k
}

/// Find the four corners. None if no good quad split exists.
fn quad_segment_maxima(qtp: &QuadThreshParams, sc: &mut QuadScratch, kern: &[f64; 7], sz: usize) -> Option<[usize; 4]> {
    let ksz = 20.min(sz / 12);
    if ksz < 2 {
        return None;
    }
    let m = Moments { mx: &sc.mx[..sz], my: &sc.my[..sz], mxx: &sc.mxx[..sz], mxy: &sc.mxy[..sz], myy: &sc.myy[..sz], w: &sc.mw[..sz] };

    let mid_lo = ksz + 1;
    let mid_hi = sz - ksz - 1;
    window_errors(m.mx, m.my, m.mxx, m.mxy, m.myy, m.w, &mut sc.errs[..sz], ksz, mid_lo, mid_hi);
    edge_errors(m, &mut sc.errs[..sz], ksz, mid_lo, mid_hi);

    // the filtered errors are in yfilt
    filter_errors(&sc.errs[..sz], &mut sc.yfilt[..sz], kern);
    let errs = &sc.yfilt[..sz];

    let mut nmaxima = 0;
    let maxima = &mut sc.maxima[..sz];
    let maxima_errs = &mut sc.maxima_errs[..sz];
    // local maxima, with wrap-around at both ends
    if errs[0] > errs[1] && errs[0] > errs[sz - 1] {
        maxima[0] = 0;
        maxima_errs[0] = errs[0];
        nmaxima = 1;
    }
    // write each candidate, and keep it by moving on (no branch): at
    // index i, nmaxima <= i + 1 < sz
    for i in 0..sz - 2 {
        // SAFETY: i + 2 < sz, and nmaxima <= i + 1.
        unsafe {
            let e = at(errs, i + 1);
            set(maxima, nmaxima, i + 1);
            set(maxima_errs, nmaxima, e);
            nmaxima += ((e > at(errs, i + 2)) & (e > at(errs, i))) as usize;
        }
    }
    if errs[sz - 1] > errs[0] && errs[sz - 1] > errs[sz - 2] {
        maxima[nmaxima] = sz - 1;
        maxima_errs[nmaxima] = errs[sz - 1];
        nmaxima += 1;
    }
    if nmaxima < 4 {
        return None;
    }

    let max_nmaxima = qtp.max_nmaxima.max(0) as usize;
    if nmaxima > max_nmaxima {
        // the threshold is the (max_nmaxima+1)-th largest error, found by
        // the C library's quickselect
        let sel = &mut sc.errs[..nmaxima];
        sel.copy_from_slice(&maxima_errs[..nmaxima]);
        let k = max_nmaxima as i64;
        let mut lo = 0i64;
        let mut hi = nmaxima as i64 - 1;
        while lo < hi {
            let pivot = sel[((lo + hi) / 2) as usize];
            let mut i = lo;
            let mut j = hi;
            while i <= j {
                while sel[i as usize] > pivot {
                    i += 1;
                }
                while sel[j as usize] < pivot {
                    j -= 1;
                }
                if i <= j {
                    sel.swap(i as usize, j as usize);
                    i += 1;
                    j -= 1;
                }
            }
            if k <= j {
                hi = j;
            } else if k >= i {
                lo = i;
            } else {
                break;
            }
        }
        let thresh = sel[k as usize];
        let mut out = 0;
        for i in 0..nmaxima {
            if maxima_errs[i] <= thresh {
                continue;
            }
            maxima[out] = maxima[i];
            out += 1;
        }
        nmaxima = out;
    }

    let mut best = [0usize; 4];
    let inf = f32::INFINITY as f64;
    let mut best_error = inf;
    let max_dot = qtp.cos_critical_rad as f64;
    let max_mse = qtp.max_line_fit_mse as f64;

    // The line fits between pairs of maxima: (a, b) for a < b, and the
    // closing pairs (b, a) for b >= a + 3. ferr holds the error, or
    // infinity where the fit is rejected (mse > max_mse): a sum with it is
    // never < best_error, which skips the quad as a test would.
    let nm = nmaxima;
    let nn = nm * nm;
    if sc.memo.len() < nn {
        sc.memo.resize(nn, PairFit::default());
        sc.ferr.resize(nn, 0.0);
        sc.pf.resize(11 * nn, 0.0);
        sc.pidx.resize(nn, 0);
    }
    let memo = &mut sc.memo[..nn];
    let ferr = &mut sc.ferr[..nn];
    let mx = &maxima[..nm];
    // the moments of each pair, then all fits at once
    let (pin, pout) = sc.pf[..11 * nn].split_at_mut(7 * nn);
    let pidx = &mut sc.pidx[..nn];
    let arr = [m.mx, m.my, m.mxx, m.mxy, m.myy, m.w];
    let mut np = 0;
    for ma in 0..nm {
        for mb in ma + 1..nm {
            // a < b: no wrap
            let i0 = mx[ma];
            let i1 = mx[mb];
            if i0 > 0 {
                for (q, a) in arr.iter().enumerate() {
                    pin[q * nn + np] = a[i1] - a[i0 - 1];
                }
            } else {
                for (q, a) in arr.iter().enumerate() {
                    pin[q * nn + np] = a[i1];
                }
            }
            pin[6 * nn + np] = (i1 - i0 + 1) as f64;
            pidx[np] = ma * nm + mb;
            np += 1;
            if mb >= ma + 3 {
                // the closing pair b..a wraps around
                let j0 = mx[mb];
                let j1 = mx[ma];
                for (q, a) in arr.iter().enumerate() {
                    pin[q * nn + np] = (a[sz - 1] - a[j0 - 1]) + a[j1];
                }
                pin[6 * nn + np] = (sz - j0 + j1 + 1) as f64;
                pidx[np] = mb * nm + ma;
                np += 1;
            }
        }
    }
    {
        let (pmx, r) = pin.split_at(nn);
        let (pmy, r) = r.split_at(nn);
        let (pmxx, r) = r.split_at(nn);
        let (pmxy, r) = r.split_at(nn);
        let (pmyy, r) = r.split_at(nn);
        let (pw, pn) = r.split_at(nn);
        let (onx, r) = pout.split_at_mut(nn);
        let (ony, r) = r.split_at_mut(nn);
        let (oerr, omse) = r.split_at_mut(nn);
        pair_lines(
            &pmx[..np],
            &pmy[..np],
            &pmxx[..np],
            &pmxy[..np],
            &pmyy[..np],
            &pw[..np],
            &pn[..np],
            &mut onx[..np],
            &mut ony[..np],
            &mut oerr[..np],
            &mut omse[..np],
        );
        for k in 0..np {
            let i = pidx[k];
            memo[i] = PairFit { nx: onx[k], ny: ony[k], err: oerr[k], mse: omse[k] };
            ferr[i] = if omse[k] > max_mse { inf } else { oerr[k] };
        }
    }

    for m0 in 0..nm.saturating_sub(3) {
        let i0 = mx[m0];
        for m1 in m0 + 1..nm - 2 {
            let f01 = memo[m0 * nm + m1];
            if f01.mse > max_mse {
                continue;
            }
            for m2 in m1 + 1..nm - 1 {
                let f12 = memo[m1 * nm + m2];
                if f12.mse > max_mse {
                    continue;
                }
                let dot = f01.nx * f12.nx + f01.ny * f12.ny;
                if dot.abs() > max_dot {
                    continue;
                }
                let e012 = f01.err + f12.err;
                let r2 = &ferr[m2 * nm..(m2 + 1) * nm];
                for m3 in m2 + 1..nm {
                    let err = e012 + r2[m3] + ferr[m3 * nm + m0];
                    if err < best_error {
                        best_error = err;
                        best = [i0, mx[m1], mx[m2], mx[m3]];
                    }
                }
            }
        }
    }

    if best_error == inf {
        return None;
    }
    if best_error / (sz as f64) < max_mse { Some(best) } else { None }
}

simd_fn! {
    /// fit_line for pairs of maxima, from their moments and point counts:
    /// the normal (nx, ny), the error and the mean squared error. The same
    /// operations as fit_line, with selects for its branches.
    fn pair_lines(pmx: &[f64], pmy: &[f64], pmxx: &[f64], pmxy: &[f64], pmyy: &[f64], pw: &[f64], pn: &[f64], onx: &mut [f64], ony: &mut [f64], oerr: &mut [f64], omse: &mut [f64]) {
        let n = pmx.len();
        assert!(pmy.len() == n && pmxx.len() == n && pmxy.len() == n && pmyy.len() == n && pw.len() == n && pn.len() == n);
        assert!(onx.len() == n && ony.len() == n && oerr.len() == n && omse.len() == n);
        for k in 0..n {
            // SAFETY: k < n, the length of all slices.
            unsafe {
                let w = at(pw, k);
                let ex = at(pmx, k) / w;
                let ey = at(pmy, k) / w;
                let cxx = at(pmxx, k) / w - ex * ex;
                let cxy = at(pmxy, k) / w - ex * ey;
                let cyy = at(pmyy, k) / w - ey * ey;
                let root = (((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy) as f32).sqrt() as f64;
                let eig_small = 0.5 * (cxx + cyy - root);
                let eig = 0.5 * (cxx + cyy + root);
                let nx1 = cxx - eig;
                let ny1 = cxy;
                let m1 = nx1 * nx1 + ny1 * ny1;
                let nx2 = cxy;
                let ny2 = cyy - eig;
                let m2 = nx2 * nx2 + ny2 * ny2;
                let big = m1 > m2;
                let nx = if big { nx1 } else { nx2 };
                let ny = if big { ny1 } else { ny2 };
                let m = if big { m1 } else { m2 };
                // length >= 0 (or NaN): the same test as !(abs(length) < 1e-12)
                let length = (m as f32).sqrt() as f64;
                let ok = !(length < 1e-12);
                set(onx, k, if ok { nx / length } else { 0.0 });
                set(ony, k, if ok { ny / length } else { 0.0 });
                set(oerr, k, at(pn, k) * eig_small);
                set(omse, k, eig_small);
            }
        }
    }
}

/// The gradient loops prefetch the three image rows of the point this
/// many points ahead (16 was slower, 8 gave less).
const PF_PTS: usize = 32;

simd_fn! {
    /// The image index of the pixel of each point: (ix, iy) = ((x + 1) / 2,
    /// (y + 1) / 2) of the point's doubled coordinates, or -1 where a
    /// neighbor of it is outside the image (gradient 0).
    fn point_centers(pts: &[Pt], iw: i32, ih: i32, ci: &mut [i32]) {
        assert!(ci.len() == pts.len());
        for (c, p) in ci.iter_mut().zip(pts) {
            let px = p.x as i32;
            let py = p.y as i32;
            let ix = (px >> 1) + (px & 1);
            let iy = (py >> 1) + (py & 1);
            let inside = (ix > 0) & (ix + 1 < iw) & (iy > 0) & (iy + 1 < ih);
            *c = if inside { iy * iw + ix } else { -1 };
        }
    }
}

/// The squared gradient at each point (0 at the border).
fn point_gradients(ci: &[i32], im: &[u8], iw: usize, ih: usize, wb: &mut [f64]) {
    assert!(wb.len() == ci.len() && im.len() >= iw * ih);
    for i in 0..ci.len() {
        // the image can be in the caches of other cores: prefetch the
        // rows of a later point
        if i + PF_PTS < ci.len() {
            let qc = ci[i + PF_PTS] as isize as usize;
            prefetch(im, qc.wrapping_sub(iw));
            prefetch(im, qc);
            prefetch(im, qc.wrapping_add(iw));
        }
        let c = ci[i];
        let mut g2 = 0;
        if c >= 0 {
            let c = c as usize;
            // SAFETY: point_centers gives an index with all four neighbors inside iw x ih.
            unsafe {
                let gx = at(im, c + 1) as i32 - at(im, c - 1) as i32;
                let gy = at(im, c + iw) as i32 - at(im, c - iw) as i32;
                g2 = gx * gx + gy * gy;
            }
        }
        wb[i] = g2 as f64;
    }
}

simd_fn! {
    fn sqrt_plus_one(v: &mut [f64]) {
        for x in v.iter_mut() {
            *x = x.sqrt() + 1.0;
        }
    }
}

/// Fit a quad to one cluster. `im` is the (decimated) image, iw x ih, rows
/// iw bytes apart.
fn fit_quad(
    qtp: &QuadThreshParams,
    sc: &mut QuadScratch,
    kern: &[f64; 7],
    pts: &[Pt],
    im: &[u8],
    iw: usize,
    ih: usize,
    tag_width: i64,
    normal_border: bool,
    reversed_border: bool,
    quad: &mut Quad,
) -> bool {
    let sz = pts.len();
    let (xmin, xmax, ymin, ymax) = point_bounds(pts);
    if (xmax as i64 - xmin as i64) * (ymax as i64 - ymin as i64) < tag_width {
        return false;
    }

    let cx = ((xmin as i64 + xmax as i64) as f64 * 0.5 + 0.05118) as f32;
    let cy = ((ymin as i64 + ymax as i64) as f64 * 0.5 + -0.028581) as f32;

    let dot = point_keys(pts, cx, cy, &mut sc.keys[..sz]);

    quad.reversed_border = dot < 0.0;
    if !reversed_border && quad.reversed_border {
        return false;
    }
    if !normal_border && !quad.reversed_border {
        return false;
    }

    let mut at_ = 0;
    if sz >= RADIX_MIN {
        let k = (sz.next_power_of_two() / 4).max(BUCKET_MIN_K);
        key_buckets(&sc.keys[..sz], k as f32, k as i32, &mut sc.bk[..sz]);
        if bucket_sort(&sc.keys[..sz], &sc.bk[..sz], &mut sc.cnt[..4 * k], &mut sc.rk[..sz]) {
            fix_runs(&mut sc.rk[..sz], &sc.keys[..sz], &mut sc.tmp[..sz], &mut sc.bh[..sz]);
            at_ = 1;
        } else {
            at_ = keysort_blocks(&sc.keys[..sz], &mut sc.tmp[..sz], &mut sc.bh[..sz], &mut sc.rk[..sz]);
        }
    } else if sz >= 2 {
        keysort4(&mut sc.keys[..sz], &mut sc.tmp[..sz], false);
    }
    let keys = match at_ {
        1 => &sc.rk[..sz],
        2 => &sc.tmp[..sz],
        _ => &sc.keys[..sz],
    };

    // Cumulative weighted moments of the points in key order.
    {
        let wb = &mut sc.wbuf[..sz];
        let ci = &mut sc.cidx[..sz];
        point_centers(pts, iw as i32, ih as i32, ci);
        // squared gradients (0 at the border), then the weights sqrt(g2) + 1
        point_gradients(ci, im, iw, ih, wb);
        sqrt_plus_one(wb);
        let (mx, my, mxx, mxy, myy, mw) = (&mut sc.mx[..sz], &mut sc.my[..sz], &mut sc.mxx[..sz], &mut sc.mxy[..sz], &mut sc.myy[..sz], &mut sc.mw[..sz]);
        let (mut smx, mut smy, mut smxx, mut smyy, mut smxy, mut sw) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for k in 0..sz {
            let src = !(keys[k] as u32) as usize;
            // SAFETY: the keys hold the complements of the indices 0..sz (point_keys); the sorts only move keys.
            let (w, p) = unsafe { (at(wb, src), at(pts, src)) };
            let fx = p.x as f64 * 0.5 + 0.5;
            let fy = p.y as f64 * 0.5 + 0.5;
            smx += w * fx;
            smy += w * fy;
            smxx += w * fx * fx;
            smxy += w * fx * fy;
            smyy += w * fy * fy;
            sw += w;
            mx[k] = smx;
            my[k] = smy;
            mxx[k] = smxx;
            mxy[k] = smxy;
            myy[k] = smyy;
            mw[k] = sw;
        }
    }

    let Some(indices) = quad_segment_maxima(qtp, sc, kern, sz) else { return false };

    let mut lines = [[0.0f64; 4]; 4];
    let m = Moments { mx: &sc.mx[..sz], my: &sc.my[..sz], mxx: &sc.mxx[..sz], mxy: &sc.mxy[..sz], myy: &sc.myy[..sz], w: &sc.mw[..sz] };
    for i in 0..4 {
        let (lp, mse) = fit_line(m, sz, indices[i], indices[(i + 1) & 3]);
        if mse > qtp.max_line_fit_mse as f64 {
            return false;
        }
        lines[i] = lp;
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
        if det.abs() < 0.001 {
            return false;
        }
        let w00 = a11 / det;
        let w01 = -a01 / det;
        let l0 = w00 * b0 + w01 * b1;
        quad.p[i][0] = (lines[i][0] + l0 * a00) as f32;
        quad.p[i][1] = (lines[i][1] + l0 * a10) as f32;
    }

    // reject quads that are too small
    let side = |ia: usize, ib: usize| -> f64 { (sq((quad.p[ib][0] - quad.p[ia][0]) as f64) + sq((quad.p[ib][1] - quad.p[ia][1]) as f64)).sqrt() };
    let mut area = 0.0;
    let length = [side(0, 1), side(1, 2), side(2, 0)];
    let p = (length[0] + length[1] + length[2]) / 2.0;
    area += (p * (p - length[0]) * (p - length[1]) * (p - length[2])).sqrt();
    let length = [side(2, 3), side(3, 0), side(0, 2)];
    let p = (length[0] + length[1] + length[2]) / 2.0;
    area += (p * (p - length[0]) * (p - length[1]) * (p - length[2])).sqrt();
    if area < 0.95 * tag_width as f64 * tag_width as f64 {
        return false;
    }

    // reject quads whose corners are not convex enough
    let ccr = qtp.cos_critical_rad as f64;
    for i in 0..4 {
        let i0 = i;
        let i1 = (i + 1) & 3;
        let i2 = (i + 2) & 3;
        let dx1 = (quad.p[i1][0] - quad.p[i0][0]) as f64;
        let dy1 = (quad.p[i1][1] - quad.p[i0][1]) as f64;
        let dx2 = (quad.p[i2][0] - quad.p[i1][0]) as f64;
        let dy2 = (quad.p[i2][1] - quad.p[i1][1]) as f64;
        let den = ((dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2)).sqrt();
        if den == 0.0 {
            return false;
        }
        let cos_dtheta = (dx1 * dx2 + dy1 * dy2) / den;
        if (cos_dtheta > ccr || cos_dtheta < -ccr) || dx1 * dy2 < dy1 * dx2 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn sq(x: f64) -> f64 {
    x * x
}

/// From this many points on, the radix sort is faster than keysort4.
const RADIX_MIN: usize = 64;

/// Fit quads to every cluster, in cluster order. Cluster c is the points
/// cstart[c] - cstart[0] .. cstart[c + 1] - cstart[0] - gap of cpts.
/// `st` is for scratch; `quads` must be on another stack.
pub(crate) fn fit_quads(
    st: &Stack,
    qtp: &QuadThreshParams,
    cpts: &[Pt],
    cstart: &[u32],
    gap: usize,
    im: &[u8],
    w: usize,
    h: usize,
    tag_width: i64,
    normal_border: bool,
    reversed_border: bool,
    quads: &mut SVec<Quad>,
) {
    let min_px = (qtp.min_cluster_pixels.max(0) as usize).max(1);
    let max_px = 2 * (2 * w + 2 * h);
    let size = |c: &[u32]| ((c[1] - c[0]) as usize).wrapping_sub(gap);
    let fits = |n: usize| n >= min_px && n <= max_px && (n as isize) > 0;
    let maxn = cstart.windows(2).map(size).filter(|&n| fits(n)).max().unwrap_or(0);
    if maxn == 0 {
        return;
    }
    let mut sc = QuadScratch::new(st, maxn, qtp.max_nmaxima.max(0) as usize);
    let kern = qsm_kernel();
    let base = cstart[0];
    for c in cstart.windows(2) {
        let n = size(c);
        if !fits(n) {
            continue;
        }
        let s0 = (c[0] - base) as usize;
        let mut q = Quad::default();
        if fit_quad(qtp, &mut sc, &kern, &cpts[s0..s0 + n], im, w, h, tag_width, normal_border, reversed_border, &mut q) {
            quads.push(q);
        }
    }
}

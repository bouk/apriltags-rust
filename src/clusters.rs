//! Boundary clusters: the points between each pair of adjacent black and
//! white components, grouped by the pair.
//!
//! This mirrors the C library's run-driven do_gradient_clusters: the
//! points are emitted in the same (y, x, neighbor) order with the same
//! lazy component-size gates. The C library splits the rows into tasks and
//! merges the per-task hash tables; the merged result is the same as one
//! sweep over all rows, with the clusters ordered by (hash bucket, id) for
//! the bucket count the task size selects. That order is reproduced here.

use crate::simd::{at, set, simd_fn};
use crate::stack::{SVec, Stack, Stacks, filled};
use crate::types::{Pt, Run, UfNode, pt_of_bits};
use crate::unionfind::TASKS_PER_THREAD;

// The lanes of the arrays of a cluster table: they grow at the same time.
const L_PTS: usize = 1;
const L_SEGS: usize = 2;
const L_IDS: usize = 3;
const L_NEXTS: usize = 4;
const L_COUNTS: usize = 5;

const NONE: u32 = 0xffffffff;

/// The cluster table: a chained hash table with the C library's bucket
/// function, the emitted points, and the segments of points that go to one
/// cluster: (slot << 32) | count, in emission order.
pub(crate) struct ClusterTable<'a> {
    pub heads: SVec<'a, u32>,
    pub ids: SVec<'a, u64>,
    pub nexts: SVec<'a, u32>,
    pub counts: SVec<'a, u32>,
    pub pts: SVec<'a, Pt>,
    pub segs: SVec<'a, u64>,
    pub mask: u64,
    last_id: u64,
    last_slot: i64,
}

impl<'a> ClusterTable<'a> {
    /// A table with `m` buckets (a power of 2).
    pub fn new(st: &'a Stacks, m: usize) -> Self {
        ClusterTable {
            heads: filled(st.scratch(), m, NONE),
            ids: Vec::new_in(st.lane(L_IDS)),
            nexts: Vec::new_in(st.lane(L_NEXTS)),
            counts: Vec::new_in(st.lane(L_COUNTS)),
            pts: Vec::new_in(st.lane(L_PTS)),
            segs: Vec::new_in(st.lane(L_SEGS)),
            mask: (m - 1) as u64,
            last_id: 0,
            last_slot: -1,
        }
    }
}

#[inline(always)]
fn u64hash_2(x: u64) -> u64 {
    x.wrapping_mul(2654435761) >> 32
}

/// The slot of the cluster with this id; a new cluster if there is none.
pub(crate) fn cluster_slot_id(ct: &mut ClusterTable, id: u64) -> usize {
    if ct.last_slot >= 0 && ct.last_id == id {
        return ct.last_slot as usize;
    }
    let slot = cluster_find(ct, id);
    ct.last_id = id;
    ct.last_slot = slot as i64;
    slot
}

/// cluster_slot_id without the last-slot cache.
#[inline]
fn cluster_find(ct: &mut ClusterTable, id: u64) -> usize {
    let bucket = (u64hash_2(id) & ct.mask) as usize;
    let mut e = ct.heads[bucket];
    while e != NONE && ct.ids[e as usize] != id {
        e = ct.nexts[e as usize];
    }
    if e != NONE {
        return e as usize;
    }
    let slot = ct.ids.len();
    ct.ids.push(id);
    ct.nexts.push(ct.heads[bucket]);
    ct.counts.push(0);
    ct.heads[bucket] = slot as u32;
    slot
}

/// The representative of every run and of every virtual last-column node
/// (nodes [0, n)), and whether its component is big enough (size + 1 >=
/// min_cluster_pixels). The C library resolves these lazily; they do not
/// change during clustering, so resolving them up front gives the same.
pub(crate) fn resolve_runs(uf: &[UfNode], n: usize, min_cluster_pixels: i64, rep: &mut [u32], ok: &mut [u8]) {
    assert!(uf.len() >= n && rep.len() >= n && ok.len() >= n);
    for i in 0..n {
        // the nodes before i are resolved: stop at the first one
        let mut j = i;
        // SAFETY: parents are nodes of uf, and j < i <= n when rep is read.
        let root = unsafe {
            loop {
                if j < i {
                    break at(rep, j);
                }
                let p = at(uf, j).parent as usize;
                if p == j {
                    break p as u32;
                }
                j = p;
            }
        };
        rep[i] = root;
        ok[i] = (uf[root as usize].size as i64 + 1 >= min_cluster_pixels) as u8;
    }
}

/// The bucket count of the C library's per-task cluster tables.
pub(crate) fn cluster_map_size(w: usize, h: usize, nthreads: usize) -> usize {
    let sz = h - 1;
    let chunksize = 1 + sz / (TASKS_PER_THREAD * nthreads);
    let mut n = 1024;
    while n < chunksize * w / 64 && n < 65536 {
        n <<= 1;
    }
    n
}

/// Emit the boundary points of rows ybase..ybase+n-1 (each row against
/// the row below it) into the table. `t` holds rows ybase..ybase+n of the
/// thresholded image. row_off[i] is where row ybase+i starts in the global
/// run numbering, for i in 0..n+1 (n+2 entries); runs, rep and ok are
/// indexed by global run number minus row_off[0]. vrep and vok are the
/// virtual nodes (last column) of rows ybase..ybase+n.
///
/// The C library visits each pixel (x, y), x in 1..w-2, and its neighbors
/// (1,0), (0,1), (-1,1), (1,1) in that order. A neighbor gives a point if
/// the two pixels are black and white, and both components are big
/// enough. The (-1,1) point is left out if the pixel to the left gave a
/// (1,1) point (the same pixel pair). The run-driven C code of faster3
/// also gives the (1,0) point of x = 0 (a run that ends at column 0).
/// Here, a SIMD pass makes a 4-bit mask per pixel from per-pixel labels,
/// and only pixels with a point are visited.
pub(crate) fn gradient_points(
    st: &Stack,
    ct: &mut ClusterTable,
    t: &[u8],
    w: usize,
    ybase: usize,
    n: usize,
    runs: &[Run],
    row_off: &[u32],
    rep: &[u32],
    ok: &[u8],
    vrep: &[u32],
    vok: &[u8],
) {
    assert!(row_off.len() == n + 2 && vrep.len() == n + 1 && vok.len() == n + 1 && t.len() == (n + 1) * w);
    let rbase = row_off[0];
    // labels of rows y (a) and y+1 (b): the representative of the pixel
    // and 1 if its component is big enough, else 0
    // each row has 16 entries of slack for label_row
    let ws = w + 16;
    let mut lab = filled(st, 2 * ws, 0u32);
    let mut okb = filled(st, 2 * ws, 0u8);
    let mut e = filled(st, w + 8, 0u8);
    // the masks of two pixels in one byte (low nibble first), with 8
    // bytes of zero slack
    let np = w.div_ceil(2);
    let mut ep = filled(st, np + 8, 0u8);
    let f1 = (row_off[1] - rbase) as usize;
    label_row(&runs[..f1], &rep[..f1], &ok[..f1], vrep[0], vok[0], w, &mut lab[..ws], &mut okb[..ws]);
    for ly in 0..n {
        // row y is in half ly % 2, row y+1 in the other
        let ca = (ly & 1) * ws;
        let cb = ws - ca;
        let r0 = (row_off[ly + 1] - rbase) as usize;
        let r1 = (row_off[ly + 2] - rbase) as usize;
        label_row(&runs[r0..r1], &rep[r0..r1], &ok[r0..r1], vrep[ly + 1], vok[ly + 1], w, &mut lab[cb..cb + ws], &mut okb[cb..cb + ws]);
        let ra = &t[ly * w..(ly + 1) * w];
        let rb = &t[(ly + 1) * w..(ly + 2) * w];
        point_masks(ra, rb, &okb[ca..ca + w], &okb[cb..cb + w], &mut e[..w]);
        pack_nibbles(&e[..2 * np], &mut ep[..np]);
        emit_row(ct, ra, &lab, ca, cb, &ep, w, ybase + ly);
    }
}

/// The labels of one row from its runs; pixels without a run (127) get
/// ok 0. The last column is the virtual node.
fn label_row(runs: &[Run], rep: &[u32], ok: &[u8], vr: u32, vo: u8, w: usize, lab: &mut [u32], okb: &mut [u8]) {
    assert!(lab.len() == w + 16 && okb.len() == w + 16 && rep.len() == runs.len() && ok.len() == runs.len());
    // The runs are short (camera noise), so a fill loop per run would
    // mispredict at each run end. Each run instead writes a block of 8
    // (more only if it is longer), then 8 zeros of ok after it, for a
    // possible gap. The runs go left to right, so the next run writes
    // over the extra entries.
    okb[..w].fill(0);
    let lp = lab.as_mut_ptr();
    let op = okb.as_mut_ptr();
    for ((r, &rp), &o) in runs.iter().zip(rep).zip(ok) {
        let s = r.start as usize;
        let e = r.end as usize + 1;
        assert!(e < w && s < e);
        let o8 = (o as u64).wrapping_mul(0x0101010101010101);
        // SAFETY: the writes end before e + 8 + 7 <= w + 14 < w + 16.
        unsafe {
            let mut x = s;
            loop {
                (lp.add(x) as *mut [u32; 8]).write_unaligned([rp; 8]);
                (op.add(x) as *mut u64).write_unaligned(o8);
                x += 8;
                if x >= e {
                    break;
                }
            }
            (op.add(e) as *mut u64).write_unaligned(0);
        }
    }
    lab[w - 1] = vr;
    okb[w - 1] = vo;
}

/// 1 if one of a and b is black and the other white (0, 127 or 255), else 0.
#[inline(always)]
fn opp(a: u8, b: u8) -> u8 {
    ((a ^ b) == 255) as u8
}

simd_fn! {
    /// The point mask of each pixel x in 1..w-2 of row a against row b:
    /// bit 0 (1,0), bit 1 (0,1), bit 2 (-1,1), bit 3 (1,1). e[0] has only
    /// the (1,0) bit, and e[w-1] is 0.
    fn point_masks(a: &[u8], b: &[u8], oa: &[u8], ob: &[u8], e: &mut [u8]) {
        let w = a.len();
        assert!(w >= 3 && b.len() == w && oa.len() == w && ob.len() == w && e.len() == w);
        for x in 0..w - 2 {
            // SAFETY: x + 2 < w, the length of all five slices.
            unsafe {
                let v = at(a, x + 1);
                let c10 = opp(v, at(a, x + 2)) & at(oa, x + 2);
                let c01 = opp(v, at(b, x + 1)) & at(ob, x + 1);
                let c11 = opp(v, at(b, x + 2)) & at(ob, x + 2);
                let cm1 = opp(v, at(b, x)) & at(ob, x);
                // the (1,1) point of the pixel to the left
                let p11 = opp(at(a, x), at(b, x + 1)) & at(oa, x) & at(ob, x + 1);
                let m = c10 | (c01 << 1) | ((cm1 & (p11 ^ 1)) << 2) | (c11 << 3);
                set(e, x + 1, m & at(oa, x + 1).wrapping_mul(15));
            }
        }
        // x = 1 has no pixel to the left in the C loop
        if (a[1] ^ b[0]) == 255 && oa[1] != 0 && ob[0] != 0 {
            e[1] |= 4;
        }
        e[0] = (opp(a[0], a[1]) != 0 && oa[0] != 0 && oa[1] != 0) as u8;
        e[w - 1] = 0;
    }
}

simd_fn! {
    /// p[i] = e[2i] | e[2i+1] << 4: the masks of 16 pixels in a u64.
    fn pack_nibbles(e: &[u8], p: &mut [u8]) {
        assert!(e.len() == 2 * p.len());
        for (p, e) in p.iter_mut().zip(e.chunks_exact(2)) {
            *p = e[0] | (e[1] << 4);
        }
    }
}

// gx | gy << 16 (16-bit each) for neighbor j and pixel value a (0 or 255)
// at index 2j + (a & 1): vdiff = 255 - 2a is 255 or -255
const GTAB: [u32; 8] = [0x000000ff, 0x0000ff01, 0x00ff0000, 0xff010000, 0x00ffff01, 0xff0100ff, 0x00ff00ff, 0xff01ff01];

/// Emit the points of row y in pixel order. lab holds the labels of row
/// y from ca and of row y+1 from cb. e holds the masks of pixels 2i and
/// 2i+1 in byte i (pack_nibbles), with 8 bytes of zero slack. Each set bit
/// is one point: bit j of pixel x is neighbor (dx, dy) = (1,0), (0,1),
/// (-1,1), (1,1) for j = 0..3. The bits are taken one at a time (in pixel,
/// then neighbor order), 16 pixels a word, with dx and dy from j, so that
/// there is no branch for each neighbor.
#[inline]
fn emit_row(ct: &mut ClusterTable, a: &[u8], lab: &[u32], ca: usize, cb: usize, e: &[u8], w: usize, y: usize) {
    let ws = w + 16;
    assert!(a.len() == w && e.len() == w.div_ceil(2) + 8 && lab.len() == 2 * ws && ca + cb == ws && (ca == 0 || cb == 0));
    // a row gives at most 4 points a pixel. With the array on its own
    // stack, this moves the top of the stack only.
    ct.pts.reserve(4 * w);
    let base = ct.pts.len();
    // SAFETY: the reserve made room for 4 * w points after base.
    let out = unsafe { ct.pts.as_mut_ptr().add(base) };
    let mut np = 0;
    // the last cluster and its points since the last flush to counts
    let mut lid = ct.last_id;
    let mut lslot = ct.last_slot;
    let mut lcnt: u32 = 0;
    // per neighbor j: the label offset dy * (cb - ca) + dx, and
    // (2y + dy) << 16 | (2px + dx) less 2px (dx = -1 borrows from the
    // y part, which dy = 1 gives back)
    let dd = cb as isize - ca as isize;
    let offs: [isize; 4] = [1, dd, dd - 1, dd + 1];
    let rowb = (2 * y as u64) << 16;
    let dxy: [u64; 4] = [rowb + 1, rowb + 65536, rowb + 65535, rowb + 65537];
    let labp = lab.as_ptr();
    let mut x = 0;
    while x < w {
        // SAFETY: e has 8 bytes from x / 2: x / 2 < (w + 1) / 2.
        let mut d = u64::from_le(unsafe { (e.as_ptr().add(x / 2) as *const u64).read_unaligned() });
        while d != 0 {
            let bit = d.trailing_zeros() as usize;
            d &= d - 1;
            let px = x + (bit >> 2);
            let j = bit & 3;
            let xy = 2 * px as u64 + dxy[j];
            // SAFETY: the masks of pixels >= w - 1 are 0, so px < w - 1; then both
            // labels are in the two rows of lab (px >= 1 for dx = -1: e[0] has bit 0 only).
            let (av, rep0, rep1) = unsafe {
                debug_assert!(px < w - 1 && (ca + px) as isize + offs[j] >= 0 && ((ca + px) as isize + offs[j]) < 2 * ws as isize);
                (*a.get_unchecked(px), *labp.add(ca + px), *labp.offset((ca + px) as isize + offs[j]))
            };
            let g = GTAB[(j << 1) | (av & 1) as usize];
            let id: u64 = if rep0 < rep1 { ((rep1 as u64) << 32) + rep0 as u64 } else { ((rep0 as u64) << 32) + rep1 as u64 };
            if id != lid || lslot < 0 {
                if lcnt != 0 {
                    ct.counts[lslot as usize] += lcnt;
                    ct.segs.push(((lslot as u64) << 32) | lcnt as u64);
                }
                lcnt = 0;
                lslot = cluster_find(ct, id) as i64;
                lid = id;
            }
            lcnt += 1;
            // x, y in the low 32 bits, gx, gy in the high
            // SAFETY: at most 4 points a pixel, so np < 4 * w.
            unsafe { out.add(np).write(pt_of_bits((xy & 0xffffffff) | ((g as u64) << 32))) };
            np += 1;
        }
        x += 16;
    }
    // SAFETY: np points were written after base.
    unsafe { ct.pts.set_len(base + np) };
    if lcnt != 0 {
        ct.counts[lslot as usize] += lcnt;
        ct.segs.push(((lslot as u64) << 32) | lcnt as u64);
    }
    ct.last_id = lid;
    ct.last_slot = lslot;
}

/// The unused points after each cluster of order_clusters.
pub(crate) const PT_PAD: usize = 16;

/// Group the points by cluster and order the clusters as the C library
/// does. Fills `cpts` with the points of all clusters, each followed by
/// PT_PAD unused points, and `cstart` with each cluster's start (one more
/// entry than clusters). Clusters without points are dropped.
pub(crate) fn order_clusters(st: &Stack, ct: &ClusterTable, cpts: &mut SVec<Pt>, cstart: &mut SVec<u32>) {
    let mut pos = filled(st, ct.ids.len(), 0u32);
    let mut order = Vec::with_capacity_in(ct.ids.len(), st);
    cluster_order(ct, &mut order);
    let mut at: u32 = 0;
    cstart.reserve(order.len() + 1);
    for &s in order.iter() {
        let c = ct.counts[s as usize];
        if c == 0 {
            continue;
        }
        cstart.push(at);
        pos[s as usize] = at;
        at += c + PT_PAD as u32;
    }
    cstart.push(at);
    cpts.resize(at as usize, Pt::default());
    scatter_padded(ct, &mut pos, cpts);
}

/// Put the points of each segment at pos[slot] of out, and move that
/// position on. Each cluster is followed by PT_PAD unused points: a
/// segment of at most PT_PAD points copies PT_PAD points (no branch on
/// its length). The extra points go to the later points of the cluster,
/// which later segments write, or to the unused points.
fn scatter_padded(ct: &ClusterTable, pos: &mut [u32], out: &mut [Pt]) {
    let src = &ct.pts[..];
    let mut at = 0;
    for &sg in ct.segs.iter() {
        let s = (sg >> 32) as usize;
        let n = (sg & 0xffffffff) as usize;
        let p = pos[s] as usize;
        if n <= PT_PAD && at + PT_PAD <= src.len() {
            let d: &mut [Pt; PT_PAD] = (&mut out[p..p + PT_PAD]).try_into().unwrap();
            let f: &[Pt; PT_PAD] = (&src[at..at + PT_PAD]).try_into().unwrap();
            *d = *f;
        } else {
            out[p..p + n].copy_from_slice(&src[at..at + n]);
        }
        pos[s] = (p + n) as u32;
        at += n;
    }
}

/// scatter_padded without the unused points.
fn scatter_points(ct: &ClusterTable, pos: &mut [u32], out: &mut [Pt]) {
    let src = &ct.pts[..];
    let mut at = 0;
    for &sg in ct.segs.iter() {
        let s = (sg >> 32) as usize;
        let n = (sg & 0xffffffff) as usize;
        let p = pos[s] as usize;
        out[p..p + n].copy_from_slice(&src[at..at + n]);
        pos[s] = (p + n) as u32;
        at += n;
    }
}

/// The slots in output order: by hash bucket, then by id.
fn cluster_order(ct: &ClusterTable, order: &mut SVec<u32>) {
    for &head in ct.heads.iter() {
        let first = order.len();
        let mut e = head;
        while e != NONE {
            order.push(e);
            e = ct.nexts[e as usize];
        }
        let grp = &mut order[first..];
        // insertion sort by id
        for i in 1..grp.len() {
            let v = grp[i];
            let mut j = i;
            while j > 0 && ct.ids[grp[j - 1] as usize] > ct.ids[v as usize] {
                grp[j] = grp[j - 1];
                j -= 1;
            }
            grp[j] = v;
        }
    }
}

/// The output index of each slot (0xffffffff for an empty one) in `rank`,
/// and the start of each output cluster plus the end in `cstart` (no
/// unused points).
pub(crate) fn cluster_ranks(st: &Stack, ct: &ClusterTable, rank: &mut [u32], cstart: &mut SVec<u32>) {
    let mut order = Vec::with_capacity_in(ct.ids.len(), st);
    cluster_order(ct, &mut order);
    let mut at: u32 = 0;
    let mut n: u32 = 0;
    cstart.reserve(order.len() + 1);
    for &s in order.iter() {
        let c = ct.counts[s as usize];
        if c == 0 {
            continue;
        }
        cstart.push(at);
        rank[s as usize] = n;
        n += 1;
        at += c;
    }
    cstart.push(at);
}

/// The number of clusters with points, and whether their points with
/// PT_PAD unused points after each cluster fit in `room` points.
pub(crate) fn band_gap(ct: &ClusterTable, room: usize) -> (usize, usize) {
    let nc = ct.counts.iter().filter(|&&c| c != 0).count();
    (nc, if ct.pts.len() + PT_PAD * nc <= room { PT_PAD } else { 0 })
}

/// The clusters of one band, for merging: ids and counts in slot order,
/// and the points grouped by slot (emission order within a slot), each
/// cluster followed by gap unused points (0 or PT_PAD). Slots without
/// points are left out. Returns the number of points with the gaps.
pub(crate) fn band_clusters(st: &Stack, ct: &ClusterTable, gap: usize, ids: &mut [u64], counts: &mut [u32], pts: &mut [Pt]) -> usize {
    let n = ct.ids.len();
    let mut pos = filled(st, n, 0u32);
    let mut at: u32 = 0;
    let mut k = 0;
    for s in 0..n {
        let c = ct.counts[s];
        if c == 0 {
            continue;
        }
        ids[k] = ct.ids[s];
        counts[k] = c;
        k += 1;
        pos[s] = at;
        at += c + gap as u32;
    }
    let pts = &mut pts[..at as usize];
    if gap == PT_PAD {
        scatter_padded(ct, &mut pos, pts);
    } else {
        scatter_points(ct, &mut pos, pts);
    }
    at as usize
}

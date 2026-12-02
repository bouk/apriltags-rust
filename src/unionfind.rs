//! Connected components of the thresholded image, over row runs.
//!
//! The union-find is indexed by global run index. The last image column
//! holds no runs; it gets one virtual node per row at vcol_base + y. A
//! node holds its parent and size together: a root's size is then in the
//! cache line that the walk to the root loaded. The task chunking for a
//! given thread count is reproduced exactly, since the representatives it
//! produces decide the order of the clusters.
//!
//! Invariant of all functions here: the parent of each node of `uf` is a
//! node of `uf`.

use crate::stack::SVec;
use crate::types::{Run, UfNode};

pub(crate) const TASKS_PER_THREAD: usize = 6;

/// Connect two nodes: walk both root chains together, compress both paths
/// fully, then link the smaller tree under the larger one.
#[inline(always)]
pub(crate) fn uf_connect(uf: &mut [UfNode], a0: u32, b0: u32) {
    assert!((a0 as usize) < uf.len() && (b0 as usize) < uf.len());
    let p = uf.as_mut_ptr();
    // SAFETY: parents are nodes (the module invariant), so each index is in uf.
    unsafe {
        let mut ra = a0;
        let mut rb = b0;
        loop {
            let pa = (*p.add(ra as usize)).parent;
            let pb = (*p.add(rb as usize)).parent;
            if pa == ra && pb == rb {
                break;
            }
            ra = pa;
            rb = pb;
        }
        if ra == rb {
            return;
        }
        let mut a = a0;
        while (*p.add(a as usize)).parent != ra {
            let t = (*p.add(a as usize)).parent;
            (*p.add(a as usize)).parent = ra;
            a = t;
        }
        let mut b = b0;
        while (*p.add(b as usize)).parent != rb {
            let t = (*p.add(b as usize)).parent;
            (*p.add(b as usize)).parent = rb;
            b = t;
        }
        let na = &mut *p.add(ra as usize);
        let nb = &mut *p.add(rb as usize);
        let asize = na.size.wrapping_add(1);
        let bsize = nb.size.wrapping_add(1);
        if asize > bsize {
            nb.parent = ra;
            na.size = na.size.wrapping_add(bsize);
        } else {
            na.parent = rb;
            nb.size = nb.size.wrapping_add(asize);
        }
    }
}

fn uf_init_runs(uf: &mut [UfNode], runs: &[Run], r0: usize, r1: usize) {
    for (i, (n, r)) in uf[r0..r1].iter_mut().zip(&runs[r0..r1]).enumerate() {
        n.parent = (r0 + i) as u32;
        n.size = (r.end - r.start) as u32;
    }
}

/// Union the runs of row y with the runs of row y-1. edge[2*y] and
/// edge[2*y+1] are the last two pixels of row y of the thresholded image.
pub(crate) fn connect_runs_to_prev(uf: &mut [UfNode], edge: &[u8], w: usize, y: usize, runs: &[Run], row_off: &[u32], vcol_base: usize) {
    let cur_base = row_off[y] as usize;
    let cur_end = row_off[y + 1] as usize;
    let prev_base = row_off[y - 1] as usize;
    connect_rows(uf, edge, w, y, &runs[prev_base..cur_base], prev_base, &runs[cur_base..cur_end], cur_base, vcol_base);
}

/// connect_runs_to_prev for the runs of row y-1 (`prev`, the first with
/// node number prev_base) and of row y (`cur`, from cur_base).
#[inline(always)]
fn connect_rows(uf: &mut [UfNode], edge: &[u8], w: usize, y: usize, prev: &[Run], prev_base: usize, cur: &[Run], cur_base: usize, vcol_base: usize) {
    if has_gap(prev) || has_gap(cur) {
        connect_rows_any(uf, edge, w, y, prev, prev_base, cur, cur_base, vcol_base);
        return;
    }
    // The runs of 127 are not stored. Without them, the runs of a row
    // follow each other with no gap and alternate between 0 and 255, so
    // the runs above of the same value as a run are every second one.
    // The same pairs are connected, in the same order, as in
    // connect_rows_any.
    let above_last = edge[2 * y - 1];
    let above_prev = edge[2 * y - 2];
    let np = prev.len();
    let mut j = 0;
    for (i, c) in cur.iter().enumerate() {
        let a0 = c.start as u32;
        let a1 = c.end as u32;
        let v = c.v;
        let head_a = (cur_base + i) as u32;
        while j < np && prev[j].end as u32 + 1 < a0 {
            j += 1;
        }
        let mut k = j;
        if k < np && prev[k].v != v {
            k += 1;
        }
        if v == 255 {
            // white is 8-connected: [max(a0, 1), a1] must meet
            // [b0 - 1, b1 + 1], and every run k here has b0 <= a1 + 1
            // and b1 + 1 >= a0, so only a1 >= 1 is left to test
            if a1 >= 1 {
                while k < np && prev[k].start as u32 <= a1 + 1 {
                    uf_connect(uf, head_a, (prev_base + k) as u32);
                    k += 2;
                }
            }
        } else {
            let a0c = a0.max(1);
            while k < np && prev[k].start as u32 <= a1 + 1 {
                let pk = prev[k];
                if a0c.max(pk.start as u32) <= a1.min(pk.end as u32) {
                    uf_connect(uf, head_a, (prev_base + k) as u32);
                }
                k += 2;
            }
        }
    }
    last_column(uf, w, y, cur, cur_base, vcol_base, above_last, above_prev);
}

/// A white run that ends at column w-2 joins the virtual node of the row
/// above if that row ends in white at w-1 but not at w-2. Only the last
/// run of a row can end there, so this runs after the run loop (the same
/// connect order as the test at each run: it is the last connect).
#[inline(always)]
fn last_column(uf: &mut [UfNode], w: usize, y: usize, cur: &[Run], cur_base: usize, vcol_base: usize, above_last: u8, above_prev: u8) {
    let n = cur.len();
    if n > 0 && cur[n - 1].end as usize == w - 2 && cur[n - 1].v == 255 && above_last == 255 && above_prev != 255 {
        uf_connect(uf, (cur_base + n - 1) as u32, (vcol_base + y - 1) as u32);
    }
}

/// Whether a row has a gap between runs (where a run of 127 was).
#[inline(always)]
fn has_gap(r: &[Run]) -> bool {
    let mut f = false;
    for p in r.windows(2) {
        f |= p[1].start != p[0].end + 1;
    }
    f
}

/// The pairs that connect row y (`cur`) with row y-1 (`prev`), in order,
/// for rows with any run values.
macro_rules! rows_pairs_body {
    ($edge:ident, $w:ident, $y:ident, $prev:ident, $prev_base:ident, $cur:ident, $cur_base:ident, $vcol_base:ident, $emit:expr) => {{
        let above_last = $edge[2 * $y - 1];
        let above_prev = $edge[2 * $y - 2];
        let np = $prev.len();
        let mut j = 0;
        for (i, c) in $cur.iter().enumerate() {
            let a0 = c.start as i32;
            let a1 = c.end as i32;
            let v = c.v;
            let head_a = ($cur_base + i) as u32;
            while j < np && $prev[j].end as i32 + 1 < a0 {
                j += 1;
            }
            let mut k = j;
            while k < np && $prev[k].start as i32 <= a1 + 1 {
                let pk = $prev[k];
                if pk.v == v {
                    let b0 = pk.start as i32;
                    let b1 = pk.end as i32;
                    let head_b = ($prev_base + k) as u32;
                    let lo = a0.max(b0).max(1);
                    let hi = a1.min(b1);
                    if lo <= hi {
                        $emit(head_a, head_b);
                    } else if v == 255 {
                        let xl = a0.max(b0 + 1).max(1);
                        if xl <= a1.min(b1 + 1) {
                            $emit(head_a, head_b);
                        } else {
                            let xr = a0.max(b0 - 1).max(1);
                            if xr <= a1.min(b1 - 1) {
                                $emit(head_a, head_b);
                            }
                        }
                    }
                }
                k += 1;
            }
        }
        // as last_column
        let n = $cur.len();
        if n > 0 && $cur[n - 1].end as usize == $w - 2 && $cur[n - 1].v == 255 && above_last == 255 && above_prev != 255 {
            $emit(($cur_base + n - 1) as u32, ($vcol_base + $y - 1) as u32);
        }
    }};
}

/// connect_rows for rows with any run values.
#[inline(always)]
fn connect_rows_any(uf: &mut [UfNode], edge: &[u8], w: usize, y: usize, prev: &[Run], prev_base: usize, cur: &[Run], cur_base: usize, vcol_base: usize) {
    rows_pairs_body!(edge, w, y, prev, prev_base, cur, cur_base, vcol_base, |a: u32, b: u32| uf_connect(uf, a, b));
}

/// connect_rows, but the pairs go to out (two node ids each).
pub(crate) fn rows_pairs(edge: &[u8], w: usize, y: usize, prev: &[Run], prev_base: usize, cur: &[Run], cur_base: usize, vcol_base: usize, out: &mut SVec<u32>) {
    rows_pairs_body!(edge, w, y, prev, prev_base, cur, cur_base, vcol_base, |a: u32, b: u32| {
        out.push(a);
        out.push(b);
    });
}

/// Process rows [y0, y1): initialize the row above the range, then each
/// row, connecting it to the row above.
pub(crate) fn unionfind_task(uf: &mut [UfNode], edge: &[u8], w: usize, runs: &[Run], row_off: &[u32], vcol_base: usize, y0: usize, y1: usize) {
    uf_init_runs(uf, runs, row_off[y0 - 1] as usize, row_off[y0] as usize);
    for y in y0..y1 {
        uf_init_runs(uf, runs, row_off[y] as usize, row_off[y + 1] as usize);
        connect_runs_to_prev(uf, edge, w, y, runs, row_off, vcol_base);
    }
}

/// The row ranges of the union-find tasks for a thread count. A single
/// thread processes [1, h) as one task.
pub(crate) fn unionfind_tasks(h: usize, nthreads: usize, out: &mut SVec<usize>) {
    if nthreads <= 1 {
        out.push(1);
        out.push(h);
        return;
    }
    let mut chunksize = 1 + h / (TASKS_PER_THREAD * nthreads);
    if chunksize < 2 {
        chunksize = 2;
    }
    let mut i = 1;
    while i < h {
        out.push(i);
        out.push(h.min(i + chunksize - 1));
        i += chunksize;
    }
}

/// The last two pixels of each row, for connect_runs_to_prev.
pub(crate) fn row_edges(t: &[u8], w: usize, h: usize, edge: &mut [u8]) {
    for (e, row) in edge.chunks_exact_mut(2).zip(t.chunks_exact(w)).take(h) {
        e[0] = row[w - 2];
        e[1] = row[w - 1];
    }
}

/// Set up the virtual last-column nodes, and with more than one task the
/// runs below the last task (never connected: singletons).
pub(crate) fn uf_prepare(uf: &mut [UfNode], h: usize, row_off: &[u32], tasks: &[usize], nthreads: usize) {
    let vcol_base = row_off[h] as usize;
    for y in 0..h {
        uf[vcol_base + y] = UfNode { parent: (vcol_base + y) as u32, size: 0 };
    }
    let ntasks = tasks.len() / 2;
    if nthreads > 1 {
        let covered_end = if ntasks > 0 { tasks[2 * ntasks - 1] } else { 1 };
        for ri in row_off[covered_end] as usize..vcol_base {
            uf[ri] = UfNode { parent: ri as u32, size: 0 };
        }
    }
}

/// Join the tasks: connect the first row of each task (but the first) to
/// the row above it, in task order.
fn uf_stitch(uf: &mut [UfNode], edge: &[u8], w: usize, h: usize, runs: &[Run], row_off: &[u32], tasks: &[usize]) {
    let vcol_base = row_off[h] as usize;
    for i in 1..tasks.len() / 2 {
        let gy = tasks[2 * i] - 1;
        connect_runs_to_prev(uf, edge, w, gy, runs, row_off, vcol_base);
    }
}

/// Build the union-find over all runs plus the virtual last-column nodes.
/// uf must hold row_off[h] + h entries.
pub(crate) fn connected_components(
    uf: &mut [UfNode],
    edge: &[u8],
    w: usize,
    h: usize,
    runs: &[Run],
    row_off: &[u32],
    nthreads: usize,
    tasks: &mut SVec<usize>,
) {
    let vcol_base = row_off[h] as usize;
    unionfind_tasks(h, nthreads, tasks);
    uf_prepare(uf, h, row_off, tasks, nthreads);
    for t in tasks.chunks_exact(2) {
        unionfind_task(uf, edge, w, runs, row_off, vcol_base, t[0], t[1]);
    }
    uf_stitch(uf, edge, w, h, runs, row_off, tasks);
}

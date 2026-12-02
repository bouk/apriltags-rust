//! The worker pool.
//!
//! A stage of the detector is a set of tasks. The calling thread posts
//! one job per worker; each job (and the calling thread) claims tasks from
//! an atomic counter until none are left. The calling thread works on
//! tasks too, so a detector with nthreads = n starts n - 1 workers. The
//! results do not depend on which thread runs which task.
//!
//! The threads share the arrays of the calling thread through views
//! (address and length). The rules that make this safe:
//! - A shared array is not resized or released while a job of the stage
//!   can run. The calling thread gets the "done" of each posted job
//!   before the stage ends.
//! - While jobs of a stage can run, the calling thread writes only
//!   elements that no job of the stage reads or writes, and reads only
//!   elements of tasks that are done.
//! - Two tasks never write the same element.
//! - A task writes before it sets its flag (release), and the reader gets
//!   the flag first (acquire).
//!
//! Each thread has its own data stacks (`Stacks`) for the arrays of a
//! task: no task calls the system allocator.

use crate::clusters::{ClusterTable, band_clusters, band_gap, cluster_ranks, cluster_slot_id, gradient_points};
use crate::decode::{DecodeOut, DecodeParams, FamGeom, FamLookup, QdTables, decode_quad_list};
use crate::image::decimate2_row;
use crate::quads::fit_quads;
use crate::simd::prefetch;
use crate::stack::{SVec, Stack, Stacks, filled, with_cap};
use crate::threshold::{band_rows, rle_row, threshold_band};
use crate::types::{Pt, Quad, QuadThreshParams, Run, UfNode};
use crate::unionfind::{TASKS_PER_THREAD, rows_pairs, uf_connect, uf_prepare, unionfind_task, unionfind_tasks};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

// Lanes of the per-thread stacks for arrays that grow (see clusters.rs
// for lanes 1 to 5).
const L_A: usize = 6;
const L_B: usize = 7;

/// A view of a shared array. See the rules in the module comment.
pub(crate) struct View<T> {
    p: *mut T,
    len: usize,
}

impl<T> Clone for View<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for View<T> {}

impl<T> View<T> {
    pub fn of(s: &mut [T]) -> Self {
        View { p: s.as_mut_ptr(), len: s.len() }
    }

    /// Elements a..b. SAFETY: no thread writes them while the slice lives.
    #[inline(always)]
    unsafe fn get<'a>(self, a: usize, b: usize) -> &'a [T] {
        assert!(a <= b && b <= self.len);
        // SAFETY: the range is in the array; the caller's contract.
        unsafe { std::slice::from_raw_parts(self.p.add(a), b - a) }
    }

    /// Elements a..b. SAFETY: no other thread reads or writes them while
    /// the slice lives.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut<'a>(self, a: usize, b: usize) -> &'a mut [T] {
        assert!(a <= b && b <= self.len);
        // SAFETY: the range is in the array; the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.p.add(a), b - a) }
    }
}

/// An array that the pool keeps between frames. New memory is zero pages
/// from the system; no thread fills it.
struct Buf<T> {
    raw: Vec<u64>,
    _t: std::marker::PhantomData<T>,
}

impl<T: Copy> Buf<T> {
    fn new() -> Self {
        assert!(align_of::<T>() <= 8);
        Buf { raw: Vec::new(), _t: std::marker::PhantomData }
    }

    /// A view of n elements. The contents are not kept.
    fn reserve(&mut self, n: usize) -> View<T> {
        let words = (n * size_of::<T>()).div_ceil(8);
        if self.raw.len() < words {
            self.raw = Vec::new();
            self.raw = vec![0u64; words];
        }
        View { p: self.raw.as_mut_ptr() as *mut T, len: n }
    }
}

/// A task counter in its own cache line.
#[repr(align(64))]
struct Counter(AtomicUsize);

impl Counter {
    fn new() -> Self {
        Counter(AtomicUsize::new(0))
    }
    #[inline(always)]
    fn next(&self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}

type JobFn = unsafe fn(*const (), &Shared, &Stacks, usize);

/// A job: run `f` on the stage context `ctx`. A job first posts `sub`
/// more jobs of its kind, then runs.
#[derive(Clone, Copy)]
enum Job {
    Quit,
    Run { f: JobFn, ctx: *const (), sub: usize },
}
// SAFETY: ctx points at a stage context that lives until the stage has the
// "done" of each job, and the context is made for use from all threads.
unsafe impl Send for Job {}

/// A wake-up costs the posting thread microseconds, so the calling thread
/// posts only POST_FAN jobs, and each job posts the rest of its part, two
/// at a time.
const POST_FAN: usize = 4;

pub(crate) struct Shared {
    q: Mutex<VecDeque<Job>>,
    cv: Condvar,
    done: Mutex<usize>,
    done_cv: Condvar,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl Shared {
    fn put(&self, job: Job) {
        self.q.lock().unwrap().push_back(job);
        self.cv.notify_one();
    }

    fn get(&self) -> Job {
        let mut q = self.q.lock().unwrap();
        loop {
            if let Some(j) = q.pop_front() {
                return j;
            }
            q = self.cv.wait(q).unwrap();
        }
    }

    /// The first POST_FAN jobs of n, from the calling thread.
    fn post_main(&self, f: JobFn, ctx: *const (), n: usize) {
        let mut left = n;
        for i in 0..POST_FAN {
            let part = (left + POST_FAN - 1 - i) / (POST_FAN - i);
            if part > 0 {
                self.put(Job::Run { f, ctx, sub: part - 1 });
            }
            left -= part;
        }
    }

    /// The jobs that a job posts: two, of (n + 1) / 2 and n / 2 jobs.
    fn post_sub(&self, f: JobFn, ctx: *const (), n: usize) {
        let (a, b) = (n.div_ceil(2), n / 2);
        if a > 0 {
            self.put(Job::Run { f, ctx, sub: a - 1 });
        }
        if b > 0 {
            self.put(Job::Run { f, ctx, sub: b - 1 });
        }
    }

    fn job_done(&self) {
        *self.done.lock().unwrap() += 1;
        self.done_cv.notify_one();
    }

    /// Wait for the "done" of n jobs.
    fn wait_done(&self, n: usize) {
        let mut d = self.done.lock().unwrap();
        while *d < n {
            d = self.done_cv.wait(d).unwrap();
        }
        *d -= n;
    }

    /// Work on queued jobs on the calling thread until none are left.
    fn help(&self, st: &Stacks) {
        loop {
            let job = self.q.lock().unwrap().pop_front();
            match job {
                // SAFETY: the stage of the job has not ended: this thread is in it.
                Some(Job::Run { f, ctx, sub }) => unsafe { f(ctx, self, st, sub) },
                _ => break,
            }
        }
    }
}

/// sub: the workers that this one starts (with their own), before it
/// takes jobs.
fn worker(sh: Arc<Shared>, sub: usize) {
    for part in [sub.div_ceil(2), sub / 2] {
        if part > 0 {
            let s2 = sh.clone();
            let h = std::thread::spawn(move || worker(s2, part - 1));
            sh.handles.lock().unwrap().push(h);
        }
    }
    let st = Stacks::new();
    loop {
        match sh.get() {
            Job::Quit => break,
            // SAFETY: the stage that posted the job waits for its "done".
            Job::Run { f, ctx, sub } => unsafe { f(ctx, &sh, &st, sub) },
        }
    }
}

/// The results of the fit tasks, kept between frames.
#[derive(Default)]
struct FitOut {
    quads: Vec<Quad>,
    hok: Vec<u8>,
    status: Vec<u8>,
    margins: Vec<f32>,
    lookups: Vec<u32>,
    /// per task: its first quad and its number of quads
    start: Vec<u32>,
    count: Vec<u32>,
}

pub(crate) struct Pool {
    sh: Arc<Shared>,
    nworkers: usize,
    /// the runs of row y at y * w
    runs: Buf<Run>,
    /// the pairs of the union-find joins
    join: Buf<u32>,
    /// the task roots of the first and last row of each union-find task
    troot: Buf<u32>,
    /// the points, ids and counts of the clusters of each band
    clpts: Buf<Pt>,
    clids: Buf<u64>,
    clcnt: Buf<u32>,
    fit_out: Mutex<FitOut>,
}

impl Pool {
    pub fn new() -> Pool {
        Pool {
            sh: Arc::new(Shared {
                q: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
                done: Mutex::new(0),
                done_cv: Condvar::new(),
                handles: Mutex::new(Vec::new()),
            }),
            nworkers: 0,
            runs: Buf::new(),
            join: Buf::new(),
            troot: Buf::new(),
            clpts: Buf::new(),
            clids: Buf::new(),
            clcnt: Buf::new(),
            fit_out: Mutex::new(FitOut::default()),
        }
    }

    /// Start workers until there are nthreads - 1 of them. The pool never
    /// shrinks: idle workers just wait. This thread starts POST_FAN
    /// workers, these start the rest, and this thread does not wait for
    /// them: jobs posted before a worker starts wait in the queue.
    pub fn ensure(&mut self, nthreads: usize) {
        let want = (nthreads - 1).min(63);
        if self.nworkers >= want {
            return;
        }
        let mut left = want - self.nworkers;
        for i in 0..POST_FAN {
            let part = (left + POST_FAN - 1 - i) / (POST_FAN - i);
            if part > 0 {
                let sh = self.sh.clone();
                let h = std::thread::spawn(move || worker(sh, part - 1));
                self.sh.handles.lock().unwrap().push(h);
            }
            left -= part;
        }
        self.nworkers = want;
    }

    /// Stop all workers and wait for them.
    pub fn stop(&mut self) {
        for _ in 0..self.nworkers {
            self.sh.put(Job::Quit);
        }
        self.nworkers = 0;
        // a worker puts the handles of the workers it starts in the list
        // before it takes jobs, so the list is complete when it is empty
        loop {
            let h = self.sh.handles.lock().unwrap().pop();
            match h {
                Some(h) => drop(h.join()),
                None => break,
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------
// Threshold and run-length encoding.

/// Threshold and run-length encode tile rows, in tasks of `chunk` tile
/// rows. stride > 0: decimate the rows from `src` (rows stride bytes
/// apart) by 2 first, and put them into `img`.
struct ThreshCtx<'a> {
    w: usize,
    h: usize,
    diff: i32,
    chunk: usize,
    ntasks: usize,
    stride: usize,
    counter: Counter,
    img: View<u8>,
    src: &'a [u8],
    t: View<u8>,
    runs: View<Run>,
    counts: View<u32>,
}

unsafe fn thresh_job(ctx: *const (), sh: &Shared, st: &Stacks, sub: usize) {
    sh.post_sub(thresh_job, ctx, sub);
    // SAFETY: ctx is the context of a threshold stage that has not ended.
    thresh_tasks(unsafe { &*(ctx as *const ThreshCtx) }, st);
    sh.job_done();
}

/// Run threshold tasks until none are left.
fn thresh_tasks(c: &ThreshCtx, st: &Stacks) {
    let th = c.h / 4;
    loop {
        let k = c.counter.next();
        if k >= c.ntasks {
            break;
        }
        thresh_task(c, st.scratch(), k * c.chunk, th.min((k + 1) * c.chunk));
    }
}

/// Threshold and run-length encode tile rows [ty0, ty1).
fn thresh_task(c: &ThreshCtx, s: &Stack, ty0: usize, ty1: usize) {
    let w = c.w;
    let h = c.h;
    let th = h / 4;
    let (y0, y1) = band_rows(h, ty0, ty1);
    // the image rows that threshold_band reads
    let ra = 4 * ty0.saturating_sub(1);
    let rb = (4 * (ty1 + 1).min(th)).max(y1);
    // SAFETY: rows y0..y1 of t, of the image, of the runs and of the counts are this task's only.
    let rows = unsafe { c.t.get_mut(y0 * w, y1 * w) };
    if c.stride > 0 {
        // decimate the rows here; tasks read overlapping rows, but each
        // writes only its own
        let mut img = filled(s, (rb - ra) * w, 0u8);
        for r in ra..rb {
            decimate2_row(&c.src[2 * r * c.stride..][..2 * w], &c.src[(2 * r + 1) * c.stride..][..2 * w], &mut img[(r - ra) * w..(r - ra + 1) * w]);
        }
        // SAFETY: as above.
        unsafe { c.img.get_mut(y0 * w, y1 * w) }.copy_from_slice(&img[(y0 - ra) * w..(y1 - ra) * w]);
        threshold_band(s, &img, ra, w, h, w, c.diff, ty0, ty1, rows);
    } else {
        // SAFETY: no thread writes the image in this stage.
        let img = unsafe { c.img.get(ra * w, rb * w) };
        threshold_band(s, img, ra, w, h, w, c.diff, ty0, ty1, rows);
    }
    let mut pb = filled(s, w / 64 + 1, 0u64);
    // SAFETY: as above.
    let counts = unsafe { c.counts.get_mut(y0, y1) };
    for (i, (row, n)) in rows.chunks_exact(w).zip(counts.iter_mut()).enumerate() {
        // SAFETY: as above.
        let out = unsafe { c.runs.get_mut((y0 + i) * w, (y0 + i + 1) * w) };
        *n = rle_row(row, out, &mut pb) as u32;
    }
}

/// The runs of rows y0..y1-1 from the shared runs, back to back; row_off
/// holds the node numbers of rows y0..y1 (y1 - y0 + 1 entries).
fn fetch_runs<'a>(s: &'a Stack, runs: View<Run>, w: usize, y0: usize, row_off: &[u32]) -> SVec<'a, Run> {
    let r0 = row_off[0];
    let mut out = with_cap(s, (row_off[row_off.len() - 1] - r0) as usize);
    for (j, o) in row_off.windows(2).enumerate() {
        let n = (o[1] - o[0]) as usize;
        // SAFETY: the threshold stage, which wrote the runs, has ended.
        out.extend_from_slice(unsafe { runs.get((y0 + j) * w, (y0 + j) * w + n) });
    }
    out
}

// ---------------------------------------------------------------------
// Union-find.

/// Union-find tasks: task k is over rows [tasks[2k], tasks[2k+1]).
/// done[2k] is set when task k is done, done[2k+1] when the pairs of join
/// k are in `join`. vcol_base is the first virtual node.
struct UfCtx<'a> {
    w: usize,
    vcol_base: usize,
    tasks: &'a [usize],
    counter: Counter,
    row_off: &'a [u32],
    edge: &'a [u8],
    uf: View<UfNode>,
    runs: View<Run>,
    join: View<u32>,
    troot: View<u32>,
    done: &'a [AtomicU8],
    /// Meeting points of two tasks: each of tasks k-1 and k arrives at
    /// meet[k] once, after its writes; the second sees the writes of the
    /// first.
    meet: &'a [AtomicU8],
}

unsafe fn uf_job(ctx: *const (), sh: &Shared, st: &Stacks, sub: usize) {
    sh.post_sub(uf_job, ctx, sub);
    // SAFETY: ctx is the context of a union-find stage that has not ended.
    let c = unsafe { &*(ctx as *const UfCtx) };
    let ntasks = c.tasks.len() / 2;
    loop {
        let k = c.counter.next();
        if k >= ntasks {
            break;
        }
        unionfind_task_job(c, st, k);
    }
    sh.job_done();
}

/// Point every node at its root. The nodes before i already point at
/// their roots, so a parent before i gives the root in one load; three
/// loads reach the root in almost all other cases, without a branch.
fn compress_roots(uf: &mut [UfNode]) {
    for i in 0..uf.len() {
        let p = uf[i].parent as usize;
        let pp = uf[p].parent as usize;
        let mut r = uf[pp].parent;
        if p >= i && uf[r as usize].parent != r {
            while uf[r as usize].parent != r {
                r = uf[r as usize].parent;
            }
        }
        uf[i].parent = r;
    }
}

/// Union-find task k, then its done flag.
fn unionfind_task_job(c: &UfCtx, st: &Stacks, k: usize) {
    let s = st.scratch();
    let w = c.w;
    let y0 = c.tasks[2 * k];
    let y1 = c.tasks[2 * k + 1];
    let nrows = y1 - y0 + 1; // rows y0-1 .. y1-1
    let gro = &c.row_off[y0 - 1..y0 + nrows];
    let rbase = gro[0] as usize;
    let mut lro = with_cap(s, nrows + 1);
    lro.extend(gro.iter().map(|&o| o - rbase as u32));
    let runs = fetch_runs(s, c.runs, w, y0 - 1, gro);
    let edge = &c.edge[2 * (y0 - 1)..2 * (y0 - 1) + 2 * (nrows - 1)];
    let nr = runs.len();
    let nv = nrows - 1;
    let vbase = c.vcol_base + y0 - 1;
    let mut uf = filled(s, nr + nv, UfNode::default());
    for j in 0..nv {
        uf[nr + j] = UfNode { parent: (nr + j) as u32, size: 0 };
    }
    // local rows: 0 is row y0-1
    unionfind_task(&mut uf, edge, w, &runs, &lro, nr, 1, nrows);
    // point every node at its root: the stitching finds the same roots
    // and sizes, and the lookups of the cluster jobs get short
    compress_roots(&mut uf);
    for n in uf.iter_mut() {
        let p = n.parent as usize;
        n.parent = if p < nr { (p + rbase) as u32 } else { (p - nr + vbase) as u32 };
    }
    let f1 = lro[1] as usize;
    let l0 = lro[nrows - 1] as usize;
    // SAFETY: the run nodes of rows y0-1 .. y1-1 and the virtual nodes of rows
    // y0-1 .. y1-2 are this task's only, until its done flag is set.
    unsafe {
        c.uf.get_mut(rbase, rbase + nr).copy_from_slice(&uf[..nr]);
        c.uf.get_mut(vbase, vbase + nv).copy_from_slice(&uf[nr..]);
        // the roots of the first and the last row, for the joins
        for (o, n) in c.troot.get_mut(rbase, rbase + f1).iter_mut().zip(&uf[..f1]) {
            *o = n.parent;
        }
        for (o, n) in c.troot.get_mut(rbase + l0, rbase + nr).iter_mut().zip(&uf[l0..nr]) {
            *o = n.parent;
        }
    }
    c.done[2 * k].store(1, Ordering::Release);
    // the second of two neighbor tasks makes the pairs of their join
    if k > 0 && c.meet[k].swap(1, Ordering::AcqRel) == 1 {
        join_pairs(c, st, k);
    }
    if k + 1 < c.tasks.len() / 2 && c.meet[k + 1].swap(1, Ordering::AcqRel) == 1 {
        join_pairs(c, st, k + 1);
    }
}

/// The pairs of join k (task k's first row y with row y-1), by the roots
/// in their tasks (the virtual node of row y-1 stays), without the pairs
/// that earlier pairs of the join connect: those are no-ops for
/// uf_connect. Both tasks are done. The pairs go to `join` at
/// join_off(y, ...): the count, then the pairs; then join flag k is set.
fn join_pairs(c: &UfCtx, st: &Stacks, k: usize) {
    let s = st.scratch();
    let w = c.w;
    let y = c.tasks[2 * k] - 1;
    let ro = &c.row_off[y - 1..y + 2];
    let rr = fetch_runs(s, c.runs, w, y - 1, ro);
    let np = (ro[1] - ro[0]) as usize;
    let e2 = &c.edge[2 * (y - 1)..2 * y];
    let mut out: SVec<u32> = Vec::new_in(st.lane(L_A));
    out.push(0);
    // as row 1 of a two-row image: e2 is the edge of the row above
    rows_pairs(e2, w, 1, &rr[..np], ro[0] as usize, &rr[np..], ro[1] as usize, c.vcol_base + y - 1, &mut out);
    assert!(out.len() <= 8 * (rr.len() + 2));
    // SAFETY: tasks k-1 and k, which wrote these roots, are done.
    let roots = unsafe { c.troot.get(ro[0] as usize, ro[0] as usize + rr.len()) };
    let n = out.len() / 2;
    // drop a pair that repeats one of the last two kept pairs
    let mut l1 = u64::MAX;
    let mut l2 = u64::MAX;
    let mut kept = 1;
    for q in 0..n {
        let a = roots[(out[1 + 2 * q] - ro[0]) as usize];
        let mut b = out[2 + 2 * q];
        if b < ro[1] {
            b = roots[(b - ro[0]) as usize];
        }
        let ab = ((a as u64) << 32) | b as u64;
        if ab == l1 || ab == l2 {
            continue;
        }
        l2 = l1;
        l1 = ab;
        out[kept] = a;
        out[kept + 1] = b;
        kept += 2;
    }
    out[0] = (kept / 2) as u32;
    let off = join_off(y, ro[0] as usize);
    // SAFETY: this part of `join` is for join k only, and one thread makes join k.
    unsafe { c.join.get_mut(off, off + kept) }.copy_from_slice(&out[..kept]);
    c.done[2 * k + 1].store(1, Ordering::Release);
}

/// Where the pairs of the join of row y go (row y-1 starts at node
/// prev_base). A join has at most 3 pairs per run of its two rows and one
/// more: the next join's rows start at least 2 rows and all these runs
/// later.
#[inline(always)]
fn join_off(y: usize, prev_base: usize) -> usize {
    8 * (prev_base + y)
}

/// Connect the pairs of a join, with prefetches some pairs ahead (the
/// lines were written by the jobs, on other cores).
fn join_connect(uf: &mut [UfNode], pairs: &[u32]) {
    let n = pairs.len() / 2;
    for q in 0..n.min(8) {
        prefetch(uf, pairs[2 * q] as usize);
        prefetch(uf, pairs[2 * q + 1] as usize);
    }
    for q in 0..n {
        if q + 8 < n {
            prefetch(uf, pairs[2 * (q + 8)] as usize);
            prefetch(uf, pairs[2 * (q + 8) + 1] as usize);
        }
        if q + 4 < n {
            prefetch(uf, uf[pairs[2 * (q + 4) + 1] as usize].parent as usize);
        }
        uf_connect(uf, pairs[2 * q], pairs[2 * q + 1]);
    }
}

/// One step of a wait loop: a pause for the first 256 steps, then a
/// yield (with more threads than cores, the thread that the loop waits
/// for must get the core).
#[inline(always)]
fn wait_step(step: usize) {
    if step >= 256 {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

fn flags(st: &Stack, n: usize) -> SVec<'_, AtomicU8> {
    let mut v = with_cap(st, n);
    v.resize_with(n, || AtomicU8::new(0));
    v
}

// ---------------------------------------------------------------------
// Clusters.

/// Cluster tasks: task k is the gradient points of rows
/// 1 + k*chunk .. min(h-1, 1 + (k+1)*chunk) - 1, each against the row
/// below. Its clusters go to clpts, clids and clcnt from 4*w*k*chunk on:
/// ids and counts in slot order, and the points grouped by cluster in
/// this order, with gaps[k] unused points after each cluster. Then
/// res[k] gets the number of clusters.
struct ClusterCtx<'a> {
    w: usize,
    h: usize,
    chunk: usize,
    ntasks: usize,
    vcol_base: usize,
    min_cluster_pixels: i64,
    counter: Counter,
    row_off: &'a [u32],
    runs: View<Run>,
    t: &'a [u8],
    uf: &'a [UfNode],
    clpts: View<Pt>,
    clids: View<u64>,
    clcnt: View<u32>,
    res: &'a [AtomicI64],
    gaps: &'a [AtomicU8],
    /// The calling thread waits for a result.
    waiting: AtomicBool,
    wake: Mutex<()>,
    wake_cv: Condvar,
}

unsafe fn cluster_job(ctx: *const (), sh: &Shared, st: &Stacks, sub: usize) {
    sh.post_sub(cluster_job, ctx, sub);
    // SAFETY: ctx is the context of a cluster stage that has not ended.
    let c = unsafe { &*(ctx as *const ClusterCtx) };
    loop {
        let k = c.counter.next();
        if k >= c.ntasks {
            break;
        }
        cluster_task(c, st, k);
    }
    sh.job_done();
}

/// The representative of a node of the finished union-find, and whether
/// its component is big enough.
#[inline(always)]
fn shared_rep(uf: &[UfNode], i: usize, min_cluster_pixels: i64) -> (u32, u8) {
    let mut r = uf[i].parent;
    loop {
        let p = uf[r as usize].parent;
        if p == r {
            break;
        }
        r = p;
    }
    (r, (uf[r as usize].size as i64 + 1 >= min_cluster_pixels) as u8)
}

fn cluster_task(c: &ClusterCtx, st: &Stacks, k: usize) {
    let s = st.scratch();
    let w = c.w;
    let y0 = 1 + k * c.chunk;
    let n = (c.h - 1).min(y0 + c.chunk) - y0;
    let ro = &c.row_off[y0..y0 + n + 2];
    let runs = fetch_runs(s, c.runs, w, y0, ro);
    let t = &c.t[y0 * w..(y0 + n + 1) * w];
    let r0 = ro[0] as usize;
    let mut rep = filled(s, runs.len(), 0u32);
    let mut ok = filled(s, runs.len(), 0u8);
    // every node points at its task's root: runs with the same parent
    // have the same representative
    let mut lp = u32::MAX;
    let mut lr = 0;
    let mut lo = 0;
    for (i, (r, o)) in rep.iter_mut().zip(ok.iter_mut()).enumerate() {
        let p = c.uf[r0 + i].parent;
        if p != lp {
            (lr, lo) = shared_rep(c.uf, p as usize, c.min_cluster_pixels);
            lp = p;
        }
        *r = lr;
        *o = lo;
    }
    let mut vrep = filled(s, n + 1, 0u32);
    let mut vok = filled(s, n + 1, 0u8);
    for j in 0..n + 1 {
        (vrep[j], vok[j]) = shared_rep(c.uf, c.vcol_base + y0 + j, c.min_cluster_pixels);
    }
    let mut m = 64;
    while m < runs.len() {
        m *= 2;
    }
    let mut ct = ClusterTable::new(st, m);
    gradient_points(s, &mut ct, t, w, y0, n, &runs, ro, &rep, &ok, &vrep, &vok);
    // the padded copy, when the points and the gaps fit in the band's 4w
    // points a row
    let room = 4 * w * n;
    let (nc, gap) = band_gap(&ct, room);
    let off = 4 * w * (y0 - 1);
    // SAFETY: this part of the three arrays is for band k only, until res[k] is set.
    unsafe { band_clusters(s, &ct, gap, c.clids.get_mut(off, off + nc), c.clcnt.get_mut(off, off + nc), c.clpts.get_mut(off, off + room)) };
    c.gaps[k].store(gap as u8, Ordering::Relaxed);
    c.res[k].store(nc as i64, Ordering::SeqCst);
    if c.waiting.load(Ordering::SeqCst) {
        let _g = c.wake.lock().unwrap();
        c.wake_cv.notify_one();
    }
}

// ---------------------------------------------------------------------
// Quad fit and decode.

/// Fit quads to clusters, and decode them. Task k is the clusters
/// c0..c1 = jfirst[o]..jfirst[o+1] for o = order[k]. Cluster c has points
/// cstart[c]..cstart[c+1]; they are the segments sfirst[c]..sfirst[c+1],
/// each a start in clpts (ssrc) and a count (scnt), in order. The results
/// go to `out` by o.
struct FitCtx<'a> {
    ntasks: usize,
    w: usize,
    h: usize,
    qtp: QuadThreshParams,
    tag_width: i64,
    normal_border: bool,
    reversed_border: bool,
    dp: DecodeParams,
    geoms: &'a [FamGeom],
    looks: &'a [FamLookup],
    tabs: &'a QdTables,
    im: &'a [u8],
    dpix: &'a [u8],
    clpts: &'a [Pt],
    cstart: &'a [u32],
    sfirst: &'a [u32],
    ssrc: &'a [u64],
    scnt: &'a [u32],
    jfirst: &'a [u32],
    order: &'a [u32],
    counter: Counter,
    out: &'a Mutex<FitOut>,
}

unsafe fn fit_job(ctx: *const (), sh: &Shared, st: &Stacks, sub: usize) {
    sh.post_sub(fit_job, ctx, sub);
    // SAFETY: ctx is the context of a fit stage that has not ended.
    fit_tasks(unsafe { &*(ctx as *const FitCtx) }, st);
    sh.job_done();
}

fn fit_tasks(c: &FitCtx, st: &Stacks) {
    loop {
        let k = c.counter.next();
        if k >= c.ntasks {
            break;
        }
        fit_task(c, st, k);
    }
}

fn fit_task(c: &FitCtx, st: &Stacks, k: usize) {
    let s = st.scratch();
    let o = c.order[k] as usize;
    let c0 = c.jfirst[o] as usize;
    let c1 = c.jfirst[o + 1] as usize;
    let cs = &c.cstart[c0..c1 + 1];
    // the points of the clusters, from the bands
    let mut pts = with_cap(s, (cs[cs.len() - 1] - cs[0]) as usize);
    for i in c.sfirst[c0] as usize..c.sfirst[c1] as usize {
        let a = c.ssrc[i] as usize;
        pts.extend_from_slice(&c.clpts[a..a + c.scnt[i] as usize]);
    }
    let mut quads: SVec<Quad> = Vec::new_in(st.lane(L_A));
    fit_quads(s, &c.qtp, &pts, cs, 0, c.im, c.w, c.h, c.tag_width, c.normal_border, c.reversed_border, &mut quads);
    let nf = c.geoms.len();
    let mut dec = DecodeOut::new(st.lane(L_B), quads.len(), nf);
    decode_quad_list(s, &mut quads, &c.dp, c.geoms, c.looks, c.tabs, c.dpix, &mut dec);
    let mut g = c.out.lock().unwrap();
    g.start[o] = g.quads.len() as u32;
    g.count[o] = quads.len() as u32;
    g.quads.extend_from_slice(&quads);
    g.hok.extend_from_slice(&dec.hok);
    g.status.extend_from_slice(&dec.status);
    g.margins.extend_from_slice(&dec.margins);
    g.lookups.extend_from_slice(&dec.lookups);
}

/// A segment of points of one cluster in one band.
#[derive(Clone, Copy)]
struct Seg {
    slot: u32,
    cnt: u32,
    src: u64,
}

impl Pool {
    /// threshold_image and rle_image with the pool, in tile-row bands.
    /// `im` has rows w bytes apart. t gets the thresholded image, row_off
    /// the first node of each row (h + 1 entries); the runs of row y stay
    /// in the pool at y * w. With `src`, im is not made yet: the tasks
    /// decimate src (rows stride bytes apart) by 2 into it.
    pub fn threshold(
        &mut self,
        st: &Stacks,
        im: &mut [u8],
        w: usize,
        h: usize,
        diff: i32,
        nthreads: usize,
        t: &mut [u8],
        row_off: &mut SVec<u32>,
        src: Option<(&[u8], usize)>,
    ) {
        let mut counts = filled(st.scratch(), h, 0u32);
        let th = h / 4;
        let chunk = 1 + th / (TASKS_PER_THREAD * nthreads);
        let ntasks = th.div_ceil(chunk);
        let c = ThreshCtx {
            w,
            h,
            diff,
            chunk,
            ntasks,
            stride: src.map_or(0, |s| s.1),
            counter: Counter::new(),
            img: View::of(im),
            src: src.map_or(&[], |s| s.0),
            t: View::of(t),
            runs: self.runs.reserve(w * h),
            counts: View::of(&mut counts),
        };
        // one job per worker; each takes tasks until none are left
        let njobs = (nthreads - 1).min(ntasks);
        self.sh.post_main(thresh_job, &c as *const ThreshCtx as *const (), njobs);
        thresh_tasks(&c, st);
        self.sh.help(st);
        self.sh.wait_done(njobs);
        row_off.push(0);
        let mut at: u32 = 0;
        for &n in counts.iter() {
            at += n;
            row_off.push(at);
        }
    }

    /// Put runs made on the calling thread into the pool, for the jobs.
    pub fn share_runs(&mut self, runs: &[Run], row_off: &[u32], w: usize, h: usize) {
        let v = self.runs.reserve(w * h);
        for y in 0..h {
            let r = &runs[row_off[y] as usize..row_off[y + 1] as usize];
            // SAFETY: no job runs now.
            unsafe { v.get_mut(y * w, y * w + r.len()) }.copy_from_slice(r);
        }
    }

    /// connected_components with the pool: the tasks touch disjoint
    /// nodes, so they run as jobs; the stitching runs here, in task
    /// order. The runs are in the pool. uf must hold row_off[h] + h
    /// entries.
    pub fn connected_components(&mut self, st: &Stacks, uf: &mut [UfNode], edge: &[u8], w: usize, h: usize, row_off: &[u32], nthreads: usize) {
        let s = st.scratch();
        let vcol_base = row_off[h] as usize;
        let mut tasks = with_cap(s, h + 2);
        unionfind_tasks(h, nthreads, &mut tasks);
        uf_prepare(uf, h, row_off, &tasks, nthreads);
        let ntasks = tasks.len() / 2;
        let done = flags(s, 2 * ntasks + 2);
        let meet = flags(s, ntasks + 1);
        let nnodes = uf.len();
        let c = UfCtx {
            w,
            vcol_base,
            tasks: &tasks,
            counter: Counter::new(),
            row_off,
            edge,
            uf: View::of(uf),
            runs: self.runs.reserve(w * h),
            join: self.join.reserve(8 * (vcol_base + h) + 16),
            troot: self.troot.reserve(vcol_base),
            done: &done,
            meet: &meet,
        };
        // one job per worker; each takes tasks until none are left
        let njobs = (nthreads - 1).min(ntasks);
        self.sh.post_main(uf_job, &c as *const UfCtx as *const (), njobs);
        // Join the tasks: connect the first row of each task (but the first)
        // with the row above it, in task order. Join i changes only nodes of
        // tasks 0..i, and the jobs of later tasks write only their own nodes,
        // so join i can run as soon as tasks 0..i are done. The second of
        // tasks i-1 and i to finish finds the pairs of join i (join_pairs) and
        // sets join flag i: here only uf_connect runs.
        let mut next = 1;
        let mut claim = true;
        let mut waits = 0;
        loop {
            while next < ntasks && done[2 * next + 1].load(Ordering::Acquire) == 1 {
                // a job found the pairs
                let off = join_off(tasks[2 * next] - 1, row_off[tasks[2 * next] - 2] as usize);
                // SAFETY: join `next` is made, and tasks 0..next are done: no job
                // reads or writes their nodes now.
                unsafe {
                    let np = c.join.get(off, off + 1)[0] as usize;
                    join_connect(c.uf.get_mut(0, nnodes), c.join.get(off + 1, off + 1 + 2 * np));
                }
                next += 1;
            }
            if next >= ntasks && (ntasks == 0 || done[2 * (ntasks - 1)].load(Ordering::Acquire) == 1) {
                break;
            }
            if claim {
                let k = c.counter.next();
                if k < ntasks {
                    unionfind_task_job(&c, st, k);
                } else {
                    claim = false;
                }
            } else {
                wait_step(waits);
                waits += 1;
            }
        }
        // the jobs that no worker took yet find no task left
        self.sh.help(st);
        self.sh.wait_done(njobs);
    }

    /// The gradient clusters of rows 1..h-2 and the quads fit to them,
    /// with the pool; the fit tasks also decode their quads. uf is the
    /// finished union-find. The cluster tasks run in row bands; their
    /// clusters are merged here in band order, which gives the same points
    /// in the same order as one sweep. The fit tasks then copy the points
    /// of their clusters from the bands. Returns the time between the two
    /// stages.
    #[allow(clippy::too_many_arguments)]
    pub fn clusters_fit(
        &mut self,
        st: &Stacks,
        ct: &mut ClusterTable,
        t: &[u8],
        w: usize,
        h: usize,
        row_off: &[u32],
        uf: &[UfNode],
        qtp: &QuadThreshParams,
        im: &[u8],
        tag_width: i64,
        normal_border: bool,
        reversed_border: bool,
        nthreads: usize,
        dp: &DecodeParams,
        geoms: &[FamGeom],
        looks: &[FamLookup],
        tabs: &QdTables,
        dpix: &[u8],
        quads: &mut SVec<Quad>,
        res: &mut DecodeOut,
    ) -> Instant {
        let s = st.scratch();
        let vcol_base = row_off[h] as usize;
        let nrows = h - 2;
        let chunk = 1 + nrows / (TASKS_PER_THREAD * nthreads);
        let ntasks = nrows.div_ceil(chunk);
        let room = 4 * w * nrows;
        let mut band_res = with_cap(s, ntasks);
        band_res.resize_with(ntasks, || AtomicI64::new(-1));
        let gaps = flags(s, ntasks);
        let clpts = self.clpts.reserve(room);
        let clids = self.clids.reserve(room);
        let clcnt = self.clcnt.reserve(room);
        let c = ClusterCtx {
            w,
            h,
            chunk,
            ntasks,
            vcol_base,
            min_cluster_pixels: qtp.min_cluster_pixels as i64,
            counter: Counter::new(),
            row_off,
            runs: self.runs.reserve(w * h),
            t,
            uf,
            clpts,
            clids,
            clcnt,
            res: &band_res,
            gaps: &gaps,
            waiting: AtomicBool::new(false),
            wake: Mutex::new(()),
            wake_cv: Condvar::new(),
        };
        // one job per worker; each takes tasks until none are left
        let njobs = (nthreads - 1).min(ntasks);
        self.sh.post_main(cluster_job, &c as *const ClusterCtx as *const (), njobs);
        // Merge the bands in band order as they arrive: each band cluster
        // is one segment of points. The merge of band k needs only bands
        // 0..k.
        let mut segs: SVec<Seg> = Vec::new_in(st.lane(L_A));
        let mut claim = true;
        let mut next = 0;
        while next < ntasks {
            loop {
                if next >= ntasks {
                    break;
                }
                let nc = band_res[next].load(Ordering::Acquire);
                if nc < 0 {
                    break;
                }
                let nc = nc as usize;
                let gap = gaps[next].load(Ordering::Relaxed) as u32;
                let off = 4 * w * (next * chunk);
                // SAFETY: band `next` is done.
                let (ids, counts) = unsafe { (clids.get(off, off + nc), clcnt.get(off, off + nc)) };
                segs.reserve(nc);
                let mut p = off as u64;
                for (&id, &cnt) in ids.iter().zip(counts) {
                    let slot = cluster_slot_id(ct, id);
                    ct.counts[slot] += cnt;
                    segs.push(Seg { slot: slot as u32, cnt, src: p });
                    p += (cnt + gap) as u64;
                }
                next += 1;
            }
            if next >= ntasks {
                break;
            }
            if claim {
                let k = c.counter.next();
                if k < ntasks {
                    cluster_task(&c, st, k);
                    continue;
                }
                claim = false;
            }
            // wait for the next band
            c.waiting.store(true, Ordering::SeqCst);
            {
                let mut g = c.wake.lock().unwrap();
                while band_res[next].load(Ordering::SeqCst) < 0 {
                    g = c.wake_cv.wait(g).unwrap();
                }
            }
            c.waiting.store(false, Ordering::SeqCst);
        }
        // the jobs that no worker took yet find no task left
        self.sh.help(st);
        self.sh.wait_done(njobs);
        // SAFETY: the cluster stage has ended.
        let clpts = unsafe { clpts.get(0, room) };

        let nseg = segs.len();
        let mut rank = filled(s, ct.ids.len(), u32::MAX);
        let mut cstart = with_cap(s, ct.ids.len() + 1);
        cluster_ranks(s, ct, &mut rank, &mut cstart);
        let nclusters = cstart.len() - 1;
        // the segments by output cluster (band order within a cluster)
        let mut sfirst = filled(s, nclusters + 1, 0u32);
        for sg in segs.iter() {
            sfirst[rank[sg.slot as usize] as usize + 1] += 1;
        }
        for i in 0..nclusters {
            sfirst[i + 1] += sfirst[i];
        }
        let mut fill = with_cap(s, nclusters);
        fill.extend_from_slice(&sfirst[..nclusters]);
        let mut ssrc = filled(s, nseg, 0u64);
        let mut scnt = filled(s, nseg, 0u32);
        for sg in segs.iter() {
            let ci = rank[sg.slot as usize] as usize;
            let at = fill[ci] as usize;
            ssrc[at] = sg.src;
            scnt[at] = sg.cnt;
            fill[ci] += 1;
        }
        let t_clusters = Instant::now();

        // fit tasks: claimed largest first (by points), so that no large
        // task starts last; the results are merged by task index. Twice the
        // tasks of the other stages: a shorter tail (4 times was slower)
        let fchunk = 1 + nclusters / (2 * TASKS_PER_THREAD * nthreads);
        let mut jfirst = with_cap(s, nclusters / fchunk + 2);
        let mut ci = 0;
        while ci < nclusters {
            jfirst.push(ci as u32);
            ci = nclusters.min(ci + fchunk);
        }
        let nfit = jfirst.len();
        jfirst.push(nclusters as u32);
        let mut order = with_cap(s, nfit);
        order.extend(0..nfit as u32);
        let npts = |k: u32| cstart[jfirst[k as usize + 1] as usize] - cstart[jfirst[k as usize] as usize];
        // a stable insertion sort from the back of a sorted run is a
        // merge sort's result; nfit is small
        stable_sort_desc(&mut order, npts, s);
        {
            let mut g = self.fit_out.lock().unwrap();
            g.quads.clear();
            g.hok.clear();
            g.status.clear();
            g.margins.clear();
            g.lookups.clear();
            g.start.clear();
            g.start.resize(nfit, 0);
            g.count.clear();
            g.count.resize(nfit, 0);
        }
        let fc = FitCtx {
            ntasks: nfit,
            w,
            h,
            qtp: *qtp,
            tag_width,
            normal_border,
            reversed_border,
            dp: *dp,
            geoms,
            looks,
            tabs,
            im,
            dpix,
            clpts,
            cstart: &cstart,
            sfirst: &sfirst,
            ssrc: &ssrc,
            scnt: &scnt,
            jfirst: &jfirst,
            order: &order,
            counter: Counter::new(),
            out: &self.fit_out,
        };
        // one job per worker; each takes tasks until none are left
        let njobs = (nthreads - 1).min(nfit);
        self.sh.post_main(fit_job, &fc as *const FitCtx as *const (), njobs);
        fit_tasks(&fc, st);
        self.sh.help(st);
        self.sh.wait_done(njobs);
        // the results came in any order: append them in task order
        let nf = geoms.len();
        let g = self.fit_out.lock().unwrap();
        quads.reserve(g.quads.len());
        res.hok.reserve(g.hok.len());
        res.status.reserve(g.status.len());
        res.margins.reserve(g.margins.len());
        res.lookups.reserve(g.lookups.len());
        for k in 0..nfit {
            let a = g.start[k] as usize;
            let b = a + g.count[k] as usize;
            quads.extend_from_slice(&g.quads[a..b]);
            res.hok.extend_from_slice(&g.hok[a..b]);
            res.status.extend_from_slice(&g.status[a * nf..b * nf]);
            res.margins.extend_from_slice(&g.margins[a * nf..b * nf]);
            res.lookups.extend_from_slice(&g.lookups[a * nf..b * nf]);
        }
        t_clusters
    }
}

/// Sort the task indices by key, largest first; equal keys keep their order.
fn stable_sort_desc(order: &mut [u32], key: impl Fn(u32) -> u32, s: &Stack) {
    let mut keyed = with_cap(s, order.len());
    keyed.extend(order.iter().map(|&k| ((!key(k) as u64) << 32) | k as u64));
    // the index in the low bits makes the keys different: any sort is stable
    keyed.sort_unstable();
    for (o, k) in order.iter_mut().zip(keyed.iter()) {
        *o = *k as u32;
    }
}

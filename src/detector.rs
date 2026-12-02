//! The detector and the public API.

use crate::clusters::{ClusterTable, PT_PAD, cluster_map_size, gradient_points, order_clusters, resolve_runs};
use crate::decode::{
    DecodeOut, DecodeParams, FamGeom, FamLookup, QdTables, decode_quad_list, fam_geom, make_detection, quick_decode_init, reconcile, unpack_lookup,
};
use crate::image::{GrayImage, blur_kernel_size, blur_or_sharpen, decimate_rows, decimated_size, write_pgm};
use crate::pool::Pool;
use crate::quads::fit_quads;
use crate::stack::{SVec, Stacks, filled, with_cap};
use crate::threshold::{deglitch, rle_image, threshold_image};
use crate::types::{Detection, Family, Pt, Quad, QuadThreshParams, Run, Timing, UfNode};
use crate::unionfind::{connected_components, row_edges};
use std::time::Instant;

// Lanes of the calling thread's stacks for arrays that grow (see
// clusters.rs for lanes 1 to 5).
const L_A: usize = 6;
const L_B: usize = 7;

/// A detector: parameters, tag families and the last result.
pub struct Detector {
    /// Worker threads to use. 1 runs everything on the calling thread.
    pub nthreads: i32,
    /// Detect quads on an image decimated by this factor (1.5, or an
    /// integer). Corners are still refined on the full image.
    pub quad_decimate: f32,
    /// Gaussian blur of the decimated image (sigma), negative sharpens.
    pub quad_sigma: f32,
    /// Refine the quad edges on the full-resolution image.
    pub refine_edges: bool,
    /// How much to sharpen the sampled bits before decoding.
    pub decode_sharpening: f64,
    /// Write debug images (debug_preprocess.pnm, debug_threshold.pnm).
    pub debug: bool,
    pub qtp: QuadThreshParams,

    /// The result of the last detect().
    pub detections: Vec<Detection>,
    pub nquads: usize,
    pub timing: Timing,

    // The families, and their quick-decode tables.
    families: Vec<Family>,
    geoms: Vec<FamGeom>,
    looks: Vec<FamLookup>,
    tabs: QdTables,

    pool: Option<Pool>,
    // The data stacks of the calling thread: all arrays of a frame.
    stacks: Stacks,
    // Buffers kept between frames. Each frame writes all of their
    // elements before it reads them.
    buf_qim: Vec<u8>,
    buf_t: Vec<u8>,
    buf_uf: Vec<UfNode>,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    pub fn new() -> Detector {
        Detector {
            nthreads: 1,
            quad_decimate: 2.0,
            quad_sigma: 0.0,
            refine_edges: true,
            decode_sharpening: 0.25,
            debug: false,
            qtp: QuadThreshParams::default(),
            detections: Vec::new(),
            nquads: 0,
            timing: Timing::default(),
            families: Vec::new(),
            geoms: Vec::new(),
            looks: Vec::new(),
            tabs: QdTables::default(),
            pool: None,
            stacks: Stacks::new(),
            buf_qim: Vec::new(),
            buf_t: Vec::new(),
            buf_uf: Vec::new(),
        }
    }

    /// Stop the detector's worker threads. They start again when needed.
    pub fn shutdown(&mut self) {
        self.pool = None;
    }

    /// Add a tag family. `bits_corrected` is the maximum number of bit
    /// errors to correct (0 to 3). Returns false if it is out of range,
    /// the family is not valid, or there are already 16 families.
    pub fn add_family(&mut self, fam: Family, bits_corrected: i32) -> bool {
        if !(0..=3).contains(&bits_corrected) {
            return false;
        }
        if self.families.len() == 16 {
            return false;
        }
        if fam.codes.len() >= 65536 || fam.nbits <= 0 || fam.nbits > 64 {
            return false;
        }
        let nbits = fam.nbits as usize;
        if fam.bit_x.len() < nbits || fam.bit_y.len() < nbits {
            return false;
        }
        let qd = quick_decode_init(&fam, bits_corrected as u32, &mut self.tabs);
        self.geoms.push(fam_geom(&fam));
        self.looks.push(FamLookup { qd, ncodes: fam.codes.len(), nbits: fam.nbits as u32 });
        self.families.push(fam);
        true
    }

    /// Remove all families.
    pub fn clear_families(&mut self) {
        self.families.clear();
        self.geoms.clear();
        self.looks.clear();
        self.tabs = QdTables::default();
    }

    /// The name of the family a detection belongs to.
    pub fn family_name(&self, d: &Detection) -> &str {
        &self.families[d.family as usize].name
    }

    /// Detect tags in an image that owns its pixels.
    pub fn detect_image(&mut self, im: &GrayImage) {
        self.detect(&im.pixels, im.width, im.height, im.width);
    }

    /// Detect tags in a gray image: width x height pixels, rows `stride`
    /// bytes apart. The detections replace `detections`, sorted by id.
    pub fn detect(&mut self, pixels: &[u8], width: usize, height: usize, stride: usize) {
        self.detections.clear();
        self.nquads = 0;
        self.timing = Timing::default();
        if self.families.is_empty() {
            return;
        }
        if width < 8 || height < 8 {
            return;
        }
        assert!(stride >= width);
        assert!(pixels.len() >= (height - 1) * stride + width);
        let nthreads = (self.nthreads.max(1) as usize).min(64);
        let t_start = Instant::now();
        let pooled = nthreads > 1;
        if pooled {
            self.pool.get_or_insert_with(Pool::new).ensure(nthreads);
        }
        let st = &self.stacks;
        let s = st.scratch();
        let qtp = self.qtp;

        // the quad detection image: decimated, and blurred or sharpened
        let decimated = self.quad_decimate > 1.0;
        let (w, h) = if decimated { decimated_size(width, height, self.quad_decimate) } else { (width, height) };
        if w < 4 || h < 4 {
            return;
        }
        self.buf_qim.resize(w * h, 0);
        let qim = &mut self.buf_qim[..w * h];
        // with the pool, the threshold jobs decimate by 2 themselves (when
        // nothing else changes the decimated image first)
        let fuse_decimate = pooled && !qtp.deglitch && !self.debug && self.quad_decimate == 2.0 && blur_kernel_size(self.quad_sigma) <= 1;
        if fuse_decimate {
            // done by the threshold tasks
        } else if decimated {
            decimate_rows(pixels, stride, self.quad_decimate, qim, w, 0, h);
        } else {
            for (o, r) in qim.chunks_exact_mut(w).zip(pixels.chunks(stride)) {
                o.copy_from_slice(&r[..w]);
            }
        }
        let t_decimate = Instant::now();
        self.timing.decimate = (t_decimate - t_start).as_secs_f64();

        // Without decimation the C library blurs the caller's image in place,
        // so the decoder then samples the blurred image. The caller's image is
        // left alone here, and the decoder samples the blurred copy instead.
        let blurred = blur_or_sharpen(s, qim, w, h, self.quad_sigma);
        let t0 = Instant::now();
        self.timing.blur = (t0 - t_decimate).as_secs_f64();
        if self.debug {
            write_pgm("debug_preprocess.pnm", qim, w, h);
        }
        let decode_on_qim = blurred && !decimated;

        // Threshold, segment, cluster and fit quads on the quad detection
        // image.
        self.buf_t.resize(w * h, 0);
        let t = &mut self.buf_t[..w * h];
        let mut runs: SVec<Run> = Vec::new_in(st.lane(L_A));
        let mut row_off = with_cap(s, h + 1);
        if pooled && !qtp.deglitch {
            // the runs stay in the pool
            let src = if fuse_decimate { Some((pixels, stride)) } else { None };
            self.pool.as_mut().unwrap().threshold(st, qim, w, h, qtp.min_white_black_diff, nthreads, t, &mut row_off, src);
        } else {
            threshold_image(s, qim, w, h, w, qtp.min_white_black_diff, t);
            if qtp.deglitch {
                deglitch(s, t, w, h);
            }
            rle_image(s, t, w, h, &mut runs, &mut row_off);
            if pooled {
                self.pool.as_mut().unwrap().share_runs(&runs, &row_off, w, h);
            }
        }
        if self.debug {
            write_pgm("debug_threshold.pnm", t, w, h);
        }
        // the images do not change from here on
        let t = &*t;
        let im = &*qim;
        // the image that the decode samples
        let (dpix, ds) = if decode_on_qim { (im, width) } else { (pixels, stride) };
        let t1 = Instant::now();
        self.timing.threshold = (t1 - t0).as_secs_f64();

        let nruns = row_off[h] as usize;
        let nnodes = nruns + h;
        self.buf_uf.resize(nnodes, UfNode::default());
        let uf = &mut self.buf_uf[..nnodes];
        let mut edge = filled(s, 2 * h, 0u8);
        row_edges(t, w, h, &mut edge);
        if pooled {
            self.pool.as_mut().unwrap().connected_components(st, uf, &edge, w, h, &row_off, nthreads);
        } else {
            let mut tasks = with_cap(s, 2);
            connected_components(uf, &edge, w, h, &runs, &row_off, nthreads, &mut tasks);
        }
        let uf = &*uf;
        let t2 = Instant::now();
        self.timing.unionfind = (t2 - t1).as_secs_f64();

        // The family and quad-detection settings that fit_quads needs.
        let mut normal_border = false;
        let mut reversed_border = false;
        let mut mtw: i32 = 1000000;
        for f in &self.families {
            mtw = mtw.min(f.width_at_border);
            normal_border |= !f.reversed_border;
            reversed_border |= f.reversed_border;
        }
        if decimated {
            mtw = (mtw as f32 / self.quad_decimate) as i32;
        }
        let tag_width = mtw.max(3) as i64;
        let dp = DecodeParams {
            quad_decimate: self.quad_decimate,
            refine: self.refine_edges,
            decode_sharpening: self.decode_sharpening,
            w: width,
            h: height,
            s: ds,
        };
        let nf = self.families.len();

        let mut quads: SVec<Quad> = Vec::new_in(st.lane(L_B));
        let mut ct = ClusterTable::new(st, cluster_map_size(w, h, nthreads));
        let res;
        let t_fit;
        if pooled {
            // the clusters, the fit and the decode run as one pipeline: the
            // fit tasks read the cluster points where the cluster tasks left
            // them, and decode their own quads
            let mut r = DecodeOut::new(s, 0, nf);
            if h >= 3 {
                let t3 = self.pool.as_mut().unwrap().clusters_fit(
                    st,
                    &mut ct,
                    t,
                    w,
                    h,
                    &row_off,
                    uf,
                    &qtp,
                    im,
                    tag_width,
                    normal_border,
                    reversed_border,
                    nthreads,
                    &dp,
                    &self.geoms,
                    &self.looks,
                    &self.tabs,
                    dpix,
                    &mut quads,
                    &mut r,
                );
                self.timing.clusters = (t3 - t2).as_secs_f64();
            }
            t_fit = Instant::now();
            self.timing.fit_quads = (t_fit - t2).as_secs_f64() - self.timing.clusters;
            res = r;
        } else {
            let mut cpts: SVec<Pt> = Vec::new_in(st.lane(L_A));
            let mut cstart = with_cap(s, 0);
            {
                let mut rep = filled(s, nnodes, 0u32);
                let mut ok = filled(s, nnodes, 0u8);
                resolve_runs(uf, nnodes, qtp.min_cluster_pixels as i64, &mut rep, &mut ok);
                if h >= 3 {
                    // rows 1..h-2, each against the row below
                    let r0 = row_off[1] as usize;
                    let r1 = row_off[h] as usize;
                    gradient_points(
                        s,
                        &mut ct,
                        &t[w..h * w],
                        w,
                        1,
                        h - 2,
                        &runs[r0..r1],
                        &row_off[1..h + 1],
                        &rep[r0..r1],
                        &ok[r0..r1],
                        &rep[nruns + 1..nruns + h],
                        &ok[nruns + 1..nruns + h],
                    );
                }
            }
            order_clusters(s, &ct, &mut cpts, &mut cstart);
            let t3 = Instant::now();
            self.timing.clusters = (t3 - t2).as_secs_f64();
            fit_quads(s, &qtp, &cpts, &cstart, PT_PAD, im, w, h, tag_width, normal_border, reversed_border, &mut quads);
            t_fit = Instant::now();
            self.timing.fit_quads = (t_fit - t3).as_secs_f64();
            // Refine and decode every quad, in quad order.
            let mut r = DecodeOut::new(st.lane(L_A), quads.len(), nf);
            decode_quad_list(s, &mut quads, &dp, &self.geoms, &self.looks, &self.tabs, dpix, &mut r);
            res = r;
        }
        self.nquads = quads.len();

        // The detections of the decoded quads, in quad order.
        for (qi, q) in quads.iter().enumerate() {
            if res.hok[qi] == 0 {
                continue;
            }
            for fi in 0..nf {
                let k = qi * nf + fi;
                if res.status[k] == 0 {
                    continue;
                }
                let (id, hamming, rotation) = unpack_lookup(res.lookups[k]);
                let margin = res.margins[k];
                if margin >= 0.0 && hamming < 255 {
                    self.detections.push(make_detection(fi, id, hamming, rotation, margin, &q.h));
                }
            }
        }
        let t_decode = Instant::now();
        self.timing.decode = (t_decode - t_fit).as_secs_f64();

        reconcile(&mut self.detections);
        self.detections.sort_by_key(|d| d.id);
        let t_end = Instant::now();
        self.timing.reconcile = (t_end - t_decode).as_secs_f64();
        self.timing.total = (t_end - t_start).as_secs_f64();
    }
}

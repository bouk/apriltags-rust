// Command-line demo: detect tags in PGM images, with the options of the
// C library's apriltag_demo.
use apriltag::{Detector, GrayImage, Timing};
use std::fmt::Write;

fn usage() {
    println!("Usage: apriltag_demo [options] <input files>");
    println!("  -h, --help             Show this help");
    println!("  -d, --debug            Enable debugging output (slow)");
    println!("  -q, --quiet            Reduce output");
    println!("  -f, --family <name>    Tag family to use [tag36h11]");
    println!("  -i, --iters <n>        Repeat processing on input set this many times [1]");
    println!("  -t, --threads <n>      Use this many CPU threads [1]");
    println!("  -a, --hamming <n>      Detect tags with up to this many bit errors [1]");
    println!("  -x, --decimate <f>     Decimate input image by this factor [2.0]");
    println!("  -b, --blur <f>         Apply low-pass blur to input; negative sharpens [0.0]");
    println!("  -0, --refine-edges     Spend more time trying to align edges of tags [true]");
    println!("      --save-detections <file>  Save detections to this file as TSV");
    println!("      --hex-detections <file>   Save detections with exact hex floats");
    println!("      --timing           Print the time of each stage");
    println!("      --deglitch, --min-cluster-pixels <n>, --max-nmaxima <n>, --min-white-black-diff <n>,");
    println!("      --max-line-fit-mse <f>, --sharpening <f>, --critical-angle <deg>: detector parameters");
}

fn fail(msg: String) -> ! {
    println!("{msg}");
    std::process::exit(1)
}

fn num<T: std::str::FromStr>(s: &str, what: &str) -> T {
    s.parse().unwrap_or_else(|_| fail(format!("bad {what}: {s}")))
}

/// C's %a format for doubles.
fn fmt_hex(out: &mut String, v: f64) {
    let bits = v.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64;
    let mut m = bits & 0xfffffffffffff;
    if bits >> 63 != 0 {
        out.push('-');
    }
    if e == 0 && m == 0 {
        out.push_str("0x0p+0");
        return;
    }
    if e == 0x7ff {
        out.push_str(if m == 0 { "inf" } else { "nan" });
        return;
    }
    let (lead, ex) = if e == 0 { (0, -1022) } else { (1, e - 1023) };
    write!(out, "0x{lead}").unwrap();
    if m != 0 {
        out.push('.');
        let mut nd = 13;
        while m & 0xf == 0 {
            m >>= 4;
            nd -= 1;
        }
        write!(out, "{m:0nd$x}").unwrap();
    }
    write!(out, "p{ex:+}").unwrap();
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let mut family = "tag36h11".to_string();
    let mut iters = 1usize;
    let mut threads = 1i32;
    let mut hamming = 1i32;
    let mut decimate = 2.0f64;
    let mut blur = 0.0f64;
    let mut refine = true;
    let mut quiet = false;
    let mut debug = false;
    let mut tsv_path = None;
    let mut hex_path = None;
    let mut inputs = Vec::new();
    let mut deglitch = false;
    let mut timing = false;
    let mut mcp = 24i32;
    let mut maxnm = 10i32;
    let mut mwbd = 5i32;
    let mut mse = 10.0f64;
    let mut sharpening = 0.25f64;
    let mut crit_deg = 10.0f64;
    let mut i = 1;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut next = || {
            i += 1;
            if i >= argv.len() {
                fail(format!("missing value for {a}"));
            }
            argv[i].as_str()
        };
        match a {
            "-h" | "--help" => return usage(),
            "-d" | "--debug" => debug = true,
            "-q" | "--quiet" => quiet = true,
            "-f" | "--family" => family = next().to_string(),
            "-i" | "--iters" => iters = num(next(), "integer"),
            "-t" | "--threads" => threads = num(next(), "integer"),
            "-a" | "--hamming" => hamming = num(next(), "integer"),
            "-x" | "--decimate" => decimate = num(next(), "number"),
            "-b" | "--blur" => blur = num(next(), "number"),
            "-0" | "--refine-edges" => refine = false,
            "--save-detections" => tsv_path = Some(next().to_string()),
            "--deglitch" => deglitch = true,
            "--timing" => timing = true,
            "--min-cluster-pixels" => mcp = num(next(), "integer"),
            "--max-nmaxima" => maxnm = num(next(), "integer"),
            "--min-white-black-diff" => mwbd = num(next(), "integer"),
            "--max-line-fit-mse" => mse = num(next(), "number"),
            "--sharpening" => sharpening = num(next(), "number"),
            "--critical-angle" => crit_deg = num(next(), "number"),
            "--hex-detections" => hex_path = Some(next().to_string()),
            _ => inputs.push(a.to_string()),
        }
        i += 1;
    }

    let mut td = Detector::new();
    let Some(fam) = apriltag::family_by_name(&family) else {
        println!("Unrecognized tag family name. Use e.g. \"tag36h11\".");
        std::process::exit(255);
    };
    if !td.add_family(fam, hamming) {
        println!("\"hamming\" parameter is out-of-range.");
        std::process::exit(255);
    }
    td.quad_decimate = decimate as f32;
    td.quad_sigma = blur as f32;
    td.nthreads = threads;
    td.debug = debug;
    td.refine_edges = refine;
    td.qtp.deglitch = deglitch;
    td.qtp.min_cluster_pixels = mcp;
    td.qtp.max_nmaxima = maxnm;
    td.qtp.min_white_black_diff = mwbd;
    td.qtp.max_line_fit_mse = mse as f32;
    td.decode_sharpening = sharpening;
    td.qtp.cos_critical_rad = (crit_deg * std::f64::consts::PI / 180.0).cos() as f32;

    let mut tsv = String::from("image\titer\tid\thamming\tmargin\tcx\tcy\tx0\ty0\tx1\ty1\tx2\ty2\tx3\ty3\n");
    let mut hex = String::new();
    let mut im = GrayImage::default();
    let mut total_time = 0.0;
    let mut total_quads = 0;
    let mut stages = Timing::default();
    for iter in 0..iters {
        for path in &inputs {
            if !apriltag::read_pnm(path, &mut im) {
                println!("couldn't load {path}");
                continue;
            }
            if !quiet {
                println!("loading {path}");
            }
            td.detect_image(&im);
            total_time += td.timing.total;
            stages.decimate += td.timing.decimate;
            stages.blur += td.timing.blur;
            stages.threshold += td.timing.threshold;
            stages.unionfind += td.timing.unionfind;
            stages.clusters += td.timing.clusters;
            stages.fit_quads += td.timing.fit_quads;
            stages.decode += td.timing.decode;
            stages.reconcile += td.timing.reconcile;
            total_quads += td.nquads;
            for d in &td.detections {
                if !quiet {
                    println!("detection: id {}, hamming {}, margin {}", d.id, d.hamming, d.decision_margin);
                }
                write!(tsv, "{path}\t{iter}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}", d.id, d.hamming, d.decision_margin, d.c[0], d.c[1]).unwrap();
                for p in &d.p {
                    write!(tsv, "\t{:.4}\t{:.4}", p[0], p[1]).unwrap();
                }
                tsv.push('\n');
                write!(hex, "{path} {} {} ", d.id, d.hamming).unwrap();
                fmt_hex(&mut hex, d.decision_margin as f64);
                for v in d.c.iter().chain(d.p.iter().flatten()).chain(d.h.iter()) {
                    hex.push(' ');
                    fmt_hex(&mut hex, *v);
                }
                hex.push('\n');
            }
        }
    }
    if let Some(p) = tsv_path {
        std::fs::write(p, tsv).unwrap_or_else(|e| fail(format!("write failed: {e}")));
    }
    if let Some(p) = hex_path {
        std::fs::write(p, hex).unwrap_or_else(|e| fail(format!("write failed: {e}")));
    }
    let n = (iters * inputs.len()) as f64;
    println!("images {} iters {} quads {} ms_per_image {:.3}", inputs.len(), iters, total_quads / iters.max(1), total_time * 1000.0 / n);
    if timing {
        let line = |name: &str, v: f64| println!("  {name} {:.3} ms", v * 1000.0 / n);
        line("decimate", stages.decimate);
        line("blur", stages.blur);
        line("threshold", stages.threshold);
        line("unionfind", stages.unionfind);
        line("clusters", stages.clusters);
        line("fit_quads", stages.fit_quads);
        line("decode", stages.decode);
        line("reconcile", stages.reconcile);
    }
}

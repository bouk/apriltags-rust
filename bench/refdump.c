// Reference driver for the C apriltag library (faster3 branch).
// Runs detection on PGM/JPG files and writes detections in two formats:
// the apriltag_demo TSV format (%.4f) and an exact hex-float format (%a).
// Usage: refdump [-f fam] [-t thr] [-a hamm] [-x dec] [-b blur] [-0] [-i iters]
//                [--tsv out.tsv] [--hex out.txt] [--pgm-out dir] files...
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "apriltag.h"
#include "tag36h11.h"
#include "tag25h9.h"
#include "tag16h5.h"
#include "tagCircle21h7.h"
#include "tagCircle49h12.h"
#include "tagStandard41h12.h"
#include "tagStandard52h13.h"
#include "tagCustom48h12.h"
#include "tag36h10.h"
#include "common/image_u8.h"
#include "common/pjpeg.h"
#include "common/timeprofile.h"

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int ends_with(const char *s, const char *e) {
    size_t a = strlen(s), b = strlen(e);
    return a >= b && strcasecmp(s + a - b, e) == 0;
}

int main(int argc, char **argv) {
    const char *fam = "tag36h11", *tsv = NULL, *hex = NULL, *pgmdir = NULL;
    int threads = 1, hamming = 1, refine = 1, iters = 1;
    double dec = 2.0, blur = 0.0;
    int nfiles = 0; char **files = calloc(argc, sizeof(char*));
    int deglitch = 0, mcp = 24, maxnm = 10, mwbd = 5;
    double mse = 10.0, sharpening = 0.25, crit_deg = 10.0;
    for (int i = 1; i < argc; i++) {
        char *a = argv[i];
        if (!strcmp(a, "-f")) fam = argv[++i];
        else if (!strcmp(a, "-t")) threads = atoi(argv[++i]);
        else if (!strcmp(a, "-a")) hamming = atoi(argv[++i]);
        else if (!strcmp(a, "-x")) dec = atof(argv[++i]);
        else if (!strcmp(a, "-b")) blur = atof(argv[++i]);
        else if (!strcmp(a, "-0")) refine = 0;
        else if (!strcmp(a, "-i")) iters = atoi(argv[++i]);
        else if (!strcmp(a, "--tsv")) tsv = argv[++i];
        else if (!strcmp(a, "--hex")) hex = argv[++i];
        else if (!strcmp(a, "--pgm-out")) pgmdir = argv[++i];
        else if (!strcmp(a, "--deglitch")) deglitch = 1;
        else if (!strcmp(a, "--min-cluster-pixels")) mcp = atoi(argv[++i]);
        else if (!strcmp(a, "--max-nmaxima")) maxnm = atoi(argv[++i]);
        else if (!strcmp(a, "--min-white-black-diff")) mwbd = atoi(argv[++i]);
        else if (!strcmp(a, "--max-line-fit-mse")) mse = atof(argv[++i]);
        else if (!strcmp(a, "--sharpening")) sharpening = atof(argv[++i]);
        else if (!strcmp(a, "--critical-angle")) crit_deg = atof(argv[++i]);
        else files[nfiles++] = a;
    }
    apriltag_family_t *tf = NULL;
    if (!strcmp(fam, "tag36h11")) tf = tag36h11_create();
    else if (!strcmp(fam, "tag36h10")) tf = tag36h10_create();
    else if (!strcmp(fam, "tag25h9")) tf = tag25h9_create();
    else if (!strcmp(fam, "tag16h5")) tf = tag16h5_create();
    else if (!strcmp(fam, "tagCircle21h7")) tf = tagCircle21h7_create();
    else if (!strcmp(fam, "tagCircle49h12")) tf = tagCircle49h12_create();
    else if (!strcmp(fam, "tagStandard41h12")) tf = tagStandard41h12_create();
    else if (!strcmp(fam, "tagStandard52h13")) tf = tagStandard52h13_create();
    else if (!strcmp(fam, "tagCustom48h12")) tf = tagCustom48h12_create();
    else { fprintf(stderr, "bad family\n"); return 1; }

    apriltag_detector_t *td = apriltag_detector_create();
    apriltag_detector_add_family_bits(td, tf, hamming);
    td->quad_decimate = dec;
    td->quad_sigma = blur;
    td->nthreads = threads;
    td->refine_edges = refine;
    td->qtp.deglitch = deglitch;
    td->qtp.min_cluster_pixels = mcp;
    td->qtp.max_nmaxima = maxnm;
    td->qtp.min_white_black_diff = mwbd;
    td->qtp.max_line_fit_mse = mse;
    td->decode_sharpening = sharpening;
    td->qtp.cos_critical_rad = cos(crit_deg * M_PI / 180);

    image_u8_t **ims = calloc(nfiles, sizeof(void*));
    for (int f = 0; f < nfiles; f++) {
        if (ends_with(files[f], "jpg")) {
            int err = 0;
            pjpeg_t *pj = pjpeg_create_from_file(files[f], 0, &err);
            if (!pj) { fprintf(stderr, "jpeg fail %s\n", files[f]); return 1; }
            ims[f] = pjpeg_to_u8_baseline(pj);
            pjpeg_destroy(pj);
        } else {
            ims[f] = image_u8_create_from_pnm(files[f]);
        }
        if (!ims[f]) { fprintf(stderr, "load fail %s\n", files[f]); return 1; }
        if (pgmdir) {
            const char *base = strrchr(files[f], '/'); base = base ? base + 1 : files[f];
            char path[4096]; snprintf(path, sizeof path, "%s/%.*s.pgm", pgmdir,
                (int)(strrchr(base, '.') ? strrchr(base, '.') - base : (long)strlen(base)), base);
            image_u8_write_pnm(ims[f], path);
        }
    }
    if (pgmdir) return 0;

    FILE *ft = tsv ? fopen(tsv, "w") : NULL;
    FILE *fh = hex ? fopen(hex, "w") : NULL;
    if (ft) fprintf(ft, "image\titer\tid\thamming\tmargin\tcx\tcy\tx0\ty0\tx1\ty1\tx2\ty2\tx3\ty3\n");
    double total = 0; long ndet = 0, nq = 0;
    char stage_names[32][32]; double stage_ms[32] = {0}; int nstages = 0;
    for (int it = 0; it < iters; it++) {
        for (int f = 0; f < nfiles; f++) {
            double t0 = now_ms();
            zarray_t *dets = apriltag_detector_detect(td, ims[f]);
            total += now_ms() - t0;
            nq += td->nquads;
            {
                int64_t last = td->tp->utime;
                for (int k = 0; k < zarray_size(td->tp->stamps) && k < 32; k++) {
                    struct timeprofile_entry *st;
                    zarray_get_volatile(td->tp->stamps, k, &st);
                    if (k >= nstages) { strcpy(stage_names[k], st->name); nstages = k + 1; }
                    stage_ms[k] += (st->utime - last) / 1000.0;
                    last = st->utime;
                }
            }
            for (int i = 0; i < zarray_size(dets); i++) {
                apriltag_detection_t *det; zarray_get(dets, i, &det);
                ndet++;
                if (it == iters - 1 && ft)
                    fprintf(ft, "%s\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n",
                        files[f], 0, det->id, det->hamming, det->decision_margin, det->c[0], det->c[1],
                        det->p[0][0], det->p[0][1], det->p[1][0], det->p[1][1],
                        det->p[2][0], det->p[2][1], det->p[3][0], det->p[3][1]);
                if (it == iters - 1 && fh) {
                    fprintf(fh, "%s %d %d %a %a %a", files[f], det->id, det->hamming,
                        (double)det->decision_margin, det->c[0], det->c[1]);
                    for (int k = 0; k < 4; k++) fprintf(fh, " %a %a", det->p[k][0], det->p[k][1]);
                    for (int k = 0; k < 9; k++) fprintf(fh, " %a", det->H->data[k]);
                    fprintf(fh, "\n");
                }
            }
            apriltag_detections_destroy(dets);
        }
    }
    printf("images %d iters %d detections %ld quads %ld total_ms %.3f ms_per_image %.3f\n",
        nfiles, iters, ndet / iters, nq / iters, total, total / (iters * nfiles));
    if (getenv("STAGES"))
        for (int k = 0; k < nstages; k++)
            printf("  %-24s %8.3f ms\n", stage_names[k], stage_ms[k] / (iters * nfiles));
    if (ft) fclose(ft);
    if (fh) fclose(fh);
    return 0;
}

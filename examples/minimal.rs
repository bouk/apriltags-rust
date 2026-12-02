// Detect tag36h11 tags in one PGM image.
fn main() {
    let path = std::env::args().nth(1).expect("usage: minimal <image.pgm>");
    let mut im = apriltag::GrayImage::default();
    if !apriltag::read_pnm(&path, &mut im) {
        eprintln!("couldn't load {path}");
        std::process::exit(1);
    }
    let mut td = apriltag::Detector::new();
    td.add_family(apriltag::tag36h11(), 2);
    td.detect_image(&im);
    for d in &td.detections {
        println!("{} id {} at ({:.1}, {:.1})", td.family_name(d), d.id, d.c[0], d.c[1]);
    }
}

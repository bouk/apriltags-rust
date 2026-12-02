#!/usr/bin/env bash
# Compare this port against the C reference (built with -march=native
# -ffp-contract=off) bit for bit, over a matrix of parameters.
# Usage: bench/compare.sh <refdump> <demo> [images...]
set -u
REF=$1; GO=$2; shift 2
IMAGES=("$@")
[ ${#IMAGES[@]} -eq 0 ] && IMAGES=(bench/images/*.pgm)
TMP=$(mktemp -d)
pass=0; fail=0
run() {
    local args="$*"
    $REF $args --hex $TMP/c.hex "${IMAGES[@]}" > $TMP/c.out 2>&1
    $GO -q $args --hex-detections $TMP/g.hex "${IMAGES[@]}" > $TMP/g.out 2>&1
    local nc=$(wc -l < $TMP/c.hex)
    # the quad candidate counts must match too
    local qc=$(grep -o 'quads [0-9]*' $TMP/c.out | head -1)
    local qg=$(grep -o 'quads [0-9]*' $TMP/g.out | head -1)
    if cmp -s $TMP/c.hex $TMP/g.hex && [ "$qc" = "$qg" ]; then
        pass=$((pass+1)); echo "ok   ($nc dets) $args"
    else
        fail=$((fail+1)); echo "FAIL ($nc dets, port $(wc -l < $TMP/g.hex); C $qc, port $qg) $args"
    fi
}
for t in 1 4; do
  for f in tag36h11 tagStandard41h12 tagStandard52h13; do
    for x in 1 1.5 2 3; do
      run -t $t -f $f -x $x
    done
    run -t $t -f $f -0
    run -t $t -f $f -b 0.8
    run -t $t -f $f -b -0.8
    run -t $t -f $f -b 2.5 -x 1
  done
done
for f in tag16h5 tag25h9 tag36h10 tagCircle21h7 tagCircle49h12 tagCustom48h12; do
  run -t 1 -f $f
done
for a in 0 2 3; do run -t 1 -a $a; done
run -t 1 --deglitch
run -t 2 --deglitch -x 1
run -t 1 --min-cluster-pixels 5 --max-nmaxima 20
run -t 3 --min-white-black-diff 20 --max-line-fit-mse 4
run -t 1 --sharpening 0.6 --critical-angle 25
run -t 8 -x 4
run -t 16 -x 1
echo "passed $pass, failed $fail"
rm -rf $TMP
[ $fail -eq 0 ]

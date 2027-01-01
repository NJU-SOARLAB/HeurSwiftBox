#!/usr/bin/env bash
# Write reports and detection archives into a separate directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export SB_DATA=${SB_DATA:-$PWD/data}
export SB_WORK=${SB_WORK:-$PWD/work}
export PYTHONPATH="$PWD/training:$PWD/python:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
destination=${SB_OUTPUT:-$SB_WORK/evaluation}
jobs=${SB_JOBS:-8}
mkdir -p "$destination"/{voc,coco,mini,web,masks}
case "${1:-all}" in
  all|voc|coco|mini|web|web-coco) ;;
  *) echo 'Usage: bash tools/evaluate.sh [voc|coco|mini|web|web-coco|all]' >&2;exit 2;;
esac
if [[ ${1:-all} = all || ${1:-all} = voc ]];then
  export SB_COCO=0
  sha256sum -c reports/voc/models.sha256
  for tag in swiftbox nano pocket;do
    for preset in balanced fast detail quality;do
      echo "$tag $preset"
      python -u tools/eval_voc.py --split test --model "models/$tag.sbx" --preset "$preset" --short --jobs "$jobs" --cache "$destination/voc/blocks" --save "$destination/voc/$tag-$preset"
    done
  done
  for preset in balanced quality;do
    python tools/audit_voc.py "$destination/voc/swiftbox-$preset.npz" --save "$destination/voc/audit-$preset.json"
  done
  python tools/audit_voc.py "$destination/voc/swiftbox-quality.npz" --web-threshold --save "$destination/voc/audit-web-threshold.json"
fi
if [[ ${1:-all} = all || ${1:-all} = coco ]];then
  sha256sum -c reports/coco/model.sha256
  for preset in balanced fast detail quality;do
    python -u tools/eval_coco.py --preset "$preset" --jobs "$jobs" --cache "$destination/coco/blocks" --save "$destination/coco/$preset.json"
  done
  python -u tools/eval_coco.py --shared --model models/coco80.sbx --threshold .28 --preset quality --jobs "$jobs" --cache "$destination/coco/blocks" --save "$destination/coco/shared-coco80.json"
  python -u tools/eval_coco.py --shared --model models/swiftbox.sbx --threshold .40 --preset quality --jobs "$jobs" --cache "$destination/coco/blocks" --save "$destination/coco/shared-swiftbox.json"
fi
if [[ ${1:-all} = all || ${1:-all} = mini ]];then
  export SB_COCO=0
  extra=()
  if [[ $(uname -sm) == 'Linux x86_64' ]];then
    sh mini/seed/build.sh
    sh mini/pin/build.sh
    sha256sum -c reports/mini/programs.sha256
    extra+=(--assembly)
  else
    grep '  mini/release/' reports/mini/programs.sha256 | sha256sum -c -
  fi
  python -u mini/test_c.py --jobs "$jobs" --split test --save "$destination/mini/eval.json" --prediction-dir "$destination/mini" "${extra[@]}"
  for key in s10 duo weave;do
    kernel=()
    if [[ $key == duo ]]; then kernel+=(--library mask/release/duomask.wasm); fi
    python -u tools/eval_masks.py --predictions "$destination/mini/$key-test.npz" --jobs "$jobs" --save "$destination/masks/voc07-test-$key.json" "${kernel[@]}"
    python -u tools/audit_voc.py "$destination/mini/$key-test.npz" --save "$destination/mini/audit-$key.json"
    if [[ $key != weave ]]; then
      python -u tools/audit_voc.py "$destination/mini/$key-test.npz" --web-threshold --save "$destination/mini/audit-web-$key.json"
    fi
  done
fi
if [[ ${1:-all} = all || ${1:-all} = web ]];then
  export SB_COCO=0
  python -u tools/eval_wasm.py --split test --preset quality --jobs "$jobs" --cache "$destination/web/blocks" --save "$destination/web/swiftbox-quality"
  python -u tools/audit_voc.py "$destination/web/swiftbox-quality.npz" --save "$destination/web/audit-quality.json"
  python -u tools/eval_masks.py --predictions "$destination/web/swiftbox-quality.npz" --save "$destination/masks/voc07-test-auto.json" --jobs "$jobs"
fi
if [[ ${1:-all} = all || ${1:-all} = web-coco ]];then
  cfg=(--preset quality --jobs "$jobs" --cache "$destination/coco/web-blocks")
  python -u tools/eval_coco.py "${cfg[@]}" --wasm build/swiftbox.wasm --model models/swiftbox.sbx --shared --threshold .40 --save "$destination/coco/web-shared-swiftbox.json" --mask-report "$destination/masks/coco-val-auto.json"
  python -u tools/eval_coco.py "${cfg[@]}" --wasm build/swiftbox80.wasm --model models/coco80.sbx --threshold .28 --save "$destination/coco/web-coco80.json"
  python -u tools/eval_coco.py "${cfg[@]}" --wasm build/swiftbox80.wasm --model models/coco80.sbx --shared --threshold .28 --save "$destination/coco/web-shared-coco80.json"
  for key in s10 duo weave;do
    python -u tools/eval_coco.py --compact "$key" --jobs "$jobs" --cache "$destination/coco/web-blocks" --threshold .28 --save "$destination/coco/web-shared-$key.json" --mask-report "$destination/masks/coco-val-$key.json"
  done
fi

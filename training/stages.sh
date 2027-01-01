# Sourced by both training pipelines. Set SB_RESUME=1 only for an identical
# source tree, data, settings and toolchain. A partial stage has no marker.
stage() {
  local mark="$SB_WORK/.$1.ok"
  shift
  if [[ ${SB_RESUME:-0} == 1 && -e $mark ]]; then
    echo "Reusing ${mark##*/}"
    return 0
  fi
  rm -f "$mark"
  "$@"
  touch "$mark"
}

#!/bin/sh
set -eu
export OMP_WAIT_POLICY=PASSIVE
case "$0" in
    */*) tool_dir=${0%/*} ;;
    *) tool_dir=. ;;
esac
exec "$tool_dir/shoal" "$@"

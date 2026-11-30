#!/bin/bash
# Build this benchmark against several AMReX trees and run them in turn.
#
#   compare.sh build "<make args>" label=tree [label=tree ...]
#   compare.sh run   "<launcher>"  label [label ...]
#
# A tree is a directory or a git revision of this repository. A revision is
# checked out as a detached worktree under $WORK/src. Nothing is fetched: the
# revision has to be in the repository already.
# Builds and logs go to $WORK (default: ./gridstride-work).
set -eu

mode=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
work=${WORK:-$PWD/gridstride-work}
mkdir -p "$work"

case $mode in
build)
    makeargs=$1; shift
    for spec in "$@"; do
        label=${spec%%=*}
        tree=${spec#*=}
        if [ ! -d "$tree" ]; then
            if ! git -C "$here" rev-parse --verify --quiet "$tree^{commit}" > /dev/null; then
                echo "compare.sh: revision $tree is not in this repository" >&2
                exit 1
            fi
            if [ ! -d "$work/src/$label" ]; then
                mkdir -p "$work/src"
                git -C "$here" worktree add --detach "$work/src/$label" "$tree"
            fi
            tree=$work/src/$label
        fi
        tree=$(cd "$tree" && pwd)
        mkdir -p "$work/$label"
        cp "$here/main.cpp" "$here/GNUmakefile" "$here/Make.package" "$work/$label/"
        echo "building $label against $tree"
        if ! (cd "$work/$label" && make -j"${NPROC:-16}" AMREX_HOME="$tree" $makeargs > build.log 2>&1); then
            echo "compare.sh: build failed, see $work/$label/build.log" >&2
            exit 1
        fi
    done
    ;;
run)
    launcher=$1; shift
    for rep in 1 2 3; do
        for label in "$@"; do
            exe=$(cd "$work/$label" && ls main*.ex | head -1)
            echo "run $rep of $label"
            (cd "$work/$label" && $launcher ./"$exe" > "run$rep.log" 2>&1)
        done
    done
    python3 "$here/tabulate.py" "$work" "$@" | tee "$work/summary.txt"
    ;;
*)
    echo "usage: compare.sh build|run ..." >&2
    exit 1
    ;;
esac

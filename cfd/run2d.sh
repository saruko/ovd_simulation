#!/bin/bash
# 2 次元断面のケースのメッシュを作り、interFoam を回す。
#   bash run2d.sh <ケースのフォルダ> [並列数] [meshonly]
# ケースは make_case2d.py で作っておく。ログはケースの log.* に出る。
CASE=$(realpath "$1")
NP=${2:-1}
MODE=${3:-run}
source /usr/lib/openfoam/openfoam2412/etc/bashrc   # set -e の前に読む（bashrc は 0 以外で返ることがある）
set -e
cd "$CASE"

gmsh geom.geo -3 -format msh22 -o geom.msh > log.gmsh 2>&1
gmshToFoam geom.msh > log.gmshToFoam 2>&1
transformPoints -scale '(0.001 0.001 0.001)' > log.transformPoints 2>&1   # mm → m
changeDictionary > log.changeDictionary 2>&1
checkMesh > log.checkMesh 2>&1 || true
grep -E "cells:|Max non-orth|Max skewness|Mesh OK|Failed" log.checkMesh || true
[ "$MODE" = "meshonly" ] && exit 0

if [ "$NP" -gt 1 ]; then
    cat > system/decomposeParDict <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $NP;
method scotch;
EOF
    decomposePar -force > log.decomposePar 2>&1
    mpirun -np "$NP" interFoam -parallel > log.interFoam 2>&1
    reconstructPar > log.reconstructPar 2>&1
else
    interFoam > log.interFoam 2>&1
fi
postProcess -func writeCellCentres -latestTime > log.cellCentres 2>&1 || true
tail -n 3 log.interFoam

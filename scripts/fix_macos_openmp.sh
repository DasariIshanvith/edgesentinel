#!/usr/bin/env bash
# XGBoost's macOS wheel needs libomp. The usual fix is `brew install libomp`; when that
# is not practical (it can compile CMake/LLVM from source on older macOS), this script
# reuses the libomp that scikit-learn's wheel already bundles. Changes only the venv.
set -euo pipefail
VENV="${1:-.venv}"
SITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
SRC="$SITE/sklearn/.dylibs/libomp.dylib"
LIB="$SITE/xgboost/lib/libxgboost.dylib"
[[ -f "$SRC" && -f "$LIB" ]] || { echo "install scikit-learn and xgboost first" >&2; exit 1; }
cp "$SRC" "$SITE/xgboost/lib/libomp.dylib"
install_name_tool -id @rpath/libomp.dylib "$SITE/xgboost/lib/libomp.dylib"
otool -l "$LIB" | grep -q "path @loader_path " || install_name_tool -add_rpath @loader_path "$LIB"
codesign --force -s - "$SITE/xgboost/lib/libomp.dylib" "$LIB"
"$VENV/bin/python" -c "import xgboost; print('xgboost', xgboost.__version__, 'OK')"

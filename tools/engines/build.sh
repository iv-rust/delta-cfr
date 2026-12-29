#!/bin/bash
# Downloads two checkers engines and builds them for the checkers example.
# Usage: tools/engines/build.sh <new folder>
set -euo pipefail

tools=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"

fetch() {
    git clone --quiet "$2" "$1"
    git -C "$1" checkout --quiet "$3"
}
fetch guinn https://github.com/jonkr2/GuiNN_Checkers b12f109319c88bd0a3b0cf2b8fdca995469083db
fetch checkerboard https://github.com/eygilbert/CheckerBoard 2fd92fda5577b5ec1f78fbba1ad02d35daaf7812

cp -R guinn/src guinn-port
mkdir simple-port shim
cp "$tools/win.h" shim
cp checkerboard/source/{simplech.c,enginedefs.h,cb_interface.h} simple-port
python3 -I "$tools/port.py" guinn-port simple-port
for header in windows Windows conio intrin nmmintrin immintrin ShlObj Shlwapi; do
    echo "#include \"win.h\"" >"shim/$header.h"
done

flags="-std=c++17 -O3 -mcpu=native -w -Wno-c++11-narrowing"
clang++ $flags -Ishim -Isimple-port -x c++ simple-port/simplech.c "$tools/simple.cpp" -o simple
cd guinn-port
clang++ $flags -DNDEBUG -I../shim -I. -include ../shim/windows.h '-DDisplayText(x)=' \
    {board,checkersNN,database,engine,evaluate,movegen,openingBook,search,transcript}.cpp \
    NeuralNet/NeuralNet.cpp "$tools/guinn.cpp" -o ../guinn-engine
cd ..

echo "Players for the checkers example, with a limit such as d9 or t1000:"
echo "name=engine:<limit>:$PWD/simple"
echo "name=engine:<limit>:$PWD/guinn-engine $PWD/guinn/bin"

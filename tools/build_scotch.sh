#!/bin/sh
# Builds Scotch 7.0.18 into target/scotch, to compare with. Needs GCC and CMake; on
# Windows run it in Git Bash with MinGW-w64, on Linux flex and bison must be there.
#
#     sh tools/build_scotch.sh
#     export SCOTCH_LIBRARY=<the path that it prints>
set -e
cd "$(dirname "$0")/.."
mkdir -p target/scotch/src
cd target/scotch

fetch() { # url, file, sha256
    [ -f "$2" ] || curl -fsSL -o "$2" "$1"
    echo "$3 *$2" | sha256sum -c -
}
fetch https://gitlab.inria.fr/scotch/scotch/-/archive/v7.0.18/scotch-v7.0.18.tar.gz \
    scotch.tar.gz 2cbdcf6da5a08ca31437d7c967b243b3c96d621409ecb710768de2aa2e09802d
tar xzf scotch.tar.gz -C src --strip-components=1

case "$(uname)" in
MINGW* | MSYS*)
    fetch https://github.com/lexxmark/winflexbison/releases/download/v2.5.25/win_flex_bison-2.5.25.zip \
        winflexbison.zip 8d324b62be33604b2c45ad1dd34ab93d722534448f55a16ca7292de32b6ac135
    unzip -q -o winflexbison.zip -d winflexbison
    here="$(pwd -W)"
    set -- -DBISON_EXECUTABLE="$here/winflexbison/win_bison.exe" \
        -DFLEX_EXECUTABLE="$here/winflexbison/win_flex.exe"
    # Ninja refuses Scotch's build files because of a cycle in them.
    generator="MinGW Makefiles"
    library=build/bin/libscotch.dll
    ;;
*)
    generator="Unix Makefiles"
    library=build/lib/libscotch.so
    ;;
esac

cmake -G "$generator" -S src -B build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBUILD_SHARED_LIBS=ON \
    -DLIBSCOTCHERR=scotcherr -DBUILD_FORTRAN=OFF -DBUILD_PTSCOTCH=OFF \
    -DBUILD_LIBESMUMPS=OFF -DBUILD_LIBSCOTCHMETIS=OFF -DENABLE_TESTS=OFF \
    -DUSE_ZLIB=OFF -DUSE_LZMA=OFF -DUSE_BZ2=OFF "$@" >configure.log
cmake --build build --target scotch -j 8 >build.log 2>&1 || { tail build.log; exit 1; }
echo "SCOTCH_LIBRARY=$( (pwd -W 2>/dev/null || pwd) )/$library"

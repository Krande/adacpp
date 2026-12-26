@echo on

@REM Switch backslashes to forward slashes in LIBRARY_PREFIX
set LIBRARY_PREFIX=%LIBRARY_PREFIX:\=/%

@REM Switch backslashes to forward slashes in SP_DIR
set PYTHON_SITE_PACKAGES=%SP_DIR:\=/%

@REM A compiler cache for CI, off unless it is named. It changes no flag. cl.exe only starts the compiler, which is in the
@REM DLLs beside it: ccache hashes them too, and caches nothing when it can't find one.
for %%i in (cl.exe) do set "CL_DIR=%%~dp$PATH:i"
if not "%ADACPP_CCACHE%"=="" (
    set "CMAKE_C_COMPILER_LAUNCHER=%ADACPP_CCACHE:\=/%"
    set "CMAKE_CXX_COMPILER_LAUNCHER=%ADACPP_CCACHE:\=/%"
    set "CCACHE_COMPILERCHECK=content"
    set "CCACHE_EXTRAFILES=%CL_DIR%c1.dll;%CL_DIR%c1xx.dll;%CL_DIR%c2.dll"
)

@REM Build with CMake
cmake -B build -S . -G Ninja ^
    -DCMAKE_INSTALL_PREFIX="%LIBRARY_PREFIX%" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DBUILD_PYTHON=ON ^
    -DBUILD_STP2GLB=ON ^
    -DSTP2GLB_BIN_DIR="%LIBRARY_PREFIX%/bin" ^
    -DBUILD_WASM=OFF ^
    -DPython_EXECUTABLE="%PYTHON%" ^
    -DPYTHON_INCLUDE_DIR="%LIBRARY_INC%" ^
    -DPYTHON_LIBRARY="%PYTHON_LIB%" ^
    -DPYTHON_SITE_PACKAGES="%PYTHON_SITE_PACKAGES%"

if errorlevel 1 exit 1

cmake --build build

if errorlevel 1 exit 1

cmake --install build

if errorlevel 1 exit 1

@REM adacpp._render, the headless WebGPU renderer: its own CMake project (src/render), installed into the package.
cmake -B build-render -S src/render -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_PREFIX_PATH="%LIBRARY_PREFIX%" ^
    -DADACPP_RENDER_PYTHON=ON ^
    -DPython_EXECUTABLE="%PYTHON%" ^
    -DCMAKE_INSTALL_PREFIX="%LIBRARY_PREFIX%" ^
    -DADACPP_RENDER_PY_INSTALL_DIR="%PYTHON_SITE_PACKAGES%/adacpp"

if errorlevel 1 exit 1

cmake --build build-render --target _render

if errorlevel 1 exit 1

cmake --install build-render

if errorlevel 1 exit 1

@REM Install Python package files
%PYTHON% -m pip install . --no-deps --no-build-isolation -vv

if errorlevel 1 exit 1

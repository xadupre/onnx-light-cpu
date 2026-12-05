Using ml_cpu_compute from another C++ project
=============================================

``ml_cpu_compute`` is a standalone C++20 library for calling numerical kernels
directly. You need CMake 3.15 or newer and a C++20 compiler, but not ONNX,
onnx-light, or Python.

Download only the compute sources
---------------------------------

From the root of your own repository, use a partial clone with no initial
checkout, then restrict the checkout to ``ml_cpu_compute/``:

.. code-block:: bash

    git clone --depth 1 --no-tags --filter=blob:none --no-checkout --branch main \
        https://github.com/xadupre/onnx-light-cpu.git ../compute-source
    git -C ../compute-source sparse-checkout set --no-cone '/ml_cpu_compute/'
    git -C ../compute-source checkout main

Git downloads commit and tree metadata, but fetches file contents only for
``ml_cpu_compute/``. The non-cone pattern excludes files at the repository
root, and ``--no-checkout`` prevents fetching them before the pattern is set.
If you already have a copy of that directory, you can skip the Git commands;
it contains everything needed to build the library.

Build and install the library
-----------------------------

Configure the ``ml_cpu_compute`` directory itself, not the upstream
repository root. Keep its tests disabled to avoid downloading GoogleTest.

.. code-block:: bash

    cmake -S ../compute-source/ml_cpu_compute -B ../build-compute \
        -DCMAKE_BUILD_TYPE=Release -DML_CPU_COMPUTE_BUILD_TESTS=OFF
    cmake --build ../build-compute --config Release --parallel
    cmake --install ../build-compute --config Release --prefix "$PWD/../install-compute"

Link from your own repository
-----------------------------

In your project's ``CMakeLists.txt``, find the installed package and link
your executable to its exported target. The target supplies the include
directory, C++20 requirement, and platform thread dependency.

.. literalinclude:: ../examples/cpp/standalone_compute/CMakeLists.txt
    :language: cmake

Save this example as ``main.cc`` alongside your ``CMakeLists.txt``. It
multiplies two row-major matrices without loading an ONNX model.

.. literalinclude:: ../examples/cpp/standalone_compute/main.cc
    :language: cpp

Configure your project with ``CMAKE_PREFIX_PATH`` pointing to the compute
installation prefix:

.. code-block:: bash

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="$PWD/../install-compute"
    cmake --build build --config Release --parallel
    (cd build && ctest -C Release -V)

The example prints ``58 64`` and ``139 154`` on separate lines. Only the
installed package is needed when building your application; the upstream
source and build directories are not used.

# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests the cross-repository CI ownership contract."""

import ast
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_CORE_WORKFLOW = (_ROOT / ".github" / "workflows" / "ci_core.yml").read_text(encoding="utf-8")
_DOCS_WORKFLOW = (_ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
_STANDALONE_WORKFLOW = (_ROOT / ".github" / "workflows" / "cpp_standalone.yml").read_text(
    encoding="utf-8"
)
_PIXI_WORKFLOW = (_ROOT / ".github" / "workflows" / "cq_pixi.yml").read_text(encoding="utf-8")
_RELEASE_WORKFLOW = (_ROOT / ".github" / "workflows" / "build_release_wheel.yml").read_text(
    encoding="utf-8"
)
_CPP_RELEASE_WORKFLOW = (_ROOT / ".github" / "workflows" / "build_release_cpp.yml").read_text(
    encoding="utf-8"
)
_CODECOV_CONFIG = (_ROOT / ".codecov.yml").read_text(encoding="utf-8")
_CPP_COVERAGE_WORKFLOW = (_ROOT / ".github" / "workflows" / "cpp_coverage_weekly.yml").read_text(
    encoding="utf-8"
)
_PYTHON_COVERAGE_WORKFLOW = (
    _ROOT / ".github" / "workflows" / "python_coverage_weekly.yml"
).read_text(encoding="utf-8")
_DEPENDABOT_CONFIG = (_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")


def test_documentation_build_is_linux_only():
    assert "runs-on: ubuntu-latest" in _DOCS_WORKFLOW
    assert "matrix:" not in _DOCS_WORKFLOW
    assert "sphinx-build -W -b html docs dist/html" in _DOCS_WORKFLOW
    assert "PYTHONPATH: ${{ github.workspace }}" in _DOCS_WORKFLOW


def test_documentation_runs_weekly_outside_regular_ci():
    triggers = _DOCS_WORKFLOW.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
    assert "  workflow_dispatch:\n" in triggers
    assert "  schedule:\n" in triggers
    assert triggers.count("- cron:") == 1
    assert '- cron: "0 6 * * 1"' in triggers
    assert "  push:" not in triggers
    assert "  pull_request:" not in triggers
    assert "  workflow_call:" not in triggers


def test_documentation_failures_open_an_issue_with_a_run_link():
    build_job, report_job = _DOCS_WORKFLOW.split("  report_failure:\n", 1)
    assert "issues: write" not in build_job
    assert "    needs: ci-core-night-doc\n" in report_job
    assert (
        "    if: ${{ failure() && needs.ci-core-night-doc.result == 'failure' }}\n" in report_job
    )
    assert "      issues: write\n" in report_job
    assert "GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in report_job
    assert "GH_REPO: ${{ github.repository }}" in report_job
    assert (
        "DOCS_RUN_URL: ${{ github.server_url }}/${{ github.repository }}"
        "/actions/runs/${{ github.run_id }}" in report_job
    )
    assert "gh issue create" in report_job
    assert '--title "Documentation build failed"' in report_job
    assert '--body "The documentation build failed. See ${DOCS_RUN_URL} for logs."' in report_job


def test_pixi_ci_uses_locked_environments():
    setup = _PIXI_WORKFLOW.split("      - name: Set up pixi", 1)[1].split(
        "      - name: Show pixi info", 1
    )[0]
    assert "uses: prefix-dev/setup-pixi@" in setup
    assert "environments: ${{ matrix.environment }}" in setup
    assert "locked: true" in setup
    for command in re.findall(r"run: (pixi run .*)", _PIXI_WORKFLOW):
        assert "--locked" in shlex.split(command), command


def test_documentation_builds_onnx_light_main():
    assert (
        "git clone --depth 1 --branch main https://github.com/xadupre/onnx-light.git "
        "/tmp/onnx-light"
    ) in _DOCS_WORKFLOW
    assert ".[docs,dev]" not in _DOCS_WORKFLOW
    assert "--onnx-light-source" in _DOCS_WORKFLOW
    assert "--cpp-tests" not in _DOCS_WORKFLOW
    assert "python -m pytest" not in _DOCS_WORKFLOW


def test_standalone_source_build_allows_time_for_both_projects():
    standalone_job = _STANDALONE_WORKFLOW.split("  standalone_inference:", 1)[1]
    assert "timeout-minutes: 60" in standalone_job
    assert "- name: Build and install onnx-light\n" in standalone_job
    assert "- name: Build and install onnx-light-cpu\n" in standalone_job


def test_macos_cpp_release_verifies_both_slices_with_apple_lipo():
    assert 'lipo "$library" -verify_arch arm64 x86_64\n' in _CPP_RELEASE_WORKFLOW


def test_arm_sve_emulation_allows_time_for_all_vector_lengths():
    sve_job = _CORE_WORKFLOW.split("  arm_gemm_sve:\n", 1)[1].split("  onnx_light_release:\n", 1)[
        0
    ]
    assert "    timeout-minutes: 90\n" in sve_job
    for vector_length in (4, 1, 3):
        assert f"qemu-aarch64 -cpu max,sve=on,sve-max-vq={vector_length}" in sve_job


def test_arm_sve_emulation_bounds_and_reports_each_test_group():
    sve_job = _CORE_WORKFLOW.split("  arm_gemm_sve:\n", 1)[1].split("  onnx_light_release:\n", 1)[
        0
    ]
    commands = [
        shlex.split(line.strip()) for line in sve_job.splitlines() if "qemu-aarch64 -cpu" in line
    ]
    expected = {
        (vector_length, test_filter)
        for vector_length in (4, 1, 3)
        for test_filter in ("$GEMM_KERNEL_FILTER", "$GEMM_PLAN_FILTER")
    } | {(4, "IntegerVnniKernel.*:IntegerPacked4Bit.*")}
    assert len(commands) == len(expected)
    for command in commands:
        assert command[:7] == [
            "/usr/bin/time",
            "-v",
            "timeout",
            "--kill-after=30s",
            "10m",
            "qemu-aarch64",
            "-cpu",
        ]
        assert command[8:10] == ["-L", "/usr/aarch64-linux-gnu"]
        assert command[10:12] == ["build-sve/tests/ml_cpu_compute_tests", "--gtest_print_time=1"]
        assert len(command) == 13
        assert command[12].startswith("--gtest_filter=")
    assert {
        (int(command[7].rsplit("=", 1)[1]), command[12].removeprefix("--gtest_filter="))
        for command in commands
    } == expected


def test_standalone_source_build_uses_onnx_light_main():
    standalone_job = _STANDALONE_WORKFLOW.split("  standalone_inference:", 1)[1]
    assert (
        "git clone --depth 1 --branch main https://github.com/xadupre/onnx-light.git "
        '"${RUNNER_TEMP}/onnx-light"' in standalone_job
    )


def test_standalone_source_build_uses_clang():
    standalone_job = _STANDALONE_WORKFLOW.split("  standalone_inference:", 1)[1]
    environment = standalone_job.split("    env:\n", 1)[1].split("    steps:\n", 1)[0]
    assert "      CC: clang\n" in environment
    assert "      CXX: clang++\n" in environment


def test_linux_integration_and_legacy_isa_use_supported_runtime():
    source_job = _CORE_WORKFLOW.split("  setup_onnx_light_source:", 1)[1].split(
        "  report_pr_benchmark:", 1
    )[0]
    assert source_job.count("os: ubuntu-24.04") == 2
    assert "os: ubuntu-latest" not in source_job
    release_job = _CORE_WORKFLOW.split("  onnx_light_release:\n", 1)[1]
    assert "    runs-on: ubuntu-24.04\n" in release_job
    fallback_job = _STANDALONE_WORKFLOW.split("  fallback_isa:\n", 1)[1].split(
        "  standalone_inference:\n", 1
    )[0]
    assert "    runs-on: ubuntu-24.04\n" in fallback_job
    assert "for cpu in Opteron_G1 SandyBridge; do" in fallback_job


def test_legacy_isa_exercises_the_standalone_compute_suite():
    fallback_job = _STANDALONE_WORKFLOW.split("  fallback_isa:\n", 1)[1].split(
        "  standalone_inference:\n", 1
    )[0]
    assert "cmake -S ml_cpu_compute -B build-fallback" in fallback_job
    assert "-DML_CPU_COMPUTE_BUILD_TESTS=ON" in fallback_job
    assert "--target ml_cpu_compute_tests\n" in fallback_job
    assert './build-fallback/tests/ml_cpu_compute_tests --gtest_filter="$filter"' in fallback_job
    assert "SimdLevel.*" in fallback_job


def test_onnx_light_build_workflows_install_cmake_four_or_newer():
    for name, build_command in (
        ("ci_core.yml", "git clone --depth 1 --branch main"),
        ("docs.yml", "git clone --depth 1 --branch main"),
        ("cpp_standalone.yml", "git clone --depth 1 --branch main"),
        ("avx2_parity.yml", "python setup.py"),
    ):
        workflow = (_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        install = re.search(r'(?:python -m )?pip install "cmake>=4"', workflow)
        assert install is not None, name
        assert install.start() < workflow.index(build_command), name


def test_core_workflow_installs_cmake_outside_build_isolation():
    core_job = _CORE_WORKFLOW.split("  core_tests:", 1)[1].split("  setup_onnx_light_source:", 1)[
        0
    ]
    install = core_job.index('python -m pip install "cmake>=4"')
    build = core_job.index("pip install --no-deps -C build-dir=build")
    reconfigure = core_job.index("cmake -S . -B build -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF")
    test = core_job.index("ctest --test-dir build")
    assert install < build
    assert build < reconfigure < test


def test_standalone_installs_metadata_dependencies_without_onnx_light(tmp_path):
    core_job = _CORE_WORKFLOW.split("  core_tests:", 1)[1].split("  setup_onnx_light_source:", 1)[
        0
    ]
    dependency_step = core_job.split("      - name: Install standalone test dependencies\n", 1)[
        1
    ].split("      - name:", 1)[0]
    script = textwrap.dedent(
        dependency_step.split("python - <<'PY'", 1)[1]
        .split("\n", 1)[1]
        .split("\n          PY", 1)[0]
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["numpy>=2", "onnx-light==9.8.7", "other-runtime>=1"]\n'
        '[project.optional-dependencies]\ndev = ["pytest>=8", "another-tool>=3"]\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "numpy>=2",
        "other-runtime>=1",
        "pytest>=8",
        "another-tool>=3",
    ]
    assert 'python -m pip install -r "${RUNNER_TEMP}/standalone-requirements.txt"' in (
        dependency_step
    )
    for platform in ("Unix", "Windows"):
        build_step = core_job.split(f"      - name: Build and install package ({platform})", 1)[
            1
        ].split("      - name:", 1)[0]
        assert "--no-deps" in build_step


def test_source_integration_uses_matching_nanobind_abi():
    cmake = (_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert (
        "option(ONNX_LIGHT_CPU_PYTHON_STABLE_ABI\n"
        '       "Build Python extensions with CPython\'s stable ABI." ON)'
    ) in cmake
    assert "list(APPEND _onnx_light_cpu_nanobind_abi STABLE_ABI)" in cmake
    modules = {
        "_cpukernels": "PY_KERNELS_SOURCES",
        "_cpuregister": "PY_REGISTER_SOURCES",
    }
    for module, sources in modules.items():
        assert (
            f"nanobind_add_module({module} ${{_onnx_light_cpu_nanobind_abi}} ${{{sources}}})"
        ) in cmake
        assert f"nanobind_add_module({module} STABLE_ABI " not in cmake
    assert "-C wheel.py-api=cp312" in _DOCS_WORKFLOW
    assert "-C wheel.py-api=cp312" in _CORE_WORKFLOW
    assert "-C cmake.define.ONNX_LIGHT_PYTHON_STABLE_ABI=OFF" in _CORE_WORKFLOW
    assert "-DONNX_LIGHT_CPU_PYTHON_STABLE_ABI=${{ matrix.stable-abi }}" in _CORE_WORKFLOW


def test_release_wheels_build_and_test_session_registration_before_upload():
    for job in ("build_wheels_linux", "build_wheels_windows", "build_wheels_macos"):
        body = _RELEASE_WORKFLOW.split(f"  {job}:", 1)[1].split("  build_wheels_", 1)[0]
        assert 'CIBW_BUILD_FRONTEND: "pip; args: --no-build-isolation"' in body
        clone_release = (
            "python {project}/tools_ol_cpu/onnx_light_release.py clone {project}/../onnx-light"
        )
        assert clone_release in body
        install_release = "python {project}/tools_ol_cpu/onnx_light_release.py install"
        generate_import_libraries = (
            "python {project}/tools_ol_cpu/onnx_light_release.py generate-import-libraries "
            "{project}/../onnx-light/build"
        )
        if job == "build_wheels_windows":
            assert generate_import_libraries in body
            assert body.index(install_release) < body.index(generate_import_libraries)
        else:
            assert generate_import_libraries not in body
        assert "CIBW_BEFORE_BUILD: >-" in body
        assert (
            "CIBW_BEFORE_BUILD: >-\n"
            '            python -m pip install "cmake>=4" scikit-build-core nanobind==3.1.0 &&\n'
            f"            {install_release}"
        ) in body
        assert f"CIBW_BEFORE_TEST: {install_release}" in body
        assert "python -m pip install -C wheel.py-api=cp312" not in body
        assert "git clone --depth 1 --branch main" not in body
        assert "-DONNX_LIGHT_CPU_RELEASE_WHEEL=ON" in body
        assert "-DONNX_LIGHT_CPU_PYTHON_STABLE_ABI=OFF" in body
        smoke_test = "python {project}/unittests/python/wheel_registration_smoke.py"
        test_command = (
            f"CIBW_TEST_COMMAND: >-\n            python -m pip check &&\n            {smoke_test}"
        )
        if job == "build_wheels_macos":
            assert (
                f"{test_command} &&\n"
                '            python -c "from onnx_light_cpu import register_kernels; '
                'register_kernels()"'
            ) in body
            assert (
                "CIBW_REPAIR_WHEEL_COMMAND_MACOS: >-\n"
                "            DYLD_LIBRARY_PATH=\"$(python -c 'from onnx_light import "
                "get_cpp_build_info as i;\n"
                '            print(i()["library_dir"])\')" delocate-wheel --exclude '
                "liblib_onnx_\n"
                "            --require-archs x86_64,arm64 -w {dest_dir} {wheel}"
            ) in body
        else:
            assert f"{test_command}\n" in body
            assert "CIBW_REPAIR_WHEEL_COMMAND_MACOS" not in body
        assert (
            body.index("CIBW_TEST_COMMAND:")
            < body.index("uses: ./.github/actions/check-wheel-sboms")
            < body.index("name: Upload artifacts")
            < body.index("Attach wheels to GitHub Release")
        )


def test_macos_release_can_be_recovered_without_rebuilding_other_platforms():
    inputs = _RELEASE_WORKFLOW.split("  workflow_dispatch:\n", 1)[1].split("  push:\n", 1)[0]
    assert "      macos_only:\n" in inputs
    assert "        type: boolean\n        default: false" in inputs
    linux_job = _RELEASE_WORKFLOW.split("  build_wheels_linux:", 1)[1].split(
        "  build_wheels_windows:", 1
    )[0]
    assert "    if: ${{ !inputs.macos_only }}" in linux_job
    windows_job, macos_job = _RELEASE_WORKFLOW.split("  build_wheels_windows:", 1)[1].split(
        "  build_wheels_macos:", 1
    )
    assert "    needs: build_wheels_linux" in windows_job
    assert "    needs:" not in macos_job
    assert "    runs-on: macos-latest" in macos_job
    assert "ref: ${{ inputs.tag || github.ref }}" in macos_job
    assert 'CIBW_BUILD: "cp312-* cp313-* cp314-*"' in macos_job
    assert "CIBW_ARCHS: universal2" in macos_job
    assert (
        "CIBW_BEFORE_TEST: python {project}/tools_ol_cpu/onnx_light_release.py install"
        in macos_job
    )
    assert "if: github.ref_type == 'tag' || inputs.tag != ''" in macos_job
    assert "gh release upload" in macos_job


def test_windows_release_repair_keeps_onnx_light_dlls_external():
    windows_job = _RELEASE_WORKFLOW.split("  build_wheels_windows:", 1)[1].split(
        "  build_wheels_macos:", 1
    )[0]
    repair = windows_job.split("CIBW_REPAIR_WHEEL_COMMAND_WINDOWS: >-\n", 1)[1].split(
        "          CIBW_", 1
    )[0]
    dependencies = ";".join(
        f"lib_onnx_{component}.dll"
        for component in ("core", "proto", "kernels", "backend_test", "op", "shape", "threads")
    )
    assert shlex.split(repair) == [
        "delvewheel",
        "repair",
        "--exclude",
        dependencies,
        "-w",
        "{dest_dir}",
        "{wheel}",
    ]


def test_linux_release_repair_keeps_onnx_light_libraries_external():
    linux_job = _RELEASE_WORKFLOW.split("  build_wheels_linux:", 1)[1].split(
        "  build_wheels_windows:", 1
    )[0]
    repair = linux_job.split("CIBW_REPAIR_WHEEL_COMMAND_LINUX: >-\n", 1)[1].split(
        "          CIBW_", 1
    )[0]
    dependencies = [
        argument
        for component in ("core", "proto", "kernels", "backend_test", "op", "shape", "threads")
        for argument in ("--exclude", f"liblib_onnx_{component}.so")
    ]
    assert shlex.split(repair) == [
        "auditwheel",
        "repair",
        *dependencies,
        "-w",
        "{dest_dir}",
        "{wheel}",
    ]


def test_release_wheel_maps_the_core_windows_import_library():
    cmake = (_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    release_block = cmake.split("if(ONNX_LIGHT_CPU_RELEASE_WHEEL)", 1)[1].split(
        "option(ONNX_LIGHT_CPU_ENABLE_COVERAGE", 1
    )[0]
    assert 'if(_component STREQUAL "CORE")' in release_block
    assert 'set(ONNX_LIGHT_CPU_ONNX_LIGHT_IMPLIB "${_import_lib_path}")' in release_block


def test_onnx_light_main_integration_runs_on_every_supported_os():
    source_job = _CORE_WORKFLOW.split("  setup_onnx_light_source:", 1)[1].split(
        "  report_pr_benchmark:", 1
    )[0]
    for os_name in ("ubuntu-24.04", "windows-latest", "macos-latest"):
        assert f"os: {os_name}" in source_job
    assert source_job.count("python-abi: stable") == 3
    assert source_job.count("python-abi: native") == 1
    assert source_job.count("matrix.python-abi == 'stable'") == 5
    assert "name: onnx-light main (" in source_job
    assert (
        "git clone --depth 1 --branch main https://github.com/xadupre/onnx-light.git "
        '"${onnx_light_source}"'
    ) in source_job
    assert "scikit-build-core setuptools" in source_job
    assert "ONNX_LIGHT_CPU_ONNX_LIGHT_IMPLIB_DIR=" in source_job
    assert "--cpp-tests --onnx-light-source" in source_job
    assert "-DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON" in source_job
    assert "sccache --start-server || :" in source_job
    assert "0.1.19" not in source_job


def test_coverage_runs_weekly_outside_regular_ci():
    for workflow in (_CPP_COVERAGE_WORKFLOW, _PYTHON_COVERAGE_WORKFLOW):
        triggers = workflow.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        assert "  workflow_dispatch:\n" in triggers
        assert "  schedule:\n" in triggers
        assert triggers.count("- cron:") == 1
        assert '- cron: "0 5 * * 1"' in triggers
        assert "  push:" not in triggers
        assert "  pull_request:" not in triggers
        assert "  workflow_call:" not in triggers
    assert "--cov" not in _CORE_WORKFLOW
    assert "codecov/codecov-action@" not in _CORE_WORKFLOW
    assert "run: pytest --durations=10 unittests $ONNX_LIGHT_PYTEST_ARGS" in _CORE_WORKFLOW


def test_weekly_python_coverage_builds_and_reports():
    build = _PYTHON_COVERAGE_WORKFLOW.index(
        "python setup.py build_ext --inplace --onnx-light-source"
    )
    test = _PYTHON_COVERAGE_WORKFLOW.index(
        "python -m pytest --durations=10 --cov=onnx_light_cpu "
        "--cov-report=xml --cov-report=term-missing unittests"
    )
    upload = _PYTHON_COVERAGE_WORKFLOW.index("uses: codecov/codecov-action@")
    assert build < test < upload
    assert "pytest-cov" in _PYTHON_COVERAGE_WORKFLOW
    assert "files: ./coverage.xml" in _PYTHON_COVERAGE_WORKFLOW
    assert "flags: python-${{ runner.os }}" in _PYTHON_COVERAGE_WORKFLOW


def test_coverage_is_carried_forward_between_weekly_runs():
    for flag in ("cpp", "python-Linux"):
        assert f"{flag}:\n    carryforward: true" in _CODECOV_CONFIG


def test_cpp_coverage_exercises_native_and_emulated_processors():
    matrix = _CPP_COVERAGE_WORKFLOW.split("        include:\n", 1)[1].split("    steps:\n", 1)[0]
    profiles = {}
    for entry in matrix.split("          - processor: ")[1:]:
        lines = entry.splitlines()
        profiles[lines[0]] = {
            key.strip(): value.strip().strip('"')
            for key, value in (line.split(":", 1) for line in lines[1:])
        }
    assert profiles == {
        "x86-native": {"os": "ubuntu-latest", "launcher": ""},
        "arm64-native": {"os": "ubuntu-24.04-arm", "launcher": ""},
        "sse2": {"os": "ubuntu-latest", "launcher": "qemu-x86_64;-cpu;Opteron_G1"},
        "avx": {"os": "ubuntu-latest", "launcher": "qemu-x86_64;-cpu;SandyBridge"},
        "avx2": {"os": "ubuntu-latest", "launcher": "qemu-x86_64;-cpu;Haswell"},
        "avx512": {"os": "ubuntu-latest", "launcher": "sde64;-spr;--"},
        "sve": {
            "os": "ubuntu-24.04-arm",
            "launcher": "qemu-aarch64;-cpu;max,sve=on,sve-max-vq=4",
        },
    }
    assert "CMAKE_TEST_LAUNCHER: ${{ matrix.launcher }}" in _CPP_COVERAGE_WORKFLOW
    assert "if: startsWith(matrix.launcher, 'qemu-')" in _CPP_COVERAGE_WORKFLOW
    assert "sudo apt-get install -y qemu-user" in _CPP_COVERAGE_WORKFLOW
    assert "if: matrix.processor == 'avx512'" in _CPP_COVERAGE_WORKFLOW
    assert "sha256sum --check" in _CPP_COVERAGE_WORKFLOW
    assert 'echo "${RUNNER_TEMP}/sde" >> "$GITHUB_PATH"' in _CPP_COVERAGE_WORKFLOW


def test_cpp_coverage_reports_include_compute_sources_and_unique_artifacts():
    for source in ("onnx_light_cpu/", "ml_cpu_compute/src/", "ml_cpu_compute/include/"):
        assert f"--filter '{source}'" in _CPP_COVERAGE_WORKFLOW
    assert "name: cpp-coverage-${{ matrix.processor }}" in _CPP_COVERAGE_WORKFLOW
    assert "name: cpp-${{ matrix.processor }}" in _CPP_COVERAGE_WORKFLOW
    assert "flags: cpp\n" in _CPP_COVERAGE_WORKFLOW
    assert "Fail on empty coverage report" in _CPP_COVERAGE_WORKFLOW


def test_compute_coverage_inlines_header_helpers_for_baseline_callers():
    compute_library = (_ROOT / "ml_cpu_compute" / "cmake" / "ComputeLibrary.cmake").read_text(
        encoding="utf-8"
    )
    coverage_options = compute_library.split("if(ML_CPU_COMPUTE_ENABLE_COVERAGE)\n", 1)[1]
    assert "target_compile_options(ml_cpu_compute PUBLIC --coverage -O1 -g)" in coverage_options
    assert "target_link_options(ml_cpu_compute PUBLIC --coverage)" in coverage_options


def test_dependabot_updates_actions_and_python_dependencies():
    assert _DEPENDABOT_CONFIG.startswith("version: 2\nupdates:\n")
    for ecosystem, group in (("github-actions", "actions"), ("pip", "pip")):
        assert (
            f'  - package-ecosystem: "{ecosystem}"\n'
            '    directory: "/"\n'
            "    schedule:\n"
            "      interval: monthly\n"
            "    cooldown:\n"
            "      default-days: 7\n"
            "    groups:\n"
            f"      {group}:\n"
            "        patterns:\n"
            '          - "*"\n'
        ) in _DEPENDABOT_CONFIG


def test_native_kernel_tests_require_compatible_runtime_and_extension_in_standalone():
    standalone_job, source_jobs = _CORE_WORKFLOW.split("  setup_onnx_light_source:", 1)
    source_job = source_jobs.split("  report_pr_benchmark:", 1)[0]
    assert 'installed = version("onnx-light")' in standalone_job
    assert ">= (0, 2, 7)" in standalone_job
    assert 'find_spec("onnx_light_cpu.onnx_py._cpuregister") is not None' in standalone_job
    assert "ONNX_LIGHT_PYTEST_ARGS=" in standalone_job
    for filename in (
        "test_api_doc.py",
        "test_attention_parity_benchmark.py",
        "test_avx2_parity_benchmark.py",
        "test_avx2_parity_isolation.py",
        "test_backend_cases_benchmark_plot_data.py",
        "test_benchmark_cli.py",
        "test_bias_gelu_parity_benchmark.py",
        "test_binary_parity_benchmark.py",
        "test_cdist_parity_benchmark.py",
        "test_cpp_api_pages.py",
        "test_documentation_examples.py",
        "test_exp_log_parity_benchmark.py",
        "test_gemm_parity_benchmark.py",
        "test_gather_block_quantized.py",
        "test_microsoft_gelu.py",
        "test_integer_gemm_parity_benchmark.py",
        "test_kernels_doc.py",
        "test_kernels_e2e.py",
        "test_kernels_doc_e2e.py",
        "test_native_package_import.py",
        "test_nonzero.py",
        "test_processor_performance_profile.py",
        "test_reduce_sum_kernel.py",
        "test_register.py",
        "test_rotary_embedding.py",
        "test_scatter_nd.py",
        "test_simd_detection.py",
        "test_simplified_layer_normalization.py",
        "test_skip_layer_normalization.py",
        "test_skip_simplified_layer_normalization.py",
        "test_matmul_nbits_parity_benchmark.py",
        "test_moe.py",
        "test_microsoft_attention.py",
        "test_qmoe.py",
        "test_tanh.py",
        "test_benchmark_model.py",
        "test_benchmark_model_generate.py",
        "test_tree_ensemble_parity_benchmark.py",
    ):
        exclusion = f"--ignore=unittests/python/{filename}"
        assert f'"{filename}"' in standalone_job
        assert exclusion not in source_job
    assert "run: python -m pytest unittests" in source_job
    assert "Set up Whisper export dependencies" in source_job
    assert "git clone --depth 1 --branch main https://github.com/xadupre/mbext.git" in source_job
    assert "torch==2.15.0" in source_job
    assert "transformers==5.22.1 scipy==1.18.1" in source_job
    assert 'ONNX_LIGHT_CPU_REQUIRE_WHISPER_EXPORT: "1"' in source_job
    assert (
        "python -m pytest unittests/python/test_microsoft_attention.py -k native_whisper"
        in source_job
    )


def test_pull_requests_validate_the_pinned_onnx_light_release():
    release_job = _CORE_WORKFLOW.split("  onnx_light_release:\n", 1)[1]
    version = release_job.index(
        "ONNX_LIGHT_RELEASE=$(python tools_ol_cpu/onnx_light_release.py version)"
    )
    clone = release_job.index(
        'python tools_ol_cpu/onnx_light_release.py clone --version "${ONNX_LIGHT_RELEASE}" '
        '"${GITHUB_WORKSPACE}/../onnx-light"'
    )
    install = release_job.index(
        'python tools_ol_cpu/onnx_light_release.py install --version "${ONNX_LIGHT_RELEASE}"'
    )
    build = release_job.index(
        "python setup.py build_ext --inplace --cpp-tests --onnx-light-source"
    )
    test = release_job.index("python -m pytest unittests $GENERATION_PYTEST_ARGS")
    assert version < clone < install < build < test
    assert "--branch main" not in release_job
    assert "ONNX_LIGHT_PYTEST_ARGS" not in release_job
    assert "-DONNX_LIGHT_CPU_PYTHON_STABLE_ABI=${ONNX_LIGHT_RELEASE_STABLE_ABI}" in release_job
    assert "info['python_stable_abi']" in release_job


def test_release_generation_tests_follow_runtime_features(tmp_path):
    release_job = _CORE_WORKFLOW.split("  onnx_light_release:\n", 1)[1]
    integration = release_job.split("      - name: Run onnx-light integration tests\n", 1)[1]
    script = textwrap.dedent(
        integration.split("python - <<'PY'", 1)[1].split("\n", 1)[1].split("\n          PY", 1)[0]
    )
    exclusion = "--ignore=unittests/python/test_benchmark_model_generate.py"

    def run_selection(name, source):
        root = tmp_path / name
        package = root / "onnx_light" / "onnx_py"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        (package / "__init__.py").touch()
        (package / "_onnxpykernels.py").write_text(source, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
        )

    for state, prepare, pipeline in (
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ):
        source = "from types import SimpleNamespace\nruntime = SimpleNamespace()\n"
        if state:
            source += "class GenerationState:\n"
            source += "    def prepare(self):\n        pass\n" if prepare else "    pass\n"
            source += "runtime.GenerationState = GenerationState\n"
        if pipeline:
            source += "runtime.LoadedRuntimePipeline = object\n"
        result = run_selection(f"{state}-{prepare}-{pipeline}", source)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == ("" if state and prepare and pipeline else exclusion)

    broken = run_selection("broken", 'raise ImportError("broken native runtime")\n')
    assert broken.returncode != 0
    assert "broken native runtime" in broken.stderr
    assert "python -m pytest unittests $GENERATION_PYTEST_ARGS" in integration


def test_standalone_unix_install_retries_transient_wheel_download_failure():
    standalone_job = _CORE_WORKFLOW.split("  setup_onnx_light_source:", 1)[0]
    unix_install = standalone_job.split("      - name: Build and install package (Unix)", 1)[
        1
    ].split("      - name: Build and install package (Windows)", 1)[0]
    assert "for attempt in 1 2 3; do" in unix_install
    assert "pip install" in unix_install
    assert 'if [ "$attempt" -eq 3 ]; then' in unix_install
    assert "exit 1" in unix_install


def test_pr_benchmark_infers_filters_and_updates_comment():
    source_job = _CORE_WORKFLOW.split("  setup_onnx_light_source:", 1)[1].split(
        "  report_pr_benchmark:", 1
    )[0]
    report_job = _CORE_WORKFLOW.split("  report_pr_benchmark:", 1)[1].split(
        "  arm_gemm_native:", 1
    )[0]
    assert "runner.os == 'Linux'" in source_job
    assert (
        "onnx_light_cpu/(backend_test/cases|kernels)/|ml_cpu_compute/(src|include)/" in source_job
    )
    assert '--from-pr "${{ github.event.pull_request.html_url }}"' in source_job
    assert "actions/upload-artifact@v7" in source_job
    assert "needs: setup_onnx_light_source" in report_job
    assert "pull-requests: write" in report_job
    assert "gh pr comment" in report_job


def test_pr_benchmark_change_detection_skips_release_metadata():
    detection = _CORE_WORKFLOW.split("      - name: Detect benchmark changes\n", 1)[1].split(
        "      - name: Benchmark modified operator and data type\n", 1
    )[0]
    pattern = re.search(r"grep -Eq '([^']+)'", detection)
    assert pattern is not None
    for paths, expected in (
        (
            (
                "CHANGELOGS.md\nCMakeLists.txt\nml_cpu_compute/CMakeLists.txt\n"
                "onnx_light_cpu/__init__.py\npyproject.toml\nsetup.py\n"
                "unittests/python/test_project_metadata.py\n"
            ),
            False,
        ),
        ("ml_cpu_compute/cmake/ComputeLibrary.cmake\n", False),
        ("ml_cpu_compute/src/math/abs.cc\n", True),
        ("ml_cpu_compute/include/ml_cpu_compute/math/math.h\n", True),
        ("onnx_light_cpu/backend_test/cases/math/cases_abs.cc\n", True),
        ("onnx_light_cpu/kernels/math/abs_kernel.cc\n", True),
        ("CMakeLists.txt\nml_cpu_compute/src/math/abs.cc\n", True),
    ):
        assert bool(re.search(pattern.group(1), paths, re.M)) == expected, paths


def test_python_test_classes_inherit_from_ext_test_case():
    missing_bases = []
    for path in (_ROOT / "unittests" / "python").rglob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                if not any(
                    (isinstance(base, ast.Name) and base.id == "ExtTestCase")
                    or (isinstance(base, ast.Attribute) and base.attr == "ExtTestCase")
                    for base in node.bases
                ):
                    missing_bases.append(f"{path.relative_to(_ROOT)}:{node.name}")
    assert not missing_bases, f"Test classes must inherit from ExtTestCase: {missing_bases}"

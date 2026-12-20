"""
Runtime SIMD detection
======================

This example reports CPU instruction-set features for the current architecture
and, on x86, the dispatch tier reported by ``onnx-light-cpu``. The features are
reported by the operating system and do not imply that a particular kernel uses
them. The Abs curve is a NumPy illustration, not a kernel benchmark.
"""

# %%
# Setup
# -----
#
# Read the architecture-specific flags from Linux or macOS. A feature is
# reported as unknown if the platform does not provide the relevant data.
# VNNI, BF16 and the other optional features are independent of the x86
# dispatch tier. Arm has its own feature list; the Python dispatch-tier
# helper does not report an Arm level.

import platform
import subprocess
from pathlib import Path

import numpy as np

from onnx_light_cpu import SimdLevel, detect_simd_level, has_cpu_kernels

_SIMD_NAMES = {
    SimdLevel.NONE: "scalar",
    SimdLevel.SSE2: "SSE2",
    SimdLevel.AVX: "AVX",
    SimdLevel.AVX2: "AVX2",
    SimdLevel.AVX512: "AVX-512",
}

_X86_MACHINES = {"x86_64", "amd64", "x86", "i386", "i486", "i586", "i686"}
_X86_FEATURES = {
    "SSE2": ("sse2",),
    "AVX": ("avx", "avx1.0"),
    "AVX2": ("avx2",),
    "AVX-512": ("avx512f",),
    "FMA": ("fma",),
    "VNNI": ("avx_vnni", "avx512_vnni"),
    "AMX": ("amx_tile",),
    "BF16": ("avx512_bf16", "amx_bf16"),
    "SHA": ("sha_ni",),
    "CRC32C": ("sse4_2", "sse4.2"),
}
_ARM_FEATURES = {
    "NEON": ("asimd", "neon"),
    "SVE": ("sve",),
    "SVE2": ("sve2",),
    "SME": ("sme",),
    "SME2": ("sme2",),
    "BF16": ("bf16", "svebf16", "smeb16f32", "smeb16b16"),
    "SHA": ("sha1", "sha2", "sha512"),
    "CRC32": ("crc32",),
}
_MAC_ARM_KEYS = {
    "NEON": ("hw.optional.neon",),
    "SME": ("hw.optional.arm.FEAT_SME",),
    "SME2": ("hw.optional.arm.FEAT_SME2",),
    "BF16": (
        "hw.optional.arm.FEAT_BF16",
        "hw.optional.arm.SME_B16F32",
        "hw.optional.arm.FEAT_SME_B16B16",
    ),
    "SHA": ("hw.optional.arm.FEAT_SHA1", "hw.optional.arm.FEAT_SHA256"),
    "CRC32": ("hw.optional.armv8_crc32",),
}


def _fields(text):
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator:
            yield key.strip(), value.strip()


def _linux_features(cpuinfo, field, features):
    # On a heterogeneous machine only report features common to all listed CPUs.
    flags = [set(value.split()) for key, value in _fields(cpuinfo) if key == field]
    return {
        name: all(not cpu.isdisjoint(aliases) for cpu in flags) if flags else None
        for name, aliases in features.items()
    }


def _mac_features(sysctl, is_x86):
    fields = dict(_fields(sysctl))
    if is_x86:
        flags = {
            flag.lower().replace("_", "")
            for key, value in fields.items()
            if key in {"machdep.cpu.features", "machdep.cpu.leaf7_features"}
            for flag in value.split()
        }
        return {
            name: any(alias.replace("_", "") in flags for alias in aliases) if flags else None
            for name, aliases in _X86_FEATURES.items()
        }
    results = {}
    for name in _ARM_FEATURES:
        values = {fields.get(key) for key in _MAC_ARM_KEYS.get(name, ())}
        results[name] = True if "1" in values else False if values == {"0"} else None
    return results


def _cpu_features(machine, system):
    is_x86 = machine in _X86_MACHINES
    if not is_x86 and machine not in {"aarch64", "arm64"}:
        return {}
    features = _X86_FEATURES if is_x86 else _ARM_FEATURES
    try:
        if system == "Linux":
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
            return _linux_features(cpuinfo, "flags" if is_x86 else "Features", features)
        if system == "Darwin":
            subtree = "machdep.cpu" if is_x86 else "hw.optional"
            sysctl = subprocess.check_output(
                ["/usr/sbin/sysctl", subtree], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
            return _mac_features(sysctl, is_x86)
    except (OSError, subprocess.SubprocessError):
        pass
    return dict.fromkeys(features)


machine = platform.machine().lower()
features = _cpu_features(machine, platform.system())
statuses = {True: "yes", False: "no", None: "unknown"}
print(f"Processor architecture: {machine or 'unknown'}")
if not has_cpu_kernels():
    dispatch = "CPU kernels unavailable, SIMD level not detected"
elif machine in _X86_MACHINES:
    level = detect_simd_level()
    dispatch = f"onnx-light-cpu x86 dispatch: {level} ({_SIMD_NAMES[level]})"
else:
    dispatch = "No x86 dispatch tier for this architecture"
print(dispatch)

feature_lines = [f"{name}: {statuses[supported]}" for name, supported in features.items()]
for line in feature_lines:
    print(line)

# %%
# Illustrate Abs with NumPy
# -------------------------
#
# The numpy curve below is only an illustration of the ``Abs`` operation. It
# does not call any removed Python kernel binding.

import matplotlib.pyplot as plt

x = np.linspace(-5.0, 5.0, 201, dtype=np.float32)
y = np.abs(x)

fig, (ax_features, ax_abs) = plt.subplots(1, 2, figsize=(10, 4))

ax_features.set_title(f"CPU features ({machine or 'unknown'})")
ax_features.set_axis_off()
details = feature_lines or ["Feature reporting unavailable"]
ax_features.text(0, 1, "\n".join([dispatch, "", *details]), va="top")

ax_abs.plot(x, x, label="input", linestyle="--", color="#9b7ec8")
ax_abs.plot(x, y, label="numpy.abs(input)", color="#4a9eff")
ax_abs.axhline(0.0, color="black", linewidth=0.8)
ax_abs.axvline(0.0, color="black", linewidth=0.8)
ax_abs.set_title("Abs operation illustration")
ax_abs.set_xlabel("input")
ax_abs.set_ylabel("output")
ax_abs.legend()

fig.tight_layout()
fig.savefig("plot_abs_simd.png")
plt.show()

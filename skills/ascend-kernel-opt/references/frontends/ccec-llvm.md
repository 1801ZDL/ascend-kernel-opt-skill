# Frontend / Compiler Adapter: CCEC, BiSheng LLVM IR & Low-Level Intrinsics

> **Metadata**
> - **Layer**: Low-Level C++ (`ccec` / CCE Intrinsics) / LLVM IR / `.aicore_binary` Disassembly
> - **Status**: **Starter + Open Template** *(verified CANN 9.x white-box paths & tools below; LLVM pass tuning, hand-crafted CCEC schedules, and ISA-level micro-optimizations are open for specialized agents to contribute!)*
> - **Verified Stack**: CANN 9.1.0, BiSheng Compiler (`clang 15.0.5` base), `dav-3510`

---

## 1. Why Drop Down to CCEC / LLVM?

Some experienced engineers and AI agents optimize directly at the **CCEC intrinsic** or **BiSheng LLVM IR / disassembly** layer when:
- High-level AscendC wrappers introduce extra scalar address arithmetic, redundant `PIPE_V` barriers, or suboptimal UB/register allocation;
- You need direct access to **SIMT / FP8 / FP4 / SPR / atomic / vector clang builtins** exposed in BiSheng's compiler headers;
- You want to **inspect generated LLVM IR or AI Core machine code** to verify whether a loop was unrolled, vectorized, pipelined, or accidentally spilled to stack/UB.

*(Layer-1 hardware rules in [01-hardware-and-roofline.md](../01-hardware-and-roofline.md) and [03-bottleneck-diagnosis-sop.md](../03-bottleneck-diagnosis-sop.md) remain 100% identical at this layer.)*

---

## 2. Verified CANN 9.x White-Box Tools & Builtin Headers

On a CANN 9.x host (after `source $ASCEND_HOME_PATH/set_env.sh`), inspect these **verified paths**:

### A. Compiler & Binary Inspection Binaries (`$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/`)
- `ccec` — CCE C/C++ compiler driver (`--cce-aicore-only`, `--cce-aicore-lang`, `--asc-aicore-lang`, `--cce-aicore-jit`)
- `bisheng` / `bisheng-tune` — Unified Ascend compiler & tuning driver (`--npu-arch=dav-3510`)
- `cce-ld` / `ld.lld` / `llvm-link` / `llvm-ar` — Device linking & bitcode tools
- `llvm-objdump` / `llvm-objcopy` / `llvm-strip` — Inspect or extract `.aicore_binary` / ELF sections

### B. Low-Level Clang Builtin Intrinsic Headers (`$ASCEND_HOME_PATH/tools/bisheng_compiler/lib/clang/<ver>/include/`)
Verified files present on CANN 9.1.0:
- **Core AI Core & Vector Intrinsics**:
  - `__clang_cce_aicore_intrinsics.h`
  - `__clang_cce_vector_intrinsics.h`
  - `__clang_cce_vector_types.h`
  - `__clang_cce_aicore_builtin_vars.h` / `__clang_cce_aicore_functions.h`
  - `__clang_cce_types.h` / `__clang_cce_defines.h`
  - `ccelib/__ccelib_aicore.h` / `ccelib/__ccelib_ascendc.h`
- **`dav-3510` SIMT & Low-Precision Builtins**:
  - `__clang_cce_simt_dav3510_intrinsic.h`
  - `__clang_cce_simt_intrinsics.h` / `__clang_cce_simt.h`
  - `__clang_cce_simt_fp8.h` / `__clang_cce_simt_fp4.h` / `__clang_cce_simt_bf16.h` / `__clang_cce_simt_fp16.h`
  - `__clang_cce_simt_atomic.h` / `__clang_cce_simt_spr.h`

### C. Useful Inspection Commands (Start Here!)
```bash
# 1. Discover exact local paths & version
bash ../../scripts/discover_cann_sdk.sh

# 2. Inspect ELF sections of a compiled object (.aicore_binary, text, rodata)
"$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/llvm-objdump" -h kernel.o

# 3. Search low-level dav-3510 intrinsics directly in BiSheng headers
grep -rn "dav3510\|vexp\|vmad\|set_flag\|wait_flag" \
  "$ASCEND_HOME_PATH/tools/bisheng_compiler/lib/clang/"*/include/__clang_cce_*.h | head -n 40
```

---

## 3. Device IR Capture, Artifact Checks, and Open Topics

The capture and artifact checks below use BiSheng from CANN 9.3.0 on `dav-3510`. Use the original build flags and select the device job for the kernel you intend to inspect.

### 3.1 Capture Device LLVM Bitcode

Run the source build with `-v` and capture the driver log. The verified AIV job uses `-target-cpu dav-c310-vec`. Set `cpu` to the device CPU printed by your build when inspecting a different job. Here `kernel.cpp` is a compilable AscendC source file. Carry over the original `-I`, `-D`, and optimization flags for your kernel.

```bash
bin="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin"
work=$(mktemp -d)
src=kernel.cpp
cpu=dav-c310-vec
build_flags=(-O3 -std=c++17 -fPIC --npu-arch=dav-3510)
"$bin/bisheng" -v "${build_flags[@]}" -xasc -c "$src" -o "$work/source.fat.o" \
  2> "$work/driver.txt"

python3 - "$work" "$cpu" <<'PY'
from pathlib import Path
import json
import shlex
import subprocess
import sys

work, cpu = Path(sys.argv[1]), sys.argv[2]
jobs = []
for line in (work / "driver.txt").read_text().splitlines():
    if ' "-cc1" ' not in line and " -cc1 " not in line:
        continue
    cmd = shlex.split(line)
    if {"-cc1", "-fcce-is-aicore", "-emit-obj", "-target-cpu"}.issubset(cmd):
        if cmd[cmd.index("-target-cpu") + 1] == cpu:
            jobs.append(cmd)
if len(jobs) != 1:
    sys.exit("Select one device -cc1 job from driver.txt")

original = jobs[0]
(work / "device-cc1.json").write_text(json.dumps(original))
dump = original.copy()
dump[dump.index("-emit-obj")] = "-emit-llvm-bc"
dump[dump.index("-o") + 1] = str(work / "device.bc")
log_path = work / "bitcode.log"
with log_path.open("w") as log:
    result = subprocess.run(dump, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    sys.exit(f"Bitcode emission exited {result.returncode}. See {log_path}.")
PY
```

For readable LLVM IR, set `LLVM_READER_SDK` to a CANN **9.2.0-beta.2** installation. Its `llvm-link` accepted the bitcode emitted by the 9.3.0 probe. The 9.3.0 `llvm-link` rejected that input, so keep the original `device.bc` for the replay check.

```bash
"$LLVM_READER_SDK/tools/bisheng_compiler/bin/llvm-link" -S \
  "$work/device.bc" -o "$work/device.ll"
```

- *[TODO: Verified pre/post-optimization dump flags and direct assembly emission]*
- *[TODO: How to spot register/UB spills, scalarized loops, or unwanted implicit `pipe_barrier` instructions in IR/ASM]*

### 3.2 Direct CCEC Intrinsic Patterns (Bypassing AscendC Wrapper Overhead)
- *[TODO: Minimal pure-CCEC kernel skeleton (`__global__ __aicore__`) + explicit `set_flag` / `wait_flag` / `pipe_barrier`]*
- *[TODO: Direct `dav-3510` SIMT / FP8 / FP4 intrinsic usage from `__clang_cce_simt_dav3510_intrinsic.h`]*

### 3.3 LLVM Optimization Flags & Pass-Level Tuning (`-mllvm ...`, `bisheng-tune`)
- *[TODO: Verified `-mllvm` flags, alias analysis (`--cce-aicore-enable-dynamic-aa`), unrolling, and scheduling hints with measured A/B deltas]*

### 3.4 CCEC / LLVM Pitfalls & Compiler Bugs

**Verify which device image runs in each experiment.** Record the device compiler and target, the host build and runtime environment, and the image that the launcher loads. If the build embeds or packages device objects, compare the rebuilt object with the device image extracted from the deployed library or wheel. If the ELF bytes differ, inspect device `.text` and kernel metadata and check the launch ABI, including argument widths and order, kernel symbol, and grid. When an optimization depends on changed code generation, confirm the expected instruction change before interpreting the timing. For deployment from source, repeat the build check with the deployment toolchain.

#### Replay the unmodified device bitcode

Use the `work` directory from §3.1. Replay the captured device job with `-x ir`, its original `-emit-obj`, and the unchanged bitcode as input. In the verified CANN 9.3.0 AIV probe, the full source build succeeded and the bitcode replay failed in HiIPU instruction selection. Running the captured source `-cc1` directly also failed in that probe, so driver context remains a possible cause. Keep the image from the full source build as the baseline.

```bash
(
  ulimit -c 0
  python3 - "$work" <<'PY'
from pathlib import Path
import json
import subprocess
import sys

work = Path(sys.argv[1])
replay = json.loads((work / "device-cc1.json").read_text())
replay[replay.index("-x") + 1] = "ir"
replay[replay.index("-o") + 1] = str(work / "roundtrip-device.o")
replay[-1] = str(work / "device.bc")
log_path = work / "roundtrip.log"
with log_path.open("w") as log:
    result = subprocess.run(replay, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    sys.exit(f"Device replay exited {result.returncode}. See {log_path}.")
PY
)
```

If the replay succeeds, compare device objects at the same compilation stage. Then validate the linked image through the normal launcher. *[TODO: A verified successful end-to-end round trip and compiler settings for other device modes.]*

#### Extract and compare the ELF from a wheel

Set `wheel` to the deployed wheel. Create a scratch directory, then choose the extraction block that matches the wheel layout.

```bash
wheel=/path/to/package.whl
check=$(mktemp -d)
bin="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin"
```

For a standalone device ELF, set `elf_member` to its exact wheel member name.

```bash
elf_member=package/kernel.o
unzip -p "$wheel" "$elf_member" > "$check/packaged.o"
```

For an ELF embedded in a host `.so` under an exported, sized symbol in `.rodata`, set `host_member` and `symbol` to the wheel member and the symbol used by the loader. Convert the symbol's virtual address to a file offset within `.rodata`.

```bash
host_member=package/libkernel.so
symbol=kernel_image_start
unzip -p "$wheel" "$host_member" > "$check/host.so"
LC_ALL=C python3 - "$check/host.so" "$symbol" "$check/packaged.o" <<'PY'
from pathlib import Path
import re
import subprocess
import sys

library, symbol, output = sys.argv[1:]
symbols = subprocess.check_output(["nm", "-SD", "--defined-only", library], text=True)
matches = [line.split() for line in symbols.splitlines() if line.split()[-1:] == [symbol]]
if len(matches) != 1 or len(matches[0]) != 4:
    sys.exit("Expected one sized dynamic symbol for the embedded image")
value, size = (int(field, 16) for field in matches[0][:2])
sections = subprocess.check_output(["readelf", "-SW", library], text=True)
rodata = re.search(r"^\s*\[\s*\d+\]\s+\.rodata\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", sections, re.M)
if not rodata:
    sys.exit("Expected a .rodata section for this packaging layout")
address, file_offset, section_size = (int(field, 16) for field in rodata.groups())
start = value - address
if start < 0 or size <= 0 or start + size > section_size:
    sys.exit("Device image symbol lies outside .rodata")
offset = file_offset + start
image = Path(library).read_bytes()[offset:offset + size]
if len(image) != size or not image.startswith(b"\x7fELF"):
    sys.exit("The symbol does not contain a complete ELF")
Path(output).write_bytes(image)
PY
```

Rebuild with the SDK and flags that produced the packaged image. This command applies when the source build produces a host object with an `.aicore_binary` section.

```bash
src=kernel.cpp
build_flags=(-O3 -std=c++17 -fPIC --npu-arch=dav-3510)
"$bin/bisheng" "${build_flags[@]}" -xasc -c "$src" -o "$check/rebuilt.fat.o"
objcopy --dump-section ".aicore_binary=$check/rebuilt.o" "$check/rebuilt.fat.o" /dev/null
sha256sum "$check/packaged.o" "$check/rebuilt.o"
for variant in packaged rebuilt; do
    "$bin/llvm-objdump" -h -t -d "$check/$variant.o" > "$check/$variant.objdump"
done
cmp "$check/packaged.o" "$check/rebuilt.o"
```

Both extraction paths matched independently rebuilt device ELFs byte for byte in the tested CANN 9.2.0-beta.2 wheels. Device recompilation used CANN 9.3.0 and each object's original flags. A layout with compressed images or an ELF stored outside the verified member and symbol layouts needs its own extraction check.

### 3.5 Code Templates
- Place sanitized standalone CCEC / LLVM IR examples in `../../examples/ccec-llvm/` and link them here.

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

### 3.2 Direct CCEC Memory, UB & Fusion Patterns (`dav-c310-vec`)

Silicon-verified rules when authoring direct CCEC (`__global__ __aicore__`) kernels on `dav-c310-vec` (CANN 9.1–9.2):

1. **Pure-SIMD Unlocks `+93 KB` Extra Safe UB**: Dropping `__simt_vf__` when pure SIMD + DMA suffices eliminates the 1024-thread SIMT stack reserve, expanding safe UB payload from **`~152 KB` to `~245 KB`** (`+61%` tile capacity).
2. **Adjacent-Column L2 Cacheline Striping (`2.3×–2.5×` over Static Slicing)**: On wide 2D operations, schedule cores via adjacent strided striping (`g = pid; g += cores`, avoiding inner-loop `/,%`) so all 56/64 cores coalesce onto shared 128B/512B L2 cachelines rather than thrashing disjoint static blocks.
3. **Large Non-Reused 64-Bit Overwrites**: Use `__builtin_cce_stg_uncache_b64` (`L2_HINT=0`, ILP4) to avoid L2 write-allocate pollution on large write-only 64-bit stores.
4. **Tiered `__simd_vf__` FP16/BF16 Fusion & Zero-Workspace Launch**:
   - On small per-core footprints (`<= 44 KB/core` BF16), `UNPK_B16/PK_B32 + vmadd` minimizes latency; on large footprints (`>= 4 MB` BF16), switch to `128-lane NORM + asc_or`; use `vexpdif(f16)` whenever shift is exact FP16;
   - Pair `rtDevBinaryRegister(ELF_AIVEC)` with a compact 48B zero-workspace `rtKernelLaunch` struct (via a C++ runner extension) to minimize host launch overhead.

### 3.3 Build Hygiene, Cold I-Cache Layout & Verified Compiler Flags

1. **Regime-Isolated Ultra-Slim `.o` + 4 KB Page-Aligned Hot Entries**:
   - Split tiny/launch-sensitive kernels into dedicated slim `.cpp -> .o` modules (`~12–25 KB .text`) instead of monolithic objects that blow cold I-Cache; tag hot kernel entries with `__attribute__((aligned(4096)))` (secondary with `aligned(64)`).
   - Compile multi-module pure-source trees in parallel:
     ```bash
     ccec -x cce --cce-aicore-arch=dav-c310-vec --cce-aicore-only -std=c++17 -O3 -c kernel.cpp -o kernel.o
     ```
2. **Standalone `.o` Hygiene (`Machine 0x1029`, Zero `.rodata`/`.rela.text`)**:
   - Compile with `--npu-arch=dav-3510 --aicore-only -O2/-O3 -Werror -fno-jump-tables`.
   - Replace dense `switch` statements and runtime-indexed `static const` tables with `if/else`, templates, or `uint64_t` bitfield LUTs; verify empty `.rodata`/`.rela.text` via `llvm-objdump -h`.
3. **Selective Clone & Long-Branch Flags**:
   - Apply `-mllvm -cce-aicore-function-stack-size=16000 -mllvm -cce-aicore-record-overflow=false --cce-clone-function=performance` **ONLY to lean zero-loop small-shape kernels** (excluding high-register and loop kernels prevents I-Cache bloat and regressions).
   - Apply `--cce-long-scbz=true` selectively to large BiSheng kernels that require long-range branch encoding (avoid applying globally to tiny hot kernels).
4. **`--cce-no-dcache-flush` (`DCCI -> DCI`) Dual Safety & Performance Redlines**:
   - Wins on pure-Fixpipe `MIX_AIC` TUs and medium/large pure-DMA `AIV_ONLY` TUs by avoiding unnecessary tail DCache flush overhead;
   - **Performance redline**: regresses `1–3 µs` ultra-short `AIV_ONLY` TUs because BiSheng emits `DSB #0; DCI` after `copy_ubuf_to_gm_align_v2`;
   - **Correctness redline**: strictly requires **BOTH zero scalar GM writes AND zero scalar GM reads** in the TU — otherwise stale DCache hits on reused GM addresses cause silent corruption or `CrossCoreWaitFlag` deadlock.
5. **Sign-Flip `vneg`, Hot-Module Isolation Boundary & Page-0 Budget**:
   - Prefer `vneg` over `vmuls(-1.0)` on sign-flip vector chains; `vrec` is excluded by `dav-3510` intrinsic headers.
   - Isolate hot medium kernels out of multi-MB `.o` objects into minimal `aligned(1024)` / Page-0 (`< 4–7 KB`) `-fno-jump-tables` TUs to prevent ELF-offset I-Cache drift on sibling kernels, **but keep `< 3 KB` ultra-short kernels co-located** (splitting `< 3 KB` kernels adds `~0.5 µs` stub overhead).

### 3.4 CCEC / LLVM Pitfalls & Compiler Bugs

#### Silicon-Verified `dav-c310-vec` CCEC & BiSheng Traps (CANN 9.2)
1. **3 BiSheng `__simd_vf__` Compiler ICE Triggers & Safe Workarounds**:
   - **Dual loop induction vars** → keep a single induction variable `p` and derive `t = p * 2` inside the loop body;
   - **Scalar `static_cast<half>(f)` inside `__simd_vf__`** → replace with `vbr` + `vfcvt`;
   - **Dynamic float ternary argument into `vmuls`** → replace with ordered `if/else` passing literal constants.
2. **Non-32B-Aligned 2D MTE2/MTE3 Triggers `rtError=507035`**: Never issue 2D `MTE2`/`MTE3` when row byte stride is not 32B-aligned; fall back to SIMT or 1D/padded copies.
3. **Unsupported Builtins & Raw Vector Register ICEs**: On `ccec 15.0.5`, avoid raw `vlds/vsts/vcvt/vadd` register builtins under `-D__DAV_C310__` (triggers backend split ICE), and do not call `__builtin_cce_stg_cache_b16` (unsupported; use standard L2 store).
4. **Explicit `PIPE_V -> PIPE_S` Ordering**: `wait_flag(PIPE_V, PIPE_MTE3)` stalls `PIPE_MTE3` **only** — it does **NOT** block scalar `PIPE_S` from reading UB written by `PIPE_V/VF` or reissuing `MTE2` to the same UB address. Always insert explicit `set_flag(PIPE_V, PIPE_S)` + `wait_flag(PIPE_V, PIPE_S)`.
5. **Python `rt.launch` Lifetime & Stream Hygiene**: Keep all temporary input/output/workspace tensors in a `keep_alive` list across launch and fetch `torch.npu.current_stream().npu_stream` fresh on every call to prevent GC/stream-mismatch `507035` crashes.
6. **Never Mark `__simd_vf__` Callers `noinline` & Guard Cold-L2 I-Cache Size (`< 3K` Insns)**: Marking an `__aicore__` wrapper that invokes `__simd_vf__` as `__attribute__((noinline))` causes an AI Core hang. Bloating multi-dispatch `.aiv` bodies past `~4.5K` insns with unreachable template instantiations or duplicated call sites triggers Cold-L2 L1 I-Cache thrashing (`11%–30%` slowdown on untouched paths). Prefer single-cycle `vdintlv`/`vintlv` over `vselr` cross-lane shuffles in hot loops.
7. **BiSheng `VLOOPV2` Variable-Indexed `vector_*` Array Silent DCE**: Indexing a local `vector_u32` array with a loop variable inside `VLOOPV2` causes the backend to silently drop earlier iterations with zero warning — always unroll and index with compile-time literals.
8. **Host C++ Header Collision (`<acl/acl_rt.h>` vs `torch_npu` `NPUStream.h`)**: On CANN 9.2 + `torch_npu` 2.10, never include `<acl/acl_rt.h>` or `<acl/acl.h>` alongside `torch_npu/csrc/core/npu/NPUStream.h` (`acl_mdl.h` conflict); include `<runtime/rt.h>` only in custom C++ launch wrappers.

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

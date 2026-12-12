# Usage

This feature is work-in-progress, and not ready for usage.
The instructions here are for contributors, or people interested in following the latest progress.
We currently work on launching the following Rust kernel on the GPU.
To follow along, copy it to a `src/main.rs` file.

```rust
#![feature(gpu_offload)]
#![cfg_attr(target_arch = "amdgpu", feature(stdarch_amdgpu, abi_gpu_kernel))]
#![cfg_attr(target_arch = "nvptx64", feature(stdarch_nvptx, abi_gpu_kernel))]
#![cfg_attr(not(target_os = "linux"), no_std)]

use core::offload::offload_kernel;

#[cfg(not(target_os = "linux"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(target_arch = "amdgpu")]
use core::arch::amdgpu::workgroup_id_x as block_idx_x;
#[cfg(target_arch = "nvptx64")]
use core::arch::nvptx::_block_idx_x as block_idx_x;

// Kernels can be generic, like any other Rust function.
// The concrete instantiations required by the host code are collected in a
// manifest, which the device compilation then reads (see below).
#[offload_kernel]
fn kernel<T: Copy>(x: *mut [T; 256], value: T) {
    unsafe {
        let n = (*x).len();
        // For simplicity we assume that this kernel will run with one block/workgroup per item
        let i = block_idx_x() as usize;
        if i < n {
            (*x)[i] = value;
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    let mut x = [0.0f64; 256];
    core::offload::offload! {
        kernel = kernel::<f64>,
        workgroup_dim = [256, 1, 1],
        args = (&mut x as *mut [f64; 256], 2.5),
    }
    for i in 0..x.len() {
        assert_eq!(x[i], 2.5);
    }
    println!("all checks passed!");
}
```

## Compile instructions
The compilation runs three passes:
1. `--emit=offload-info` (with `-Zoffload=Host`): compile the host code, writing a manifest that lists the kernel
   instantiations (including generic ones) required by the host code.
2. `-Zoffload=Device`: compile the kernels for the GPU,
   reading the manifest so the recorded generic instantiations are codegened.
3. `-Zoffload=Host`: generate the final host code, embedding the device artifact.

<div class="warning">

The commands below target an AMD GPU.
For your GPU, change:
- `-Ctarget-cpu=gfx90a` to your GPU's target CPU (e.g. `sm_86` on NVIDIA)[^list]
- on NVIDIA, `amdgcn-amd-amdhsa` to `nvptx64-nvidia-cuda` (in `--target`) and `.elf` to `.ptx` (in the `-Zoffload=DeviceImage` path)

</div>

First we generate the manifest from the host code:
```
RUSTFLAGS="-Zunstable-options -Zoffload=Host --emit=offload-info" cargo +offload check -r
```
This pass only writes the manifest.

Now we generate the device (GPU) code, passing the manifest:
```
RUSTFLAGS="-Ctarget-cpu=gfx90a -Zunstable-options -Zoffload=Device" cargo +offload rustc -r -v --target amdgcn-amd-amdhsa -Zbuild-std=core -- -Zoffload=Device=$PWD/target/release/build/<crate>/<hash>/out/<crate_name>-<hash>.roffload
```

Next we generate the host (CPU) code.
```
RUSTFLAGS="-C lto=fat -C embed-bitcode=yes -Zunstable-options" cargo +offload rustc -r -- -Zoffload=Host -Zoffload=DeviceImage=$PWD/target/amdgcn-amd-amdhsa/release/<crate_name>.elf
```

In the final step, you can now run your binary

```
./target/release/binary-name
all checks passed!
```

These three steps will soon be wrapped into a single command,
once we had more time to test all steps.

To receive more information about the memory transfer,
you can enable info printing by adding `LIBOMPTARGET_INFO=-1` ahead of your binary call.

[^list]: https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html or https://developer.nvidia.com/cuda/gpus. Alternatively, check `rustc --print target-cpus`.

//@ time-limit: 10s
// Compiler:

// Every step uses the previous constant twice. A compiler that visits it again at every use takes
// exponentially longer to compile this, without using much more memory.

#![crate_type = "lib"]

macro_rules! repeat_8_times {
    ($step:stmt) => {
        $step $step $step $step $step $step $step $step
    };
}

// Without these attributes, an optimized build would fold the constant before the backend sees it,
// and would not compile this small public function.
#[optimize(none)]
#[inline(never)]
pub fn constant() -> u64 {
    let value = 0x1234_5678_9abc_def0;
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    repeat_8_times!(let value = value ^ (value >> 3));
    value
}

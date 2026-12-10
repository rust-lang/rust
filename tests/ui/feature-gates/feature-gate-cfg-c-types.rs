pub type Int = cfg_select! {
    target_c_int = "i16" => i16, //~ ERROR `cfg(target_c_int)` is experimental
    target_c_int = "i32" => i32, //~ ERROR `cfg(target_c_int)` is experimental
};

fn main() {}

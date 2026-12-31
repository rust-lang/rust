pub type Int = cfg_select! {
    target_c_int = "i16" => i16, //~ ERROR `cfg(target_c_int)` is experimental
    target_c_int = "i32" => i32, //~ ERROR `cfg(target_c_int)` is experimental
};

pub type Char = cfg_select! {
    target_c_char = "i8" => i8, //~ ERROR `cfg(target_c_char)` is experimental
    target_c_char = "u8" => u8, //~ ERROR `cfg(target_c_char)` is experimental
};

pub type Short = cfg_select! {
    target_c_short = "i16" => i16, //~ ERROR `cfg(target_c_short)` is experimental
};

pub type Long = cfg_select! {
    target_c_long = "i32" => i32, //~ ERROR `cfg(target_c_long)` is experimental
    target_c_long = "i64" => i64, //~ ERROR `cfg(target_c_long)` is experimental
};

pub type LongLong = cfg_select! {
    target_c_longlong = "i64" => i64, //~ ERROR `cfg(target_c_longlong)` is experimental
};

pub type Float = cfg_select! {
    target_c_float = "f32" => f32, //~ ERROR `cfg(target_c_float)` is experimental
};

pub type Double = cfg_select! {
    target_c_double = "f32" => f32, //~ ERROR `cfg(target_c_double)` is experimental
    target_c_double = "f64" => f64, //~ ERROR `cfg(target_c_double)` is experimental
};

pub type LongDouble = cfg_select! {
    target_c_longdouble = "f32" => f32, //~ ERROR `cfg(target_c_longdouble)` is experimental
    target_c_longdouble = "f64" => f64, //~ ERROR `cfg(target_c_longdouble)` is experimental
    _ => (),
};

fn main() {}

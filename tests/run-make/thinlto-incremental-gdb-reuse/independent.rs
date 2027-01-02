pub mod a {
    #[unsafe(export_name = "thinlto_incremental_gdb_reuse_fn_value_mod_a")]
    pub fn value() -> u32 {
        if cfg!(change_a) { 3 } else { 1 }
    }
}

pub mod b {
    #[unsafe(export_name = "thinlto_incremental_gdb_reuse_fn_value_mod_b")]
    pub fn value() -> u32 {
        if cfg!(change_b) { 4 } else { 2 }
    }
}

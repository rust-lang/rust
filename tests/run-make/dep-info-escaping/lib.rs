#![crate_type = "rlib"]
#![debugger_visualizer(natvis_file = "my visualizer.natvis")]

#[path = "a #module.rs"]
mod module;

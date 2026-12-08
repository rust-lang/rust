//@ only-linux
//@ revisions: RELATIVE ABSOLUTE
//@[RELATIVE] compile-flags: -Cdebuginfo=2 -Csplit-debuginfo=unpacked -Zsplit-dwarf-out-dir=relative/dwo/dir --remap-path-prefix=relative/=
//@[ABSOLUTE] compile-flags: -Cdebuginfo=2 -Csplit-debuginfo=unpacked -Zsplit-dwarf-out-dir=/abs/dwo/dir --remap-path-prefix=/abs/=/remapped/

#![crate_type = "lib"]

pub fn f() -> i32 {
    42
}

// Relative split-DWARF paths must not be stripped by `--remap-path-prefix`, matching Clang's
// `-fdebug-prefix-map` / `-ffile-prefix-map` behavior with `-gsplit-dwarf`, while absolute
// split-DWARF paths are still remapped.
// RELATIVE: !DICompileUnit({{.*}}splitDebugFilename: "relative/dwo/dir/{{[^"]*}}.rcgu.dwo"
// ABSOLUTE: !DICompileUnit({{.*}}splitDebugFilename: "/remapped/dwo/dir/{{[^"]*}}.rcgu.dwo"

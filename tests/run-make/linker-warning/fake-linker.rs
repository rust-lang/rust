fn main() {
    for arg in std::env::args() {
        match &*arg {
            "run_make_info" => println!("foo"),
            "run_make_warn" => eprintln!("warning: bar"),
            "eh_frame" => eprintln!(
                "ld: warning: __eh_frame section too large (max 16MB) to encode dwarf unwind \
                 offsets in compact unwind table, performance of \
                 exception handling might be affected"
            ),
            "run_make_error" => {
                eprintln!("error: baz");
                std::process::exit(1);
            }
            _ => (),
        }
    }
}

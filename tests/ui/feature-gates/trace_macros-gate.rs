// Test that the trace_macros feature gate is on.

fn main() {
    trace_macros!(); //~ ERROR: E0658
                     //~| ERROR: trace_macros! accepts only `true` or `false`
    trace_macros!(true); //~ ERROR: E0658
    trace_macros!(false); //~ ERROR: E0658

    macro_rules! expando {
        ($x: ident) => { trace_macros!($x) } //~ ERROR: E0658
    }

    expando!(true);
}

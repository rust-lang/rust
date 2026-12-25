// Test that the trace_macros feature gate is on.

fn main() {
    trace_macros!(); //~ ERROR: use of unstable library feature
                     //~| ERROR: trace_macros! accepts only `true` or `false`
    trace_macros!(true); //~ ERROR: use of unstable library feature
    trace_macros!(false); //~ ERROR: use of unstable library feature

    macro_rules! expando {
        ($x: ident) => { trace_macros!($x) } //~ ERROR: use of unstable library feature
    }

    expando!(true);
}

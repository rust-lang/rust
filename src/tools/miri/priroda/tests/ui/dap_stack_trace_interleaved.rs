//@ compile-flags: --dap
// Hidden std frames leave gaps in IDs without hiding the user caller or exposing its locals.
fn main() {
    let mut values = vec![3, 1, 2];
    values.sort_by(|a, b| {
        let ordering = a.cmp(b);
        ordering
    });
    let _ = values;
}

// Shows `bt` keeps user frames that std frames sit between.
// Keep the breakpoint line in the `.stdin` file in sync with this file.
fn main() {
    let mut values = vec![3, 1, 2];
    values.sort_by(|a, b| {
        let ordering = a.cmp(b);
        ordering
    });
    let _ = values;
}

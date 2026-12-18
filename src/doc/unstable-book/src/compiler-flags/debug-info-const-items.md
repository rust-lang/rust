# `debug-info-const-items`

---

This option causes [constant items](https://doc.rust-lang.org/reference/items/constant-items.html)
to be emitted in debug info as globals, so they may be used in debuggers. This
is off by default as it may slow down compilation time and increase binary size.

#[doc(attribute = "must_use")]
//
/// Warn when a value is ignored.
///
/// The `must_use` attribute applies to values where simply creating or returning them is
/// often not enough. If a value marked with `#[must_use]` is produced and then ignored, the
/// compiler warns through the [`unused_must_use`] lint.
///
/// This is most common on types that represent an important state or outcome. For example,
/// [`Result`] is marked `#[must_use]` because ignoring an error value can hide a failed operation.
/// In the following example, the returned [`Result`] is the only sign that writing the message
/// might have failed:
///
/// ```
/// # #![allow(unused_must_use)]
/// fn write_message() -> std::io::Result<()> {
///     // Write the message...
///     Ok(())
/// }
///
/// write_message();
/// ```
///
/// Ignoring that [`Result`] triggers this warning:
///
/// ```text
/// warning: unused `Result` that must be used
///   = note: this `Result` may be an `Err` variant, which should be handled
///   = note: `#[warn(unused_must_use)]` (part of `#[warn(unused)]`) on by default
/// help: use `let _ = ...` to ignore the resulting value
/// ```
///
/// Future values are also `#[must_use]`: creating a future does not run it, so ignoring one often
/// means the intended asynchronous work never happens.
///
/// You can also place `#[must_use]` on a function, method, or trait declaration. On a function or
/// method, the warning is tied to ignoring that call's return value:
///
/// ```
/// # #![allow(unused_must_use)]
/// #[must_use]
/// fn make_token() -> String {
///     String::from("token")
/// }
///
/// // Ignoring this call's return value triggers `unused_must_use`.
/// make_token();
/// ```
///
/// On a trait, the warning applies when a function returns an opaque type (`impl Trait`) or trait
/// object (`dyn Trait`) whose bounds include that trait. This is how futures warn if you create one
/// but never poll or await it, since an `async fn` returns an opaque type implementing [`Future`].
///
/// The attribute can include a message explaining what the caller should do with the value:
///
/// ```
/// # #![allow(dead_code)]
/// #[must_use = "call `.finish()` to complete the operation"]
/// fn start_operation() -> Operation {
///     Operation
/// }
///
/// struct Operation;
/// ```
///
/// If intentionally ignoring the value is correct, bind it to `_` or call [`drop`]:
///
/// ```
/// # #[must_use]
/// # fn make_token() -> String {
/// #     String::from("token")
/// # }
/// let _ = make_token();
/// drop(make_token());
/// ```
///
/// The attribute is a warning tool, not a type-system rule. Code can still explicitly discard a
/// `#[must_use]` value, and the compiler does not require callers to inspect or otherwise act on
/// the value.
///
/// For more information, see the Reference on [the `must_use` attribute].
///
/// [`unused_must_use`]: ../rustc/lints/listing/warn-by-default.html#unused-must-use
/// [the `must_use` attribute]: ../reference/attributes/diagnostics.html#the-must_use-attribute
const _: () = ();

#[doc(attribute = "allow")]
//
/// The `allow` attribute suppresses lint diagnostics that would otherwise produce
/// warnings or errors. It can be used on any lint or lint group (except those
/// set to [`forbid`]).
///
/// ```
/// #[allow(dead_code)]
/// fn unused_function() {
///     // ...
/// }
///
/// fn main() {
///   // `unused_function` does not generate a compiler warning.
/// }
/// ```
///
/// Without `#[allow(dead_code)]`, the example above would emit:
///
/// ```text
/// warning: function `unused_function` is never used
///  --> main.rs:1:4
///   |
/// 1 | fn unused_function() {
///   |    ^^^^^^^^^^^^^^^
///   |
///   = note: `#[warn(dead_code)]` (part of `#[warn(unused)]`) on by default
///
///   warning: 1 warning emitted
/// ```
///
/// Multiple lints can be set to `allow` at once with commas:
///
/// ```
/// #[allow(unused_variables, unused_mut)]
/// fn main() {
///     let mut x: u32 = 42;
/// }
/// ```
///
/// This is mostly used to prevent lint warnings or errors while still under development.
///
/// It cannot override a lint that has been set to [`forbid`].
///
/// It's also important to consider that overusing `allow` could make code harder to maintain
/// and possibly hide issues. To mitigate this issue, using the `expect` attribute is preferred.
///
/// `allow` can be overridden by [`warn`], [`deny`], and [`forbid`].
///
/// The lint checks supported by rustc can be found via `rustc -W help`,
/// along with their default settings and are documented in [the `rustc` book].
///
/// [the `rustc` book]: ../rustc/lints/listing/index.html
///
/// For more information, see the Reference on [the `allow` attribute].
///
/// [the `allow` attribute]: ../reference/attributes/diagnostics.html#lint-check-attributes
/// [`forbid`]: ./attribute.forbid.html
/// [`warn`]: ./attribute.warn.html
/// [`deny`]: ./attribute.deny.html
const _: () = ();

#[doc(attribute = "cfg")]
//
/// Used for conditional compilation.
///
/// The `cfg` attribute allows compiling an item under specific conditions, otherwise it
/// will be ignored.
///
/// ```
/// // Only compiles this function for Linux.
/// #[cfg(target_os = "linux")]
/// fn platform_specific() {
///     println!("Running on Linux");
/// }
///
/// // Only compiles this function if not for Linux.
/// #[cfg(not(target_os = "linux"))]
/// fn platform_specific() {
///     println!("Running on something else");
/// }
/// ```
///
/// Depending on the platform you're targeting, only one of these two functions will be considered
/// during the compilation.
///
/// Conditions can also be combined with `all(...)`, `any(...)`, and `not(...)`:
///
/// * `all`: True if all given predicates are true.
/// * `any`: True if at least one of the given predicates is true.
/// * `not`: True if the predicate is false and false if the predicate is true.
///
/// ```
/// #[cfg(all(unix, target_pointer_width = "64"))]
/// fn unix_64bit() {
///     // ...
/// }
/// ```
///
/// If you want to use this mechanism in an [`if`] condition in your code, you
/// can use the [`cfg!`] macro. To conditionally apply an attribute,
/// see [`cfg_attr`].
///
/// For more information, see the Reference on [the `cfg` attribute].
///
/// [`cfg_attr`]: ./attribute.cfg_attr.html
/// [the `cfg` attribute]: ../reference/conditional-compilation.html#the-cfg-attribute
/// [`if`]: ./keyword.if.html
const _: () = ();

#[doc(attribute = "crate_name")]
//
/// Specifies the name of the crate.
///
/// Written as an inner attribute at the top of the crate root, `crate_name` is used
/// to specify the name of a crate.
///
/// ```
/// #![crate_name = "my_crate"]
/// ```
///
/// The crate name must not be empty, and must only contain [Unicode alphanumeric] or
/// `_` (U+005F) characters.
///
/// Note that the specified name must match the name given by the `--crate-name` flag.
///
/// ```text
/// error: `--crate-name` and `#[crate_name]` are required to match, but `cli_name` != `attr_name`
///  --> main.rs:1:17
///   |
/// 1 | #![crate_name = "attr_name"]
///   |                 ^^^^^^^^^^^
/// ```
///
/// In a Cargo project the crate name is always passed as `--crate-name`, derived from the target
/// name (`[lib] name` or `[[bin]] name` if set, otherwise `[package] name` for libraries and the
/// primary binary, or the source file name for other binaries). The `crate_name` attribute is
/// therefore redundant here: it adds nothing, and if it is present it must match Cargo's name,
/// otherwise `rustc` reports an error.
///
/// For more information, see the Reference on [the `crate_name` attribute].
///
/// [Unicode alphanumeric]: ../std/primitive.char.html#method.is_alphanumeric
/// [the `crate_name` attribute]: ../reference/crates-and-source-files.html#the-crate_name-attribute
const _: () = ();

#[doc(attribute = "crate_type")]
//
/// Specifies the type of a crate.
///
/// Written as an inner attribute at the top of the crate root, `crate_type` is used
/// to specify the type of a crate.
///
/// ```
/// #![crate_type = "lib"]
/// ```
///
/// The specified crate type must be a known crate type (for the list of valid crate types, see [Linkage]),
/// otherwise `rustc` reports an error:
///
/// ```text
/// error: invalid `crate_type` value
///  --> typo.rs:1:17
///   |
/// 1 | #![crate_type = "dyllib"]
///   |                 ^^^^^^^^ help: did you mean: `"dylib"`
///   |
///   = note: `#[deny(unknown_crate_types)]` on by default
/// ```
///
/// In one session of compilation, the compiler can generate multiple artifacts through the use of
/// either command line flags or the `crate_type` attribute. Note that the output artifacts are stackable in
/// the sense that if multiple are specified, then the compiler will produce each form of output without
/// having to recompile.
///
/// For example, if a crate has the following `crate_type` attributes:
///
/// ```
/// #![crate_type = "staticlib"]
/// #![crate_type = "dylib"]
/// ```
///
/// Then the compiler will build both a static library and a dynamic library.
///
/// If the flag `--test` is passed, the `crate_type` attributes will be ignored, and the crate will be built
/// as a test harness.
///
/// For `[lib]`/`[[bin]]` targets Cargo passes `--crate-type` derived from the target (`[lib] crate-type`, `[[bin]]`);
/// test/bench targets are compiled with `--test`. In all these cases the attribute is ignored.
///
/// Note that the `bin` type and `proc-macro` type cannot be mixed with any other crate type,
/// otherwise `rustc` reports an error:
///
/// ```text
/// error: cannot mix `bin` crate type with others
/// ```
///
/// ```text
/// error: cannot mix `proc-macro` crate type with others
/// ```
///
/// In general, crate type `bin` and crate type `lib` should be sufficient for all compilation needs, and
/// the other options are just available if more fine-grained control is desired over the output format of
/// a crate.
///
/// For more information, see the Reference on [Linkage].
///
/// [Linkage]: ../reference/linkage.html
const _: () = ();

#[doc(attribute = "deny")]
//
/// Emits an error, preventing the compilation from finishing, when a lint check has failed.
/// This is useful for enforcing rules or preventing certain patterns:
///
/// ```compile_fail
/// #[deny(unused)]
/// fn foo() {
///     let x = 42; // Emits an error because x is unused.
/// }
/// ```
///
/// `deny` can be overridden by [`allow`], [`warn`], and [`forbid`]:
///
/// ```
/// #![deny(unused)]
///
/// #[allow(unused)] // We override the `deny` for this function.
/// fn foo() {
///     let x = 42; // No lint emitted even though `x` is unused.
/// }
/// ```
///
/// Multiple lints can also be set to `deny` at once:
///
/// ```compile_fail
/// #![deny(unused_imports, unused_variables)]
/// use std::collections::*;
///
/// fn main() {
///     let mut x = 10;
/// }
/// ```
///
/// The lint checks supported by rustc can be found via `rustc -W help`,
/// along with their default settings and are documented in [the `rustc` book].
///
/// [the `rustc` book]: ../rustc/lints/listing/index.html
///
/// For more information, see the Reference on [the `deny` attribute].
///
/// [the `deny` attribute]: ../reference/attributes/diagnostics.html#lint-check-attributes
/// [`forbid`]: ./attribute.forbid.html
/// [`allow`]: ./attribute.allow.html
/// [`warn`]: ./attribute.warn.html
/// [`deny`]: ./attribute.deny.html
const _: () = ();

#[doc(attribute = "forbid")]
//
/// Emits an error, preventing the compilation from finishing, when a lint check has failed.
///
/// A lint set to `forbid` cannot be overridden by [`allow`] or [`warn`].
/// Attempting either will result in a compilation error. Writing `#[deny(...)]` on the same lint inside a
/// `forbid` scope is permitted, but has no effect; the lint remains at the `forbid` level.
///
/// This is useful for enforcing strict policies that should not be relaxed
/// anywhere in the codebase. Example:
///
/// ```
/// #![forbid(unsafe_code)]
///
/// // This would cause a compilation error if uncommented:
/// // #[allow(unsafe_code)] // error: cannot override `forbid`
/// ```
///
/// Multiple lints can be set to `forbid` at once:
///
/// ```
/// #![forbid(unsafe_code, unused)]
/// ```
///
/// The lint checks supported by rustc can be found via `rustc -W help`,
/// along with their default settings and are documented in [the `rustc` book].
///
/// [the `rustc` book]: ../rustc/lints/listing/index.html
///
/// For more information, see the Reference on [the `forbid` attribute].
///
/// [the `forbid` attribute]: ../reference/attributes/diagnostics.html#lint-check-attributes
/// [`allow`]: ./attribute.allow.html
/// [`warn`]: ./attribute.warn.html
const _: () = ();

#[doc(attribute = "deprecated")]
//
/// Emits a warning during compilation when an item with this attribute is used.
/// `since` and `note` are optional fields giving more detail about why the item is deprecated.
///
/// * `since`: the version since when the item is deprecated.
/// * `note`: the reason why an item is deprecated.
///
/// Example:
///
/// ```
/// #[deprecated(since = "1.0.0", note = "Use bar instead")]
/// struct Foo;
/// struct Bar;
/// ```
///
/// The `deprecated` attribute helps developers transition away from old code by providing warnings
/// when deprecated items are used. Note that during `Cargo` builds, warnings on dependencies get
/// silenced by default, so you may not see a deprecation warning unless you build that dependency
/// directly.
///
/// For more information, see the Reference on [the `deprecated` attribute].
///
/// [the `deprecated` attribute]: ../reference/attributes/diagnostics.html#the-deprecated-attribute
const _: () = ();

#[doc(attribute = "warn")]
//
/// Emits a warning during compilation when a lint check failed.
///
/// Unlike [`deny`] or [`forbid`], `warn` does not produce a hard error: the compilation
/// continues, but the compiler emits a warning message. `warn` can be overridden by [`allow`],
/// [`deny`], and [`forbid`].
///
/// Example:
///
/// ```compile_fail
/// #![allow(unused)]
///
/// #[warn(unused)] // We override the allowed `unused` lint.
/// fn foo() {
///     // This lint warns by default even without #[warn(unused)] being explicitly set
///     let x = 42; // warning: unused variable `x`
/// }
/// ```
///
///
/// Many lints, including `unused`, are already set to `warn` by default so this attribute is
/// mainly useful for lints that are normally [`allow`] by default.
///
/// Multiple lints can be set to `warn` at once:
///
/// ```compile_fail
/// #[warn(unused_mut, unused_variables)]
/// fn main() {
///     let mut x = 42;
/// }
/// ```
///
/// The lint checks supported by rustc can be found via `rustc -W help`,
/// along with their default settings and are documented in [the `rustc` book].
///
/// [the `rustc` book]: ../rustc/lints/listing/index.html
///
/// For more information, see the Reference on [the `warn` attribute].
///
/// [the `warn` attribute]: ../reference/attributes/diagnostics.html#lint-check-attributes
/// [`allow`]: ./attribute.allow.html
/// [`deny`]: ./attribute.deny.html
/// [`forbid`]: ./attribute.forbid.html
const _: () = ();

#[doc(attribute = "no_std")]
//
/// Prevents automatically linking the standard library.
///
/// Written as an inner attribute at the top of the crate root, the `no_std` attribute stops
/// the compiler from linking [`std`] into the crate, and only links [`core`].
///
/// The attribute also swaps which prelude gets inserted, with the [`core`] prelude replacing
/// the [`std`] prelude. Items like [`Option`], [`Result`], and the primitive types remain
/// available from [`core`] without any imports needed:
///
/// ```rust,ignore (no_std)
/// #![no_std]
///
/// fn halve(x: u32) -> Option<u32> {
///     if x % 2 == 0 { Some(x / 2) } else { None }
/// }
/// ```
///
/// Anything that requires heap memory allocations is not part of [`core`]. Linking the [`alloc`]
/// crate explicitly can be used to include these types:
///
/// ```rust,ignore (no_std + needs a global allocator to link)
/// #![no_std]
///
/// extern crate alloc;
///
/// use alloc::vec::Vec;
/// ```
///
/// A `no_std` binary also removes the startup routine and default panic handler `std`
/// normally provides. It must define its own `#[panic_handler]`, and typically its own
/// entry point by additionally using `#![no_main]`:
///
/// ```rust,ignore (no_std + needs more than no_main alone to link)
/// #![no_std]
/// #![no_main]
///
/// use core::panic::PanicInfo;
///
/// #[panic_handler]
/// fn on_panic(_info: &PanicInfo) -> ! {
///     loop {}
/// }
/// ```
///
/// For more information, see the Reference on [the `no_std` attribute].
///
/// [`std`]: ../std/index.html
/// [`core`]: ../core/index.html
/// [`alloc`]: ../alloc/index.html
/// [`Option`]: option::Option
/// [`Result`]: result::Result
/// [the `no_std` attribute]: ../reference/names/preludes.html#the-no_std-attribute
const _: () = ();

#[doc(attribute = "no_main")]
/// Prevents emitting the `main` entrypoint symbol.
///
/// Written as an inner attribute at the top of the crate root, the `no_main` attribute prevents
/// the compiler from generating the program's standard Rust entrypoint, leaving that up to you.
/// This is useful when some other object being linked into the program defines the entrypoint,
/// or when you want to define the platform's `main` symbol yourself.
///
/// If you define an entry point symbol that is suitable for your target, it must also be exported
/// under an unmangled name using the [`no_mangle` attribute]:
///
/// ```no_run
/// #![no_main]
///
/// use std::ffi::{c_char, c_int};
///
/// #[unsafe(no_mangle)]
/// pub extern "C" fn main(_argc: c_int, _argv: *const *const c_char) -> c_int {
///     println!("Hello world!");
///     0
/// }
/// ```
///
/// Unlike `no_std`, the `no_main` attribute does not prevent the compiler from generating
/// the startup routine or linking the standard library provided by the operating system's executable [ABI].
///
/// [ABI]: https://en.wikipedia.org/wiki/Application_binary_interface
/// [`no_mangle` attribute]: ../reference/abi.html#the-no_mangle-attribute
const _: () = ();

#[doc(attribute = "repr")]
/// Specifies the [representation] of a type.
///
/// Written as an outer attribute on a `struct`, `enum` or `union`, `repr` controls how the
/// type is laid out in memory. This is needed when passing types across an [FFI] boundary
/// or whenever you rely on a specific layout.
///
/// The available representations are:
///
/// * [`Rust`] (the default): the layout is unspecified and may change between compilations.
/// * [`C`]: the layout follows the rules of the C language for the target platform.
/// * The [primitive representations] (`u8`, `i32`, `usize`, ...): set the discriminant
///   type of an enum.
/// * [`transparent`]: the type has the same layout and ABI as its only non-zero-sized field.
///
/// The `align(N)` and `packed(N)` modifiers raise or lower the alignment of a type, respectively.
/// `N` must be a power of two no greater than 2<sup>29</sup>. The two modifiers cannot be
/// applied to the same type, and references to fields of a `packed` type cannot be created,
/// since they may be unaligned.
///
/// # Examples
///
/// ```
/// #[repr(C, align(16))]
/// struct Foo {
///     first: u32,
///     second: u32,
///     third: u32,
/// }
///
/// assert_eq!(align_of::<Foo>(), 16);
/// // 12 bytes of fields, rounded up to a multiple of the alignment.
/// assert_eq!(size_of::<Foo>(), 16);
/// ```
///
/// ```
/// #[repr(C, packed(2))]
/// struct Foo {
///     first: u32,
///     second: u32,
///     third: u32,
/// }
///
/// assert_eq!(align_of::<Foo>(), 2);
/// assert_eq!(size_of::<Foo>(), 12);
/// ```
///
/// ```
/// #[repr(C)]
/// struct Foo<T> {
///     item: T,
/// }
/// ```
///
/// `Foo` is laid out according to the C rules and is guaranteed to be 16-byte aligned.
///
/// The representation is a property of the type definition, so it does
/// parameters: below, `Foo<u8>` and `Foo<u64>` both use the `C` representation. Their actual
/// layouts still differ, because they depend on `T`.
///
/// [representation]: ../reference/type-layout.html#representations
/// [`Rust`]: ../reference/type-layout.html#the-rust-representation
/// [`C`]: ../reference/type-layout.html#the-c-representation
/// [primitive representations]: ../reference/type-layout.html#primitive-representations
/// [`transparent`]: ../reference/type-layout.html#the-transparent-representation
/// [FFI]: https://en.wikipedia.org/wiki/Foreign_function_interface
const _: () = ();

#[doc(attribute = "inline")]
//
/// Suggest that the compiler inline a function at its call sites.
///
/// Inlining replaces a call with a copy of the called function's body, which can remove the
/// overhead of the call. The `inline` attribute is only a hint: the compiler may ignore it, and
/// it already inlines functions on its own when that looks worthwhile. Poor choices about what to
/// inline can make a program larger or slower.
///
/// Where it does matter is inlining across crate boundaries. A non-generic function is not
/// normally inlined into another crate, since the calling crate compiles against only its
/// signature. Marking it `#[inline]` makes the body available to other crates so they can inline
/// it too:
///
/// ```rust
/// # #![allow(dead_code)]
/// #[inline]
/// pub fn square(x: i32) -> i32 {
///     x * x
/// }
/// ```
///
/// Generic functions do not need this. They are instantiated in each crate that uses them, so
/// their bodies are already available to inline.
///
/// The attribute applies to functions and has three forms:
///
/// - `#[inline]` suggests inlining the function.
/// - `#[inline(always)]` suggests inlining it at every call site.
/// - `#[inline(never)]` suggests never inlining it.
///
/// You should almost never need `#[inline(always)]`: prefer to let the compiler decide unless
/// profiling shows a small, hot function that benefits from it. `#[inline(never)]` is useful to
/// keep a rarely used path, such as a function that only reports an error, out of its caller.
///
/// For more information, see the Reference on [the `inline` attribute].
///
/// [the `inline` attribute]: ../reference/attributes/codegen.html#the-inline-attribute
const _: () = ();

#[doc(attribute = "cold")]
//
/// Hint to the compiler that a function is unlikely to be called.
///
/// Marking a function `#[cold]` tells the compiler that calls to it are rare, so it can
/// optimize for the common case where the function is not called. It is only a hint: the
/// compiler may ignore it, and it does not change the function's behavior.
///
/// It is typically used on functions that handle uncommon cases, such as error or panic paths:
///
/// ```rust
/// # #![allow(dead_code)]
/// fn check(value: i32) {
///     if value < 0 {
///         report_error("value must be non-negative");
///     }
///     // ... the common case continues here ...
/// }
///
/// #[cold]
/// fn report_error(message: &str) {
///     eprintln!("error: {message}");
/// }
/// ```
///
/// For more information, see the Reference on [the `cold` attribute].
///
/// [the `cold` attribute]: ../reference/attributes/codegen.html#the-cold-attribute
const _: () = ();

#[doc(attribute = "track_caller")]
//
/// Make a function report the location of its caller instead of its own.
///
/// When a function panics, the panic message normally points at the line inside that function
/// where the panic happened. `#[track_caller]` changes that: it lets the function see the
/// [`Location`] it was called from, so the panic (and any direct use of [`Location::caller`])
/// points at the call site instead. The standard library uses this on methods like
/// [`Option::unwrap`], so a failed `unwrap` blames the line that called it rather than a line
/// inside the standard library.
///
/// ```rust,should_panic
/// #[track_caller]
/// fn assert_even(n: i32) {
///     assert!(n % 2 == 0, "{n} is not even");
/// }
///
/// // The panic blames this line, not the `assert!` inside `assert_even`.
/// assert_even(3);
/// ```
///
/// The attribute applies to functions with the default `"Rust"` ABI, other than `fn main`.
///
/// For more information, see the Reference on [the `track_caller` attribute].
///
/// [`Location`]: panic::Location
/// [`Location::caller`]: panic::Location::caller
/// [`Option::unwrap`]: Option::unwrap
/// [the `track_caller` attribute]: ../reference/attributes/codegen.html#the-track_caller-attribute
const _: () = ();

#[doc(attribute = "proc_macro")]
//
/// Defines a function-like procedural macro.
///
/// Applied to a `pub` function at the root of a proc-macro crate, `proc_macro` makes that function usable as a macro invoked as
/// `foo!(...)` in other crates. The function receives the tokens written inside the invocation as a [`TokenStream`] and returns
/// the [`TokenStream`] that replaces the invocation:
///
/// ```rust, ignore (requires depending on the proc-macro crate)
/// # extern crate proc_macro;
/// use proc_macro::TokenStream;
///
/// #[proc_macro]
/// pub fn foo(input: TokenStream) -> TokenStream {
///    "fn answer() -> u32 { 67 }".parse().unwrap()
/// }
/// ```
///
/// The macro can only be invoked from other crates, not from the crate where it is defined:
///
/// ```rust,ignore (requires depending on the proc-macro crate)
/// use my_macro_crate::foo;
///
/// // Expands to `fn answer() -> u32 { 67 }`.
/// foo!();
///
/// fn main() {
///    println!("{}", answer()); // Prints 67
/// }
/// ```
///
/// The attribute is only usable with crates of the `proc-macro` crate type, which is set in the crate's `Cargo.toml`
/// with `proc-macro = true` in the `[lib]` section. Using it anywhere else is a compilation error:
///
/// ```text
///error: the `#[proc_macro]` attribute is only usable with crates of the `proc-macro` crate type
/// --> src/lib.rs:4:1
///  |
/// 4| #[proc_macro]
///  | ^^^^^^^^^^^^
/// ```
///
/// For more information, see the Reference on [function-like procedural macros] and the [`proc_macro`] crate documentation.
///
/// [`TokenStream`]: ../proc_macro/struct.TokenStream.html
/// [function-like procedural macros]: ../reference/procedural-macros.html#the-proc_macro-attribute
/// [`proc_macro`]: ../proc_macro/index.html
const _: () = ();

#[doc(attribute = "link_section")]
//
/// Places a function or static in a specific object-file section.
///
/// The `link_section` attribute specifies the section of the generated object file where a
/// function or static is placed. Section names and their meaning are target-specific.
///
/// ```rust,no_run
/// # #[cfg(target_os = "linux")] {
/// #[unsafe(link_section = ".example_section")]
/// pub static VALUE: u32 = 42;
/// # }
/// ```
///
/// Incorrectly placing code or data in a section can violate requirements imposed by the target,
/// linker, or runtime. For example, placing mutable data in a read-only section may result in
/// undefined behavior. For this reason, `link_section` is an unsafe attribute.
///
/// Starting with the 2024 edition, the attribute must be written using the `unsafe(...)` syntax.
/// Earlier editions also permit `#[link_section = "..."]`.
///
/// For more information, see the Reference on [the `link_section` attribute].
///
/// [the `link_section` attribute]: ../reference/abi.html#the-link_section-attribute
const _: () = ();

#[doc(attribute = "non_exhaustive")]
//
/// Indicates that a type might have more fields or variants added in the future.
///
/// Placing `#[non_exhaustive]` on a struct or enum tells code in other crates not to assume
/// the definition is complete. This lets a library add new fields or variants without breaking
/// existing code.
///
/// On an enum, code outside the defining crate must include a wildcard arm when matching:
///
/// ```rust,ignore (cross-crate effect only)
/// // in crate `errors`:
/// #[non_exhaustive]
/// pub enum ConnectionError {
///     Refused,
///     Timeout,
/// }
///
/// // in another crate:
/// use errors::ConnectionError;
///
/// match error {
///     ConnectionError::Refused => println!("connection refused"),
///     ConnectionError::Timeout => println!("timed out"),
///     _ => println!("other error"), // required because of #[non_exhaustive]
/// }
/// ```
///
/// On a struct, code outside the defining crate cannot construct instances using struct literal
/// syntax:
///
/// ```rust,ignore (cross-crate effect only)
/// // in crate `config`:
/// #[non_exhaustive]
/// pub struct Config {
///     pub width: u32,
///     pub height: u32,
/// }
///
/// // in another crate:
/// use config::Config;
///
/// let c = Config { width: 800, height: 600 }; // ERROR: cannot construct
/// ```
///
/// Inside the defining crate, exhaustive matching and direct construction are still allowed.
///
/// For more information, see the Reference on [the `non_exhaustive` attribute].
///
/// [the `non_exhaustive` attribute]: ../reference/attributes/type_system.html#the-non_exhaustive-attribute
const _: () = ();

#[doc(attribute = "automatically_derived")]
//
/// The `automatically_derived` attribute is used to indicate that an `impl` block is automatically
/// generated by a [derive macro]. It has no direct effect, but it may be used by tools and
/// diagnostic lints, such as [Clippy], to detect these automatically generated implementations.
///
/// Example:
///
/// ```rust
/// // Given #[derive(Clone)] on struct Example, the derive macro may produce:
/// #[automatically_derived]
/// impl ::core::clone::Clone for Example {
///     fn clone(&self) -> Self { Example }
/// }
/// # struct Example;
/// ```
///
/// The attribute may only be applied to an `impl` block.
///
/// Because code generated by a macro becomes part of the source code representation of the crate
/// that calls the macro, diagnostic lints for the expanded macro will be emitted in the caller's
/// workspace (whereas warnings generated while building dependencies not in the local workspace
/// are suppressed by Cargo). This may be undesirable, so the author of the macro can use the
/// `automatically_derived` attribute to hint to tools that the generated code is not written by the
/// caller (and that tools should not render warnings for it).
///
/// For example, this `impl` block lacks `#[automatically_derived]`:
///
/// ```rust
/// // Suppose this impl block is the output of a derive macro
/// impl ::core::cmp::PartialEq for Example {
///     fn eq(&self, other: &Self) -> bool { true }
///     fn ne(&self, other: &Self) -> bool { !(self == other) }
/// }
/// # struct Example;
/// ```
///
/// In the example above, Clippy will emit the following warning:
///
/// ```text
/// warning: re-implementing `PartialEq::ne` is unnecessary
///  --> src/lib.rs:7:9
///   |
/// 4 |         fn ne(&self, other: &Self) -> bool { !(self == other) }
///   |         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
///   |
///   = help: for further information visit https://rust-lang.github.io/rust-clippy/rust-1.98.0/index.html#partialeq_ne_impl
///   = note: `#[warn(clippy::partialeq_ne_impl)]` on by default
/// ```
///
/// However, if the derive macro were written so that it outputs `#[automatically_derived]` on the
/// `impl` block, as below, then Clippy will not emit the above `partialeq_ne_impl` lint:
///
/// ```rust
/// // Suppose this impl block is the output of a derive macro
/// #[automatically_derived]
/// impl ::core::cmp::PartialEq for Example {
///     fn eq(&self, other: &Self) -> bool { true }
///     fn ne(&self, other: &Self) -> bool { !(self == other) }
/// }
/// # struct Example;
/// ```
///
/// The `automatically_derived` attribute should be preferred over the [`allow`] attribute for
/// suppressing unintended user-facing diagnostics in automatically generated code.
///
/// For more information, see the Reference on [the `automatically_derived` attribute].
///
/// [`allow`]: ./attribute.allow.html
/// [derive macro]: ./attr.derive.html
/// [Clippy]: https://github.com/rust-lang/rust-clippy
/// [the `automatically_derived` attribute]: ../reference/attributes/derive.html#the-automatically_derived-attribute
const _: () = ();

#[doc(attribute = "cfg_attr")]
//
/// The `cfg_attr` attribute is used to conditionally apply one or more attributes to an item.
///
/// Example:
///
/// ```rust
/// // The struct derives `Debug` when the `debug_impls` feature is enabled.
/// #[cfg_attr(feature = "debug_impls", derive(Debug))]
/// struct X;
/// ```
///
/// You can apply multiple attributes by separating them with commas:
///
/// ```rust
/// #[cfg_attr(feature = "nightly", allow(dead_code), deny(unused_variables))]
/// // This function only gets the `allow(dead_code)` and `deny(unused_variables)` attributes when
/// // `feature = "nightly"` is active.
/// fn nightly_only_function() {
///     let x = 42;
/// }
/// ```
///
/// For complex conditions, you can combine `all(...)`, `any(...)`, and `not(...)`.
///
/// * `all`: True if all given predicates are true.
/// * `any`: True if at least one of the given predicates is true.
/// * `not`: True if the predicate is false.
///
/// ```rust
/// #[cfg_attr(
///     all(feature = "system", feature = "disk"),
///     doc = "These docs only show up if both `system`, and `disk` are enabled.",
/// )]
/// mod my_module {
///     // ...
/// }
/// ```
///
/// For more information, see the Reference on [the `cfg_attr` attribute].
///
/// [`cfg`]: ./attribute.cfg.html
/// [the `cfg_attr` attribute]: ../reference/conditional-compilation.html#the-cfg_attr-attribute
const _: () = ();

#[doc(attribute = "windows_subsystem")]
//
/// The `windows_subsystem` attribute is used to specify the subsystem for a Windows application.
///
/// Example:
///
/// ```rust
/// #![windows_subsystem = "windows"]
///
/// fn main() {}
/// ```
///
/// Accepted values are "console" (default) and "windows".
///
/// The `windows_subsystem` attribute may only be applied to the crate root.
///
/// Only the first use of `windows_subsystem` has effect.
///
/// The `windows_subsystem` attribute is ignored on non-Windows targets and non-bin crate types.
/// If a "console" process is run from an existing console then it will be attached to said console;
/// otherwise a new one will be created.
/// The "windows" subsystem will run detached from any existing "console".
///
/// [Reference](../reference/runtime.html#the-windows_subsystem-attribute)
const _: () = ();

#[doc(attribute = "recursion_limit")]
//
/// Sets the maximum depth for recursive compile-time operations.
///
/// The compiler limits how deeply it recurses while performing operations that could
/// otherwise expand forever, such as macro expansion and auto-dereference. The
/// `recursion_limit` attribute raises that limit. It applies to the whole crate and is
/// written at the crate root:
///
/// ```
/// #![recursion_limit = "256"]
///
/// // Macros may now expand up to 256 levels deep.
/// ```
///
/// The value is a string containing the new limit. The default is 128.
///
/// This limit affects only compile-time recursion. It does not change how deeply
/// recursive code can run at runtime.
///
/// When a compile-time operation recurses deeper than the limit, compilation fails. For
/// example, this macro expands itself forever, so it always hits the limit:
///
/// ```compile_fail
/// macro_rules! a {
///     () => { a!(); };
/// }
///
/// a!();
/// ```
///
/// This produces an error whose help message suggests how to raise the limit:
///
/// ```text
/// error: recursion limit reached while expanding `a!`
///  --> src/main.rs:2:13
///   |
/// 2 |     () => { a!(); };
///   |             ^^^^
/// ...
/// 5 | a!();
///   | ---- in this macro invocation
///   |
///   = help: consider increasing the recursion limit by adding a `#![recursion_limit = "256"]`
///           attribute to your crate
/// ```
///
/// Auto-dereference is limited in the same way:
///
/// ```compile_fail
/// #![recursion_limit = "1"]
///
/// // Error: two recursive steps are needed to auto-dereference `&&&1` to `&u8`.
/// let f = |_: &u8| {};
/// f(&&&1);
/// ```
///
/// Reaching the limit is most common in code that nests many macros, such as code expanded
/// by `derive` macros or deeply nested `async` code. Raising the limit is safe, but very
/// large values can make the compiler use more time and memory, and deeply nested code can
/// still overflow the compiler's own stack. Increase the limit in measured steps rather
/// than jumping to a very large number. If the limit is reached without an obvious cause,
/// the code may be more deeply recursive than intended.
///
/// For more information, see the Reference on [the `recursion_limit` attribute].
///
/// [the `recursion_limit` attribute]: ../reference/attributes/limits.html#the-recursion_limit-attribute
const _: () = ();

#[doc(attribute = "collapse_debuginfo")]
//
/// Controls whether the code location from a macro definition collapses on the call site in debug
/// info.
///
/// ```
/// #[collapse_debuginfo(yes)]
/// macro_rules! say_hello {
///     () => {
///         println!("hello!");
///     }
/// }
///
/// fn main() {
///     say_hello!();
/// }
/// ```
///
/// When using a debugger, when you step on `say_hello!()` macro, only the macro invocation is
/// visible in debug info rather than the expanded code.
///
/// `#[collapse_debuginfo]` accepts three options:
/// - `#[collapse_debuginfo(yes)]` — Collapses code location in debug info.
/// - `#[collapse_debuginfo(no)]` — Does not collapse code location in debug info.
/// - `#[collapse_debuginfo(external)]` — Collapses code location if the macro comes from a
///   different crate in debug info.
///
/// `#[collapse_debuginfo]` is only applicable to `macro_rules!` and only once.
///
/// Default behavior:
/// - `external` is the default for user-defined macros.
/// - `yes` is the default for built-in macros.
///
/// Note: you can use [`-C collapse-macro-debuginfo`] command line option to override both the
/// default behavior and values of any `#[collapse_debuginfo]` attributes.
///
/// For more information, see the Reference on [the `collapse_debuginfo` attribute].
///
/// [`-C collapse-macro-debuginfo`]: ../rustc/codegen-options/index.html#collapse-macro-debuginfo
/// [the `collapse_debuginfo` attribute]: ../reference/attributes/debugger.html#the-collapse_debuginfo-attribute
const _: () = ();

#[doc(attribute = "no_mangle")]
//
/// Exports an item without Rust symbol name mangling.
///
/// Rust normally changes an item's symbol name to encode information such as its module path.
/// Applying `no_mangle` instead uses the item's identifier as the exported symbol name.
///
/// ```
/// #[unsafe(no_mangle)]
/// pub fn initialize() {}
/// ```
///
/// In addition to disabling name mangling, `no_mangle` causes the symbol to be publicly exported
/// from the produced library or object file. It does not change the function's calling convention.
/// Functions intended to be called by non-Rust code will usually use an appropriate `extern` ABI
/// such as `extern "C"`.
///
/// Exporting an unmangled name is unsafe because it may collide with another exported or
/// well-known symbol. Such a collision can lead to undefined behavior.
///
/// Starting with the 2024 edition, the attribute must be written using the `unsafe(...)` syntax.
/// Earlier editions permit `#[no_mangle]`.
///
/// For more information, see the Reference on [the `no_mangle` attribute].
///
/// [the `no_mangle` attribute]: ../reference/abi.html#the-no_mangle-attribute
const _: () = ();

#[doc(attribute = "export_name")]
//
/// Exports a function or static under a chosen symbol name.
///
/// The `export_name` attribute sets the symbol name that a function or static exposes in the
/// generated object file. The item's Rust name remains unchanged.
///
/// ```
/// #[unsafe(export_name = "initialize")]
/// pub extern "C" fn initialize_library() {}
/// ```
///
/// Like [`no_mangle`], this attribute controls the exported symbol name but does not change the
/// function's calling convention.
///
/// Choosing an exported name is unsafe because it can collide with another exported or
/// well-known symbol, which may cause undefined behavior.
///
/// Starting with the 2024 edition, the attribute must be written using the `unsafe(...)` syntax.
/// Earlier editions permit `#[export_name = "..."]`.
///
/// For more information, see the Reference on [the `export_name` attribute].
///
/// [`no_mangle`]: ./attribute.no_mangle.html
/// [the `export_name` attribute]: ../reference/abi.html#the-export_name-attribute
const _: () = ();

#[doc(attribute = "link_name")]
//
/// Imports an external function or static using a different symbol name.
///
/// The `link_name` attribute is applied to a declaration inside an `extern` block. It specifies
/// the symbol that the linker resolves for that declaration.
///
/// ```no_run
/// unsafe extern "C" {
///     #[link_name = "actual_symbol_name"]
///     fn name_in_rust();
/// }
/// ```
///
/// In this example, Rust code uses `name_in_rust`, while the linker resolves
/// `actual_symbol_name`. The attribute can only be applied to declarations of static variables and
/// of functions.
///
/// For more information, see the Reference on [the `link_name` attribute].
///
/// [the `link_name` attribute]: ../reference/items/external-blocks.html#the-link_name-attribute
const _: () = ();

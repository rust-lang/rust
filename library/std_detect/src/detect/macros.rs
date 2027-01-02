/// Forward a literal to the relevant `__is_feature_detected` function.
#[macro_export]
#[allow_internal_unstable(stdarch_internal)]
#[unstable(feature = "stdarch_internal", issue = "none")]
macro_rules! detect_feature {
    ($feature:tt, $feature_lit:tt) => {
        $crate::detect_feature!($feature, $feature_lit : $feature_lit)
    };
    ($feature:tt, $feature_lit:tt : $($target_feature_lit:tt),*) => {
        // Emit `true` if enabled at compile time
        $(cfg!(target_feature = $target_feature_lit) ||)*
            $crate::detect::__is_feature_detected::$feature()
    };
    ($feature:tt, $feature_lit:tt, without cfg check: true) => {
        $crate::detect::__is_feature_detected::$feature()
    };
    (@cached $cache:expr; $feature:tt, $feature_lit:tt) => {
        $crate::detect_feature!(@cached $cache; $feature, $feature_lit : $feature_lit)
    };
    (@cached $cache:expr; $feature:tt, $feature_lit:tt : $($target_feature_lit:tt),*) => {
        // Emit `true` if enabled at compile time
        ($(cfg!(target_feature = $target_feature_lit) ||)*
            $crate::detect::__is_feature_detected::cached::$feature($cache))
    };
    (@cached $cache:expr; $feature:tt, $feature_lit:tt, without cfg check: true) => {
        $crate::detect::__is_feature_detected::cached::$feature($cache)
    };
}

/// Parse a boolean expression of target features for `is_*_feature_detected!`.
#[doc(hidden)]
#[macro_export]
#[allow_internal_unstable(stdarch_internal, feature_detection_boolean_syntax)]
#[unstable(feature = "feature_detection_boolean_syntax", issue = "164651")]
macro_rules! __detect_feature_bool {
    (@expr $macro_name:ident, $cache:ident, [$($acc:tt)*] ($($inner:tt)+) $($rest:tt)*) => {
        $crate::__detect_feature_bool!(
            @op $macro_name, $cache,
            [$($acc)* ($crate::__detect_feature_bool!(@expr $macro_name, $cache, [] $($inner)+))]
            $($rest)*
        )
    };
    (@expr $macro_name:ident, $cache:ident, [$($acc:tt)*] () $($rest:tt)*) => {
        compile_error!("expected target feature in parentheses")
    };
    (@expr $macro_name:ident, $cache:ident, [$($acc:tt)*] && $($rest:tt)*) => {
        compile_error!("expected target feature before `&&`")
    };
    (@expr $macro_name:ident, $cache:ident, [$($acc:tt)*] || $($rest:tt)*) => {
        compile_error!("expected target feature before `||`")
    };
    (@expr $macro_name:ident, $cache:ident, [$($acc:tt)*] $lit:tt $($rest:tt)*) => {
        $crate::__detect_feature_bool!(
            @op $macro_name, $cache,
            [$($acc)* $crate::$macro_name!($cache, $lit)]
            $($rest)*
        )
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] $(,)?) => {
        $($acc)*
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] && $($rest:tt)+) => {
        $crate::__detect_feature_bool!(@expr $macro_name, $cache, [$($acc)* &&] $($rest)+)
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] || $($rest:tt)+) => {
        $crate::__detect_feature_bool!(@expr $macro_name, $cache, [$($acc)* ||] $($rest)+)
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] &&) => {
        compile_error!("expected target feature after `&&`")
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] ||) => {
        compile_error!("expected target feature after `||`")
    };
    (@op $macro_name:ident, $cache:ident, [$($acc:tt)*] $($rest:tt)+) => {
        compile_error!("expected `&&` or `||` between target features")
    };
    ($macro_name:ident; $($t:tt)+) => {{
        #[allow(unused_mut, unused_variables)]
        let mut cache = $crate::detect::LocalCache::uninitialized();
        $crate::__detect_feature_bool!(@expr $macro_name, cache, [] $($t)+)
    }};
}

/// Verify that all features are known by `cfg!`.
#[allow(unused_macros, reason = "it's used in the features! macro below")]
macro_rules! check_cfg_feature {
    ($feature:tt, $feature_lit:tt) => {
        check_cfg_feature!($feature, $feature_lit : $feature_lit)
    };
    ($feature:tt, $feature_lit:tt : $($target_feature_lit:tt),*) => {
        $(cfg!(target_feature = $target_feature_lit);)*
    };
    ($feature:tt, $feature_lit:tt, without cfg check: $feature_cfg_check:literal) => {
        #[allow(unexpected_cfgs, reason = $feature_lit)]
        { cfg!(target_feature = $feature_lit) }
    };
}

/// Create the `is_*_feature_detected` macro for an architecture.
// Make sure any changes to this macro's diagnostic output are tested in
// `tests/ui/std/is_arch_feature_detected.rs`.
#[allow(unused)]
macro_rules! features {
    (
        // Target or target family name, for use in diagnostic messages
        @TARGET: $target:ident;
        // Cfg for which this macro should be allowed
        @CFG: $cfg:meta;
        // Name like `is_*_feature_detected`
        @MACRO_NAME: $macro_name:ident;
        // Cached feature names like `__is_*_feature_detected`
        @CACHED_MACRO_NAME: $cached_macro_name:ident;
        // Stability attribute
        @MACRO_STABILITY: #[$($macro_stability:tt)+]
        // Docs to be added between the default prelude and the feature table
        @PRE_TABLE_DOCS: $(#[doc = $pre_table_docs:literal])*
        // Docs to be added after the feature table
        @POST_TABLE_DOCS: $(#[doc = $post_table_docs:literal])*
        // What CPU feature to use in the code example, plus its gate if needed.
        @EXAMPLE_FEATURE: $example_feature:literal;
        // If true, add an extra column to the table with Linux support
        @SHOW_LINUX_COLUMN: $show_linux_column:tt;
        // Synonyms, with possible deprecation
        $(@BIND_FEATURE_NAME: $bind_feature:tt; $feature_impl:tt; $(#[$deprecate_attr:meta];)?)*
        // Features that exist but can't be detected at runtime, so emit an error.
        $(@NO_RUNTIME_DETECTION: $nort_feature:tt; )*
        // List of features
        $(@FEATURE: #[$($feature_stability:tt)+] $feature:ident: $feature_lit:tt;
            // Skip verifying that the feature is known by `cfg!`, which also skips emitting `true`
            // if the feature is enabled at compile time.
            $(without cfg check: $feature_cfg_check:tt;)?
            // If this feature is always enabled by some other feature, we can avoid the cost of
            // checking them separately by instead only checking the root features.
            $(implied by target_features: [$($target_feature_lit:tt),*];)?
            // Data to put in the Linux column. Must also set `SHOW_LINUX_COLUMN`.
            $(linux: $linux_col:literal;)?
            // Doc comment for the feature.
            $(#[doc = $feature_comment:literal])+)*
    ) => {
        /// Hack to define nested macros.
        macro_rules! with_dollar {
            ($d:tt) => {
                // Checks for correct invocation
                const _: () = {
                    // Ensure we're actually showing the column if something provides data for it.
                    #[allow(unreachable_code)] // all except the first come after a panic.
                    if !$show_linux_column {
                        $($(
                            let _ = $linux_col; // hack for the macro repetitions
                            panic!(concat!(
                                $feature_lit,
                                ": if `linux:` is used, `show_linux_column` must be true",
                            ));
                        )?)*
                    }
                };

                #[doc = feature_table! {
                    macro_name: $macro_name,
                    macro_stability: #[$($macro_stability)+],
                    cfg: $cfg,
                    pre_table_docs: [$($pre_table_docs),*],
                    post_table_docs: [$($post_table_docs),*],
                    example_feature: $example_feature,
                    show_linux_col: $show_linux_column,
                    features: [$(
                        {
                            lit: $feature_lit,
                            doc: [$($feature_comment),+],
                            stability: [$($feature_stability)+],
                            linux_col: $($linux_col)?,
                        },
                    )+],
                }]
                pub fn $macro_name() {}

                // The current arch's version actually does the feature detection. Note that many
                // of these attributes need to be kept in sync with the below `cfg(not())` version.
                #[macro_export]
                #[doc = feature_table! {
                    macro_name: $macro_name,
                    macro_stability: #[$($macro_stability)+],
                    cfg: $cfg,
                    pre_table_docs: [$($pre_table_docs),*],
                    post_table_docs: [$($post_table_docs),*],
                    example_feature: $example_feature,
                    show_linux_col: $show_linux_column,
                    features: [$(
                        {
                            lit: $feature_lit,
                            doc: [$($feature_comment),+],
                            stability: [$($feature_stability)+],
                            linux_col: $($linux_col)?,
                        },
                    )+],
                }]
                #[$($macro_stability)+]
                #[allow_internal_unstable(stdarch_internal)]
                #[cfg($cfg)]
                #[doc(cfg($cfg))]
                macro_rules! $macro_name {
                    // Emit all known features
                    $(
                        ($feature_lit) => {
                            $crate::detect_feature!(
                                $feature,
                                $feature_lit
                                $(, without cfg check: $feature_cfg_check)?
                                $(: $($target_feature_lit),*)?
                            )
                        };
                    )*
                    // Emit all aliases, with a deprecation notice if applicable
                    $(
                        ($bind_feature) => {
                            {
                                $(
                                    #[$deprecate_attr]
                                    macro_rules! deprecated_feature { {} => {}; }
                                    deprecated_feature! {};
                                )?
                                $crate::$macro_name!($feature_impl)
                            }
                        };
                    )*
                    // Emit an error for features that can't be detected at runtime
                    $(
                        ($nort_feature) => {
                            compile_error!(
                                concat!(
                                    stringify!($nort_feature),
                                    " feature cannot be detected at run-time"
                                )
                            )
                        };
                    )*
                    // Allow a trailing comma
                    ($t:tt,) => {
                        $crate::$macro_name!($t)
                    };
                    (($d($inner:tt)*)) => {
                        $crate::__detect_feature_bool!($cached_macro_name; ($d($inner)*))
                    };
                    // Fallback, error for unknown target features
                    ($t:tt) => {
                        compile_error!(
                            concat!("unknown ", stringify!($target), " target feature: ", $t)
                        )
                    };
                    ($d($t:tt)+) => {
                        $crate::__detect_feature_bool!($cached_macro_name; $d($t)+)
                    };
                }

                #[macro_export]
                #[doc(hidden)]
                #[allow_internal_unstable(stdarch_internal, feature_detection_boolean_syntax)]
                #[unstable(feature = "feature_detection_boolean_syntax", issue = "164651")]
                #[cfg($cfg)]
                macro_rules! $cached_macro_name {
                    // Internal rules for checking a single feature with a shared `LocalCache`.
                    $(
                        ($cache:ident, $feature_lit) => {
                            $crate::detect_feature!(
                                @cached &mut $cache;
                                $feature,
                                $feature_lit
                                $(, without cfg check: $feature_cfg_check)?
                                $(: $($target_feature_lit),*)?
                            )
                        };
                    )*
                    $(
                        ($cache:ident, $bind_feature) => {
                            {
                                $(
                                    #[$deprecate_attr]
                                    macro_rules! deprecated_feature { {} => {}; }
                                    deprecated_feature! {};
                                )?
                                $crate::$cached_macro_name!($cache, $feature_impl)
                            }
                        };
                    )*
                    $(
                        ($cache:ident, $nort_feature) => {
                            compile_error!(
                                concat!(
                                    stringify!($nort_feature),
                                    " feature cannot be detected at run-time"
                                )
                            )
                        };
                    )*
                    ($cache:ident, $t:tt) => {
                        compile_error!(
                            concat!("unknown ", stringify!($target), " target feature: ", $t)
                        )
                    };
                }

                #[macro_export]
                #[doc(hidden)]
                #[allow_internal_unstable(stdarch_internal, feature_detection_boolean_syntax)]
                #[unstable(feature = "feature_detection_boolean_syntax", issue = "164651")]
                #[cfg(not($cfg))]
                macro_rules! $cached_macro_name {
                    ($cache:ident, $t:tt) => {{
                        $crate::$macro_name!($t);
                        false
                    }};
                }

                // All other arches still validate the features, but also emit an error if used on the wrong
                // platform. Note that many of these attributes need to be kept in sync with the above
                // version.
                #[doc = feature_table! {
                    macro_name: $macro_name,
                    macro_stability: #[$($macro_stability)+],
                    cfg: $cfg,
                    pre_table_docs: [$($pre_table_docs),*],
                    post_table_docs: [$($post_table_docs),*],
                    example_feature: $example_feature,
                    show_linux_col: $show_linux_column,
                    features: [$(
                        {
                            lit: $feature_lit,
                            doc: [$($feature_comment),+],
                            stability: [$($feature_stability)+],
                            linux_col: $($linux_col)?,
                        },
                    )+],
                }]
                #[$($macro_stability)+]
                #[macro_export]
                #[allow_internal_unstable(stdarch_internal)]
                #[cfg(not($cfg))]
                #[doc(cfg($cfg))]
                macro_rules! $macro_name {
                    // All known features get an error
                    $(
                        ($feature_lit) => {
                            compile_error!(
                                concat!(
                                    "This macro cannot be used on the current target. \
                                    You can prevent\nit from being used in other \
                                    architectures by guarding it behind\na `cfg(",
                                    stringify!($cfg),
                                    ")`."
                                )
                            )
                        };
                    )*
                    // Forward deprecated features
                    $(
                        ($bind_feature) => { $crate::$macro_name!($feature_impl) };
                    )*
                    // Emit an error for features that can't be detected at runtime
                    $(
                        ($nort_feature) => {
                            compile_error!(
                                concat!(
                                    stringify!($nort_feature),
                                    " feature cannot be detected at run-time"
                                )
                            )
                        };
                    )*
                    // Allow a trailing comma
                    ($t:tt,) => {
                        $crate::$macro_name!($t);
                    };
                    (($d($inner:tt)*)) => {
                        $crate::__detect_feature_bool!($cached_macro_name; ($d($inner)*))
                    };
                    // Fallback, error for unknown target features
                    ($t:tt) => {
                        compile_error!(
                            concat!("unknown ", stringify!($target), " target feature: ", $t)
                        )
                    };
                    ($d($t:tt)+) => {
                        $crate::__detect_feature_bool!($cached_macro_name; $d($t)+)
                    };
                }
            };
        }
        with_dollar!($);

        #[deny(unexpected_cfgs)]
        #[deny(unfulfilled_lint_expectations)]
        const _: () = {
            $(
                check_cfg_feature!(
                    $feature,
                    $feature_lit
                    $(, without cfg check: $feature_cfg_check)?
                    $(: $($target_feature_lit),*)?)
                ;
            )*
        };

        /// Each variant denotes a position in a bitset for a particular feature.
        ///
        /// PLEASE: do not use this, it is an implementation detail subject
        /// to change.
        #[doc(hidden)]
        #[allow(non_camel_case_types)]
        #[derive(Copy, Clone)]
        #[repr(u8)]
        #[unstable(feature = "stdarch_internal", issue = "none")]
        #[cfg($cfg)]
        pub(crate) enum Feature {
            $(
                $(#[doc = $feature_comment])*
                $feature,
            )*
        }

        #[cfg($cfg)]
        impl Feature {
            pub(crate) const ALL: &[Feature] = &[
                $(Feature::$feature,)*
            ];

            pub(crate) fn to_str(self) -> &'static str {
                match self {
                    $(Feature::$feature => $feature_lit,)*
                }
            }

            #[cfg(feature = "std_detect_env_override")]
            pub(crate) fn from_str(s: &str) -> Result<Feature, ()> {
                match s {
                    $($feature_lit => Ok(Feature::$feature),)*
                    _ => Err(())
                }
            }
        }

        /// Each function performs run-time feature detection for a single
        /// feature. This allow us to use stability attributes on a per feature
        /// basis.
        ///
        /// PLEASE: do not use this, it is an implementation detail subject
        /// to change.
        #[doc(hidden)]
        #[cfg($cfg)]
        pub mod __is_feature_detected {
            $(

                /// PLEASE: do not use this, it is an implementation detail
                /// subject to change.
                #[inline]
                #[doc(hidden)]
                #[$($feature_stability)*]
                pub fn $feature() -> bool {
                    $crate::detect::check_for($crate::detect::Feature::$feature)
                }
            )*

            #[doc(hidden)]
            #[unstable(feature = "stdarch_internal", issue = "none")]
            pub mod cached {
                $(
                    /// PLEASE: do not use this, it is an implementation detail
                    /// subject to change.
                    #[inline]
                    #[doc(hidden)]
                    #[$($feature_stability)*]
                    pub fn $feature(cache: &mut $crate::detect::LocalCache) -> bool {
                        $crate::detect::check_for_cached(cache, $crate::detect::Feature::$feature)
                    }
                )*
            }
        }

        $(
            // Hack to make sure the stability attribute is recognized on all targets
            #[$($feature_stability)*]
            const _: () = ();
        )*
    };
}

macro_rules! feature_table {
    {
        macro_name: $macro_name:ident,
        macro_stability: #[$($macro_stability:tt)+],
        cfg: $cfg:meta,
        pre_table_docs: [$($pre_table_docs:literal),*],
        post_table_docs: [$($post_table_docs:literal),*],
        example_feature: $example_feature:literal,
        show_linux_col: $show_linux_col:tt,
        features: [
            $(
                {
                    lit: $feature_lit:literal,
                    doc: [$($feature_comment:literal),+],
                    stability: [$($feature_stability:tt)*],
                    linux_col: $($linux_col:literal)?,
                },
            )+
        ],
    } => {
        // N.b. this needs to be unindented so markdown doesn't think it's a code block.
        concat!(
"Check for the presence of a CPU feature at runtime.

This macro takes one argument which is a string literal of the feature being tested for. When the
feature is known to be enabled at compile time (e.g. via  `-Ctarget-feature`), the macro expands
to `true`. Otherwise, it checks with the operating system to figure out whether the feature is
available. When there is no support for checking a given feature on the platform, `false` is
returned as a fallback.

Results are cached so repeated use of this macro is not overly costly.

",
$($pre_table_docs, "\n",)*
"

# Examples

```
", feature_attrs!($($macro_stability)*),
"# #[cfg(", stringify!($cfg), ")] {
use std::arch::", stringify!($macro_name), ";

if ", stringify!($macro_name), "!(\"", $example_feature, "\") {
    // feature-dependent code
}
# }
```

# Supported Features

This macro supports many of the same names that `#[target_feature]` supports. Unlike
`#[target_feature]`, however, this macro does not support names separated with a comma. Instead,
testing for multiple features must be done through separate macro invocations for now.

| Feature | Description |", if_!($show_linux_col, "Linux |", ""), " Stable |
| ------- | ----------- |", if_!($show_linux_col, "----- |", ""), " :----: |
",
            $(
                feature_table! {
                    @row
                    lit: $feature_lit,
                    doc: [$($feature_comment),+],
                    stability: [$($feature_stability)*],
                    show_linux_col: $show_linux_col,
                    linux_col: $($linux_col)?,
                },
                "\n",
            )+
            "\n",
            $($post_table_docs, "\n",)*
        )
    };
    {
        @row
        lit: $feature_lit:literal,
        doc: [$($feature_comment:literal),+],
        stability: [$($feature_stability:tt)*],
        show_linux_col: $show_linux_col:tt,
        linux_col: $($linux_col:literal)?,
    } => {
        concat!(
            "| `", stringify!($feature_lit) , "` ",
            "| ", $($feature_comment),+, " ",
            concat!(if_!($show_linux_col, "| ", "") $(, $linux_col)?),
            "| ", stability_col!($($feature_stability)*)
        )
    };
}

/// If the feature is unstable, add a mini version of rustdoc's unstable feature banner.
#[rustfmt::skip] // It picks some suboptimal indentation for the `<span>` concat bits
macro_rules! stability_col {
    (stable($($_tt:tt)*)) => {
        "✓"
    };
    (unstable(feature = $feature:literal, issue = $issue:literal)) => {
        // `stab` is the class used by rustdoc for unstable features. To keep things small,
        // the feature name is in a tooltip.
        // N.b. newlines must be escaped so this turns into a single-line docstring. Line
        // breaks confuse the markdown table.
        concat!(
            "<span \
                class=\"stab\" \
                title=\"This is a nightly-only experimental API. (", $feature, ")\" \
            >\
                🔬&nbsp;\
                <a href=\"https://github.com/rust-lang/rust/issues/", $issue, "\">Unstable</a>\
            </span>"
        )
    };
}

/// `#![feature(<feature name>)]` if unstable.
macro_rules! feature_attrs {
    (stable($($_tt:tt)*)) => {
        ""
    };
    (unstable(feature = $feature:literal, issue = $issue:literal)) => {
        concat!("#![feature(", $feature, ")]\n\n")
    };
}

/// Use a `true` or `false` keyword to select between two token trees.
macro_rules! if_ {
    (true, $tval:tt, $fval:tt) => {
        $tval
    };
    (false, $tval:tt, $fval:tt) => {
        $fval
    };
}

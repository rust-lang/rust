#![feature(doc_cfg)]

/// ```
/// assert!(true);
/// ```
#[doc(cfg(spec))]
fn f() {}

#[doc(cfg(false))]
mod dummy {
    /// ```
    /// assert!(true);
    /// ```
    fn f2() {}
}

#[doc(test(attr(deny(unused_variables))))]
#[target_feature(enable = "avx2")]
pub unsafe fn skipped() {}

/// ```
/// let unused = 1;
/// ```
pub fn ordinary() {}

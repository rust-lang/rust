// based on https://talk.commonmark.org/t/code-fences-in-list-items/9143

/// This is not a lazy fenced code block, so should have no warning
///
/// - ```
///   assert_eq!(1, 1);
///   ```
pub struct Ok1;

/// This is not a lazy fenced code block, so should have no warning
///
/// ```
/// assert_eq!(1, 1);
/// ```
pub struct Ok2;

/// This is not a lazy fenced code block, so should have no warning
///
/// - ~~~
///   assert_eq!(1, 1);
///   ~~~
pub struct Ok3;

/// This is not a lazy fenced code block, so should have no warning
///
/// ~~~
/// assert_eq!(1, 1);
/// ~~~
pub struct Ok4;

/// - ~~~ text
//~^ ERROR suspicious_lazy_fenced_code_block
pub struct Err1;

/// - ~~~
///   assert_eq!(1, 1);
//~^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err2;

/// - ~~~
/// assert_eq!(1, 1);
//~^^ ERROR suspicious_lazy_fenced_code_block
//~^^^ WARN code block is empty
pub struct Err3;

/// - ~~~
/// assert_eq!(1, 1);
//~^^ ERROR suspicious_lazy_fenced_code_block
//~^^^ WARN code block is empty
pub struct Err4;

/// - ```
/// assert_eq!(1, 1);
/// ```
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
//~^^^^^ WARN code block is empty
pub struct Err5;

/// This is not a lazy fenced code block, so should have no warning
///
/// - ~~~
/// assert_eq!(1, 1);
/// ~~~
//~^^^ ERROR suspicious_lazy_fenced_code_block
//~^^ WARN code block is empty
//~^^^^^ WARN code block is empty
pub struct Err6;

/// This is a lazy fenced code block
///
/// - ```
///   assert_eq!(1, 1);
/// ```
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err7;

/// This is not a lazy fenced code block, so should have no warning
///
/// - ~~~
///   assert_eq!(1, 1);
/// ~~~
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err8;

/// This is a lazy fenced code block
///
/// > ```
/// assert_eq!(1, 1);
/// ```
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
//~^^^^^ WARN code block is empty
pub struct Err9;

/// This is not a lazy fenced code block, so should have no warning
///
/// > ~~~
/// assert_eq!(1, 1);
/// ~~~
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
//~^^^^^ WARN code block is empty
pub struct Err10;

/// This is a lazy fenced code block
///
/// > ```
/// > assert_eq!(1, 1);
/// ```
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err11;

/// This is not a lazy fenced code block, so should have no warning
///
/// > ~~~
/// > assert_eq!(1, 1);
/// ~~~
/// assert_eq!(1, 1);
//~^^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err12;

/// This is not a lazy fenced code block, so should have no warning
///
/// > ~~~ text
/// > assert_eq!(1, 1);
/// > ~~~ text
//~^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err13;

/// This is not a lazy fenced code block, so should have no warning
///
/// > ~~~ text
/// > assert_eq!(1, 1);
/// > text ~~~
//~^^^ ERROR suspicious_lazy_fenced_code_block
pub struct Err14;

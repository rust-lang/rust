#![crate_name = "internal_api"]
#![feature(staged_api)]
#![doc(issue_tracker_base_url = "http://issue_url/")]

#![stable(feature = "test_crate", since = "1.0.0")]

//@ has internal_api/index.html '//dt/a[@href="struct.InternalNoIssue.html"]' 'InternalNoIssue'
//@ has internal_api/index.html '//dt/a[@href="struct.InternalNoIssue.html"]/../span[@class="stab internal"]' 'Internal'
//@ count internal_api/index.html '//dt/a[@href="struct.InternalNoIssue.html"]/../span[@class="stab unstable"]' 0

//@ has internal_api/struct.InternalNoIssue.html '//div[@class="stab internal"]//code' 'internal_no_issue'
//@ has internal_api/struct.InternalNoIssue.html '//div[@class="stab internal"]' 'This is an internal API and should not be used.'
//@ count internal_api/struct.InternalNoIssue.html '//div[@class="stab internal"]//a' 0
//@ count internal_api/struct.InternalNoIssue.html '//div[@class="stab unstable"]' 0
#[unstable(feature = "internal_no_issue", issue = "none", internal)]
pub struct InternalNoIssue;

//@ has internal_api/index.html '//dt/a[@href="struct.InternalWithoutIssue.html"]' 'InternalWithoutIssue'
//@ has internal_api/index.html '//dt/a[@href="struct.InternalWithoutIssue.html"]/../span[@class="stab internal"]' 'Internal'
//@ count internal_api/index.html '//dt/a[@href="struct.InternalWithoutIssue.html"]/../span[@class="stab unstable"]' 0

//@ has internal_api/struct.InternalWithoutIssue.html '//div[@class="stab internal"]//code' 'internal_without_issue'
//@ has internal_api/struct.InternalWithoutIssue.html '//div[@class="stab internal"]' 'This is an internal API and should not be used.'
//@ count internal_api/struct.InternalWithoutIssue.html '//div[@class="stab internal"]//a' 0
//@ count internal_api/struct.InternalWithoutIssue.html '//div[@class="stab unstable"]' 0
#[unstable(feature = "internal_without_issue", internal)]
pub struct InternalWithoutIssue;

//@ has internal_api/index.html '//dt/a[@href="struct.InternalWithIssue.html"]' 'InternalWithIssue'
//@ has internal_api/index.html '//dt/a[@href="struct.InternalWithIssue.html"]/../span[@class="stab internal"]' 'Internal'
//@ count internal_api/index.html '//dt/a[@href="struct.InternalWithIssue.html"]/../span[@class="stab unstable"]' 0

//@ has internal_api/struct.InternalWithIssue.html '//div[@class="stab internal"]//code' 'internal_with_issue'
//@ has internal_api/struct.InternalWithIssue.html '//div[@class="stab internal"]//a[@href="http://issue_url/12345"]' '#12345'
//@ count internal_api/struct.InternalWithIssue.html '//div[@class="stab internal"]' 1
//@ count internal_api/struct.InternalWithIssue.html '//div[@class="stab unstable"]' 0
#[unstable(feature = "internal_with_issue", issue = "12345", internal)]
pub struct InternalWithIssue;

//@ has internal_api/index.html '//dt/a[@href="struct.ExperimentalWithSuffix.html"]' 'ExperimentalWithSuffix'
//@ has internal_api/index.html '//dt/a[@href="struct.ExperimentalWithSuffix.html"]/../span[@class="stab unstable"]' 'Experimental'
//@ count internal_api/index.html '//dt/a[@href="struct.ExperimentalWithSuffix.html"]/../span[@class="stab internal"]' 0

//@ has internal_api/struct.ExperimentalWithSuffix.html '//div[@class="stab unstable"]//code' 'ordinary_internals'
//@ count internal_api/struct.ExperimentalWithSuffix.html '//div[@class="stab internal"]' 0
//@ count internal_api/struct.ExperimentalWithSuffix.html '//div[@class="stab unstable"]' 1
#[unstable(feature = "ordinary_internals", issue = "none")]
pub struct ExperimentalWithSuffix;

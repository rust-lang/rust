// regression test for issue 11256
#![crate_type="foo"]    //~ ERROR invalid `crate_type` value
//~| NOTE `#[deny(unknown_crate_types)]` on by default
//~| HELP there is a similarly named crate type
//~| SUGGESTION lib

// Tests for suggestions (#53958)

#![crate_type="statoclib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION staticlib

#![crate_type="procmacro"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION proc-macro

#![crate_type="static-lib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION staticlib

#![crate_type="drylib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION dylib

#![crate_type="dlib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION lib

#![crate_type="lob"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION lib

#![crate_type="bon"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION bin

#![crate_type="cdalib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION cdylib

// substring matching tests
#![crate_type="binary"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION bin

#![crate_type="library"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION lib

#![crate_type="rustlib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION rlib

#![crate_type="dynamiclib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION dylib

#![crate_type="dylibrary"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION dylib

#![crate_type="cdynamiclib"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION cdylib

#![crate_type="cdylibrary"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION cdylib

#![crate_type="staticlibrary"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION staticlib

#![crate_type="procedural-macro"]
//~^ ERROR invalid `crate_type` value
//~| HELP there is a similarly named crate type
//~| SUGGESTION proc-macro

fn main() {
    return
}

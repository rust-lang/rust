//! Resolving a long chain of single imports used to take exponential time,
//! because each module in the chain was queried twice for a missing name.
//! `S` does not exist in the macro namespace, so that lookup walks the whole chain.
//! https://github.com/rust-lang/rust/issues/168191

//@ check-pass

pub mod m1 { pub struct S; }
pub mod m2 { pub use crate::m1::S; }
pub mod m3 { pub use crate::m2::S; }
pub mod m4 { pub use crate::m3::S; }
pub mod m5 { pub use crate::m4::S; }
pub mod m6 { pub use crate::m5::S; }
pub mod m7 { pub use crate::m6::S; }
pub mod m8 { pub use crate::m7::S; }
pub mod m9 { pub use crate::m8::S; }
pub mod m10 { pub use crate::m9::S; }
pub mod m11 { pub use crate::m10::S; }
pub mod m12 { pub use crate::m11::S; }
pub mod m13 { pub use crate::m12::S; }
pub mod m14 { pub use crate::m13::S; }
pub mod m15 { pub use crate::m14::S; }
pub mod m16 { pub use crate::m15::S; }
pub mod m17 { pub use crate::m16::S; }
pub mod m18 { pub use crate::m17::S; }
pub mod m19 { pub use crate::m18::S; }
pub mod m20 { pub use crate::m19::S; }
pub mod m21 { pub use crate::m20::S; }
pub mod m22 { pub use crate::m21::S; }
pub mod m23 { pub use crate::m22::S; }
pub mod m24 { pub use crate::m23::S; }
pub mod m25 { pub use crate::m24::S; }
pub mod m26 { pub use crate::m25::S; }
pub mod m27 { pub use crate::m26::S; }
pub mod m28 { pub use crate::m27::S; }
pub mod m29 { pub use crate::m28::S; }
pub mod m30 { pub use crate::m29::S; }
pub mod m31 { pub use crate::m30::S; }
pub mod m32 { pub use crate::m31::S; }
pub mod m33 { pub use crate::m32::S; }
pub mod m34 { pub use crate::m33::S; }
pub mod m35 { pub use crate::m34::S; }
pub mod m36 { pub use crate::m35::S; }
pub mod m37 { pub use crate::m36::S; }
pub mod m38 { pub use crate::m37::S; }
pub mod m39 { pub use crate::m38::S; }
pub mod m40 { pub use crate::m39::S; }
pub mod m41 { pub use crate::m40::S; }
pub mod m42 { pub use crate::m41::S; }
pub mod m43 { pub use crate::m42::S; }
pub mod m44 { pub use crate::m43::S; }
pub mod m45 { pub use crate::m44::S; }
pub mod m46 { pub use crate::m45::S; }
pub mod m47 { pub use crate::m46::S; }
pub mod m48 { pub use crate::m47::S; }
pub mod m49 { pub use crate::m48::S; }
pub mod m50 { pub use crate::m49::S; }

fn main() {
    let _ = m50::S;
}

pub mod discriminator;
pub mod llvm_siphash;

pub use discriminator::{
    FnPtrDiscriminatorSource, FnPtrTypeDiscriminatorInput, is_ptrauth_signed_abi,
    ptrauth_signing_discriminator_for,
};

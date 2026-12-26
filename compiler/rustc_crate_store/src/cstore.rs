//! the rustc crate store interface. This also includes types that
//! are *mostly* used as a part of that interface, but these should
//! probably get a better home if someone can find one.

use std::any::Any;
use std::path::PathBuf;
use std::sync::OnceLock;

use rustc_abi::ExternAbi;
use rustc_attr_ir::{CfgEntry, PeImportNameType};
use rustc_data_structures::svh::Svh;
use rustc_data_structures::sync::{self, AppendOnlyIndexVec, FreezeLock};
use rustc_hir_id::definitions::{DefKey, DefPath, Definitions};
use rustc_macros::{BlobDecodable, Decodable, Encodable, StableHash};
use rustc_span::def_id::{
    CrateNum, DefId, DefPathHash, LOCAL_CRATE, LocalDefId, StableCrateId, StableCrateIdMap,
};
use rustc_span::{Span, Symbol};
use rustc_structures::NativeLibKind;

/// Where a crate came from on the local filesystem. One of these three options
/// must be non-None.
#[derive(PartialEq, Clone, Debug, StableHash, Encodable, Decodable)]
pub struct CrateSource {
    pub dylib: Option<PathBuf>,
    pub wasm: Option<PathBuf>,
    pub rlib: Option<PathBuf>,
    pub rmeta: Option<PathBuf>,
    pub sdylib_interface: Option<PathBuf>,
}
/// Flags about where a crate came from on the local filesystem.
///
/// Used to avoid introducing dependencies on absolute paths for incrementals when
/// the caller only needs to know if a field of `CrateSource` is_some.
#[derive(PartialEq, Clone, StableHash, Copy)]
pub struct CrateSourceFlags(u8);
bitflags::bitflags! {
    impl CrateSourceFlags: u8 {
        const DYLIB = 1 << 0;
        const RLIB = 1 << 1;
        const RMETA = 1 << 2;
        const SDYLIB_INTERFACE = 1 << 3;
    }
}
rustc_data_structures::external_bitflags_debug! { CrateSourceFlags }

impl CrateSource {
    #[inline]
    pub fn paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.dylib.iter().chain(self.rlib.iter()).chain(self.rmeta.iter())
    }

    #[inline]
    pub fn flags(&self) -> CrateSourceFlags {
        let mut flags = CrateSourceFlags::empty();

        if self.dylib.is_some() {
            flags |= CrateSourceFlags::DYLIB;
        }
        if self.rlib.is_some() {
            flags |= CrateSourceFlags::RLIB;
        }
        if self.rmeta.is_some() {
            flags |= CrateSourceFlags::RMETA;
        }
        if self.sdylib_interface.is_some() {
            flags |= CrateSourceFlags::SDYLIB_INTERFACE;
        }

        flags
    }
}

#[derive(Encodable, BlobDecodable, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Debug)]
#[derive(StableHash)]
pub enum CrateDepKind {
    /// A dependency that is only used for its macros.
    MacrosOnly,
    /// A dependency that is injected into the crate graph but which only
    /// sometimes needs to actually be linked in, e.g., the injected panic runtime.
    Conditional,
    /// A dependency that is required by an rlib version of this crate.
    /// Ordinary `extern crate`s as well as most injected dependencies result
    /// in `Unconditional` dependencies.
    Unconditional,
}

impl CrateDepKind {
    #[inline]
    pub fn macros_only(self) -> bool {
        match self {
            CrateDepKind::MacrosOnly => true,
            CrateDepKind::Conditional | CrateDepKind::Unconditional => false,
        }
    }
}

#[derive(Copy, Debug, PartialEq, Clone, Encodable, BlobDecodable, StableHash)]
pub enum LinkagePreference {
    RequireDynamic,
    RequireStatic,
}

#[derive(Debug, Encodable, Decodable, StableHash)]
pub struct NativeLib {
    pub kind: NativeLibKind,
    pub name: Symbol,
    pub cfg: Option<CfgEntry>,
    pub foreign_module: Option<DefId>,
    pub verbatim: Option<bool>,
    pub dll_imports: Vec<DllImport>,
}

impl NativeLib {
    pub fn has_modifiers(&self) -> bool {
        self.verbatim.is_some() || self.kind.has_modifiers()
    }

    pub fn wasm_import_module(&self) -> Option<Symbol> {
        if self.kind == NativeLibKind::WasmImportModule { Some(self.name) } else { None }
    }
}

#[derive(Clone, Debug, Encodable, Decodable, StableHash)]
pub struct DllImport {
    pub name: Symbol,
    pub import_name_type: Option<PeImportNameType>,
    /// Calling convention for the function.
    ///
    /// On x86_64, this is always `DllCallingConvention::C`; on i686, it can be any
    /// of the values, and we use `DllCallingConvention::C` to represent `"cdecl"`.
    pub calling_convention: DllCallingConvention,
    /// Span of import's "extern" declaration; used for diagnostics.
    pub span: Span,
    pub symbol_type: DllImportSymbolType,
    pub size: rustc_abi::Size,
}

#[derive(Copy, Clone, Debug, Encodable, Decodable, StableHash, PartialEq)]
pub enum DllImportSymbolType {
    Function,
    Static,
    ThreadLocal,
}

impl DllImport {
    pub fn ordinal(&self) -> Option<u16> {
        if let Some(PeImportNameType::Ordinal(ordinal)) = self.import_name_type {
            Some(ordinal)
        } else {
            None
        }
    }

    pub fn is_missing_decorations(&self) -> bool {
        self.import_name_type == Some(PeImportNameType::Undecorated)
            || self.import_name_type == Some(PeImportNameType::NoPrefix)
    }
}

/// Calling convention for a function defined in an external library.
///
/// The usize value, where present, indicates the size of the function's argument list
/// in bytes.
#[derive(Clone, PartialEq, Debug, Encodable, Decodable, StableHash)]
pub enum DllCallingConvention {
    C,
    Stdcall(usize),
    Fastcall(usize),
    Vectorcall(usize),
}

#[derive(Clone, Encodable, Decodable, StableHash, Debug)]
pub struct ForeignModule {
    pub foreign_items: Vec<DefId>,
    pub def_id: DefId,
    pub abi: ExternAbi,
}

#[derive(Copy, Clone, Debug, StableHash)]
pub struct ExternCrate {
    pub src: ExternCrateSource,

    /// span of the extern crate that caused this to be loaded
    pub span: Span,

    /// Number of links to reach the extern;
    /// used to select the extern with the shortest path
    pub path_len: usize,

    /// Crate that depends on this crate
    pub dependency_of: CrateNum,
}

impl ExternCrate {
    /// If true, then this crate is the crate named by the extern
    /// crate referenced above. If false, then this crate is a dep
    /// of the crate.
    #[inline]
    pub fn is_direct(&self) -> bool {
        self.dependency_of == LOCAL_CRATE
    }

    #[inline]
    pub fn rank(&self) -> impl PartialOrd {
        // Prefer:
        // - direct extern crate to indirect
        // - shorter paths to longer
        (self.is_direct(), !self.path_len)
    }
}

#[derive(Copy, Clone, Debug, StableHash)]
pub enum ExternCrateSource {
    /// Crate is loaded by `extern crate`.
    Extern(
        /// def_id of the item in the current crate that caused
        /// this crate to be loaded; note that there could be multiple
        /// such ids
        DefId,
    ),
    /// Crate is implicitly loaded by a path resolving through extern prelude.
    Path,
}

/// A store of Rust crates, through which their metadata can be accessed.
///
/// Note that this trait should probably not be expanding today. All new
/// functionality should be driven through queries instead!
///
/// If you find a method on this trait named `{name}_untracked` it signifies
/// that it's *not* tracked for dependency information throughout compilation
/// (it'd break incremental compilation) and should only be called pre-HIR (e.g.
/// during resolve)
pub trait CrateStore: std::fmt::Debug {
    fn as_any(&self) -> &dyn Any;
    fn untracked_as_any(&mut self) -> &mut dyn Any;

    // Foreign definitions.
    // This information is safe to access, since it's hashed as part of the DefPathHash, which incr.
    // comp. uses to identify a DefId.
    fn def_key(&self, def: DefId) -> DefKey;
    fn def_path(&self, def: DefId) -> DefPath;
    fn def_path_hash(&self, def: DefId) -> DefPathHash;

    // This information is safe to access, since it's hashed as part of the StableCrateId, which
    // incr. comp. uses to identify a CrateNum.
    fn crate_name(&self, cnum: CrateNum) -> Symbol;
    fn stable_crate_id(&self, cnum: CrateNum) -> StableCrateId;
}

pub type CrateStoreDyn = dyn CrateStore + sync::DynSync + sync::DynSend;

pub struct Untracked {
    pub cstore: FreezeLock<Box<CrateStoreDyn>>,
    /// Reference span for definitions.
    pub source_span: AppendOnlyIndexVec<LocalDefId, Span>,
    pub definitions: FreezeLock<Definitions>,
    /// The interned [StableCrateId]s.
    pub stable_crate_ids: FreezeLock<StableCrateIdMap>,
    /// The hash of the local crate as computed in metadata encoding.
    pub local_crate_hash: OnceLock<Svh>,
}

impl Untracked {
    /// Freezes the cstore and, with it, the `StableCrateId` map, making reads of
    /// both lock-free. The cstore is frozen first so any in-flight crate loading
    /// (which writes the map) finishes before the map is frozen.
    pub fn freeze_cstore(&self) {
        self.cstore.freeze();
        self.stable_crate_ids.freeze();
    }
}

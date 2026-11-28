/// Lang items used by the new trait solver. This can be mapped to whatever internal
/// representation of `LangItem`s used in the underlying compiler implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverProjectionLangItem {
    // tidy-alphabetical-start
    AsyncFnKindUpvars,
    AsyncFnOnceOutput,
    CallOnceFuture,
    CallRefFuture,
    CoroutineReturn,
    CoroutineYield,
    FieldBase,
    FieldType,
    FnStaticFnPtr,
    FutureOutput,
    Metadata,
    // tidy-alphabetical-end
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverConstProjectionLangItem {
    FieldOffset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverAdtLangItem {
    // tidy-alphabetical-start
    DynMetadata,
    Option,
    OwnedBox,
    Poll,
    // tidy-alphabetical-end
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverTraitLangItem {
    // tidy-alphabetical-start
    AsyncFn,
    AsyncFnKindHelper,
    AsyncFnMut,
    AsyncFnOnce,
    AsyncIterator,
    BikeshedGuaranteedNoDrop,
    Clone,
    Copy,
    Coroutine,
    Debug,
    Destruct,
    DiscriminantKind,
    Drop,
    Eq,
    Field,
    Fn,
    FnAddrTrait,
    FnMut,
    FnOnce,
    FnPtrTrait,
    FnStaticTrait,
    Freeze,
    FusedIterator,
    Future,
    Iterator,
    MetaSized,
    Move,
    PointeeSized,
    PointeeTrait,
    Send,
    Sized,
    Sync,
    TransmuteTrait,
    TrivialClone,
    TryAsDyn,
    Tuple,
    Unpin,
    Unsize,
    // tidy-alphabetical-end
}

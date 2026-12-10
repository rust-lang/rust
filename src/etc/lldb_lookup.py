from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List

import lldb
from lldb_providers import (
    FEATURE_FLAGS,
    ClangEncodedEnumProvider,
    ClangEncodedEnumSummaryProvider,
    DefaultSyntheticProvider,
    EmptySyntheticProvider,
    LLDBFeature,
    LLDBOpaque,
    MSVCEnumSummaryProvider,
    MSVCEnumSyntheticProvider,
    MSVCStdSliceSyntheticProvider,
    MSVCStrSyntheticProvider,
    MSVCTupleSyntheticProvider,
    SizeSummaryProvider,
    StdCellSyntheticProvider,
    StdHashMapSyntheticProvider,
    StdNonZeroNumberSummaryProvider,
    StdOldHashMapSyntheticProvider,
    StdOsStringSummaryProvider,
    StdPathBufSummaryProvider,
    StdPathSummaryProvider,
    StdRcSummaryProvider,
    StdRcSyntheticProvider,
    StdRefSummaryProvider,
    StdRefSyntheticProvider,
    StdSliceSummaryProvider,
    StdSliceSyntheticProvider,
    StdStringSummaryProvider,
    StdStringSyntheticProvider,
    StdStrSummaryProvider,
    StdVecDequeSyntheticProvider,
    StdVecSyntheticProvider,
    StructSummaryProvider,
    StructSyntheticProvider,
    TupleSummaryProvider,
    TupleSyntheticProvider,
    UnsizedSyntheticProvider,
    WidePtrSyntheticProvider,
    f16SummaryProvider,
    f128SummaryProvider,
)

# re-exports
from lldb_providers import get_template_args as get_template_args
from lldb_providers import resolve_msvc_template_arg as resolve_msvc_template_arg
from rust_types import (
    ENUM_DISR_FIELD_NAME,
    ENUM_LLDB_ENCODED_VARIANTS,
    RustType,
    classify_union,
    is_tuple_fields,
)

if TYPE_CHECKING:
    from lldb import SBValue

####################################################################################################
# This file contains lookup functions that associate rust types with their synthetic/summary
# providers.
#
# LLDB caches the results of the the commands in `lldb_commands`, but that caching is "shallow". It
# purely associates the type with the function given, whether it is a regular function or a class
# constructor. If the function makes decisions about what type of SyntheticProvider to return, that
# processing is done **each time a value of that type is encountered**.
#
# To reiterate, inspecting a `vec![T; 100_000]` will call `T`'s lookup function/constructor 100,000
# times. This can lead to significant delays in value visualization if the lookup logic is complex.
#
# As such, lookup functions should be kept as minimal as possible. LLDB technically expects a
# SyntheticProvider class constructor. If you can provide just a class constructor, that should be
# preferred. If extra processing must be done, try to keep it as minimal and as targeted as possible
# (see: `classify_hashmap()` vs `classify_hashset()`).
####################################################################################################

RUST_CATEGORY: lldb.SBTypeCategory = lldb.SBTypeCategory()
MOD_PREFIX = f"{__name__}."

DEFAULT_TYPE_OPTIONS: int = (
    # ensure it applies through typedef chains
    lldb.eTypeOptionCascade
    | lldb.eTypeOptionHideEmptyAggregates
    # helps us reason about what types can be put through the synthetic provider.
    # this is important because of the `update` logic as well as when working with
    # type information, since we almost always want to work on the pointee type/pointee's
    # template args. These options allow us to know that the type we have is never a pointer-to
    # the type we want
    | lldb.eTypeOptionFrontEndWantsDereference
)

SKIP_INDIRECTION: int = lldb.eTypeOptionSkipPointers | lldb.eTypeOptionSkipReferences


def __lldb_init_module(debugger: lldb.SBDebugger, _dict: LLDBOpaque):
    global RUST_CATEGORY
    RUST_CATEGORY = debugger.GetCategory("Rust")

    if not RUST_CATEGORY.IsValid():
        RUST_CATEGORY = debugger.CreateCategory("Rust")

    RUST_CATEGORY.SetEnabled(True)

    # BUG: This specifier is used to determine whether or not visualizers in this category shoud be
    # used for the given executable. It defaults to `lldb.eLanguageTypeUnknown` which will be active
    # regardless of the executable's reported language, but setting it to `rust` would be ideal
    # so that our visualizers do not apply to, for example, C++ code when debugging across FFI
    # boundaries.
    # We cannot currently enable this though, as this query defers to the `TypeSystem` (in our case,
    # `TypeSystemClang`). `TypeSystemClang::SupportsLanguage` includes Rust, which allows Rust
    # support in LLDB, but SBTypeCategory instead checks
    # `TypeSystemClang::GetSupportedLanguagesForTypes` which only includes various C and C++
    # versions. I'm not sure if Rust should be added to that function or not, but in the meantime
    # cannot directly specify that Rust is the intended language for this category.

    # RUST_CATEGORY.AddLanguage(lldb.eLanguageTypeRust)

    register_providers_compatibility()


def register_providers_compatibility():
    """
    Adds providers to global `RUST_CATEGORY`. Does not attempt to use type recognizers

    The order that providers are added matters. Existing providers are iterated through in **reverse
    order** when finding a match, allowing new providers to "overwrite" old providers. Be very
    careful when modifying the order that providers are added.
    """

    global RUST_CATEGORY

    # Don't format 8-bit builtins as chars
    unsigned_format = lldb.SBTypeFormat(
        lldb.eFormatUnsigned,
        lldb.eTypeOptionCascade | SKIP_INDIRECTION,
    )

    RUST_CATEGORY.AddTypeFormat(lldb.SBTypeNameSpecifier("u8", False), unsigned_format)
    RUST_CATEGORY.AddTypeFormat(
        lldb.SBTypeNameSpecifier("unsigned char", False),
        unsigned_format,
    )

    signed_format = lldb.SBTypeFormat(
        lldb.eFormatDecimal,
        lldb.eTypeOptionCascade | SKIP_INDIRECTION,
    )
    RUST_CATEGORY.AddTypeFormat(
        lldb.SBTypeNameSpecifier("i8", False), lldb.SBTypeFormat(lldb.eFormatDecimal)
    )

    # i8 translates to signed char on msvc
    RUST_CATEGORY.AddTypeFormat(
        lldb.SBTypeNameSpecifier("signed char", False),
        signed_format,
    )
    # Does not conflict with rust char, which ends up with the type name `char32_t`
    RUST_CATEGORY.AddTypeFormat(lldb.SBTypeNameSpecifier("char", False), signed_format)

    # Format arrays of u8/i8 as an array instead of a C-string
    RUST_CATEGORY.AddTypeSummary(
        lldb.SBTypeNameSpecifier(r"^((un)?signed )?char ?\[[0-9]+\]$", True),
        lldb.SBTypeSummary.CreateWithSummaryString(
            "${var[]}", DEFAULT_TYPE_OPTIONS | SKIP_INDIRECTION
        ),
    )

    if LLDBFeature.TypeRecognizers in FEATURE_FLAGS:
        # enforce uniform aggregate formatting
        register_summary(
            StructSummaryProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_udt.__name__,
                lldb.eFormatterMatchCallback,
            ),
            lldb.eTypeOptionCascade
            | lldb.eTypeOptionHideEmptyAggregates
            | lldb.eTypeOptionHideChildren,
        )

        # Force f16 summary on windows-msvc since PDB does not have a node for f16
        register_summary(
            f16SummaryProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_msvc_f16.__name__,
                lldb.eFormatterMatchCallback,
            ),
            DEFAULT_TYPE_OPTIONS | lldb.eTypeOptionHideChildren,
        )

        if LLDBFeature.Float128 in FEATURE_FLAGS:
            # Force f128 summary on windows-msvc since most Windows debuggers don't support PDB f128
            register_summary(
                f128SummaryProvider,
                lldb.SBTypeNameSpecifier(
                    MOD_PREFIX + is_msvc_f128.__name__,
                    lldb.eFormatterMatchCallback,
                ),
                DEFAULT_TYPE_OPTIONS | lldb.eTypeOptionHideChildren,
            )

        # Catches all types of the form `T[]` and `[T]`
        # MUST be registered before slice and &str visualizers so that those specialized ones can
        # override this one.
        register_synth(
            UnsizedSyntheticProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_empty_array_type.__name__, lldb.eFormatterMatchCallback
            ),
        )

        # Handles generic wide pointers.
        # MUST be registered before slice and &str visualizers so that those specialized ones can
        # override this one.
        register_synth(
            WidePtrSyntheticProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_wide_ptr_type.__name__, lldb.eFormatterMatchCallback
            ),
        )

        # Tuple-structs
        register_synth(
            TupleSyntheticProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_tuple_type.__name__, lldb.eFormatterMatchCallback
            ),
            lldb.eTypeOptionCascade,
        )

        # Gnu Sum-type Enums
        register_synth(
            ClangEncodedEnumProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_gnu_enum.__name__,
                lldb.eFormatterMatchCallback,
            ),
            lldb.eTypeOptionCascade,
        )

        register_summary(
            ClangEncodedEnumSummaryProvider,
            lldb.SBTypeNameSpecifier(
                MOD_PREFIX + is_gnu_enum.__name__,
                lldb.eFormatterMatchCallback,
            ),
            lldb.eTypeOptionCascade,
        )
    else:
        # Need to toss any remaining types through this so that GNU enums are caught
        register_synth(
            synthetic_lookup,
            lldb.SBTypeNameSpecifier(r".*", True),
        )

    # String
    register(
        StdStringSyntheticProvider,
        StdStringSummaryProvider,
        r"^(alloc::([a-z_]+::)+)String$",
    )

    # str GNU
    register(
        StdSliceSyntheticProvider,
        StdStrSummaryProvider,
        r"^((&(mut )?)|(\*(const|mut) ))str$",
    )

    # Box<str> GNU
    register(
        StdSliceSyntheticProvider,
        StdStrSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Box<str,.*>$",
    )

    # str MSVC
    register(
        MSVCStrSyntheticProvider,
        StdStrSummaryProvider,
        r"^((ref(_mut)?)|(ptr_(const|mut)))\$<str\$>$",
    )

    # Box<str> MSVC
    register(
        MSVCStrSyntheticProvider,
        StdStrSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Box<str\$,.*>$",
    )

    # slice GNU
    register(
        StdSliceSyntheticProvider,
        SizeSummaryProvider,
        r"^((&(mut )?)|(\*(const|mut) ))\[.+\]$",
    )

    # Box<[T]> GNU
    register(
        StdSliceSyntheticProvider,
        SizeSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Box<\[.+\],.*>$",
    )

    # slice MSVC
    register(
        MSVCStdSliceSyntheticProvider,
        StdSliceSummaryProvider,
        r"^((ref(_mut)?)|(ptr_(const|mut)))\$<slice2\$<.+> >$",
    )

    # Box<[T]> MSVC
    register(
        MSVCStdSliceSyntheticProvider,
        StdSliceSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Box<slice2\$<.+>,.*>$",
    )

    # OsString
    register_summary(
        StdOsStringSummaryProvider,
        lldb.SBTypeNameSpecifier(r"^(std::ffi::([a-z_]+::)+)OsString$", True),
    )

    # Vec
    register(
        StdVecSyntheticProvider,
        SizeSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Vec<.+>$",
    )

    # VecDeque
    register(
        StdVecDequeSyntheticProvider,
        SizeSummaryProvider,
        r"^(alloc::([a-z_]+::)+)VecDeque<.+>$",
    )

    # HashMap
    register(
        classify_hashmap,
        SizeSummaryProvider,
        r"^(std::collections::([a-z_]+::)+)HashMap<.+>$",
    )

    # HashSet
    register(
        classify_hashset,
        SizeSummaryProvider,
        r"^(std::collections::([a-z_]+::)+)HashSet<.+>$",
    )

    # Rc
    register(
        StdRcSyntheticProvider,
        StdRcSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Rc<.+>$",
    )

    # Arc
    register(
        arc_synthetic,
        StdRcSummaryProvider,
        r"^(alloc::([a-z_]+::)+)Arc<.+>$",
    )

    # Cell
    register_synth(
        StdCellSyntheticProvider,
        lldb.SBTypeNameSpecifier(
            r"^(core::([a-z_]+::)+)Cell<.+>$",
            True,
        ),
    )

    # RefCell
    register(
        StdRefSyntheticProvider,
        StdRefSummaryProvider,
        r"^(core::([a-z_]+::)+)Ref(Cell|Mut)?<.+>$",
    )

    # NonZero
    register_summary(
        StdNonZeroNumberSummaryProvider,
        lldb.SBTypeNameSpecifier(
            r"^(core::([a-z_]+::)+)NonZero(<.+>|I\d{0,3}|U\d{0,3})$",
            True,
        ),
    )

    # PathBuf
    register_summary(
        StdPathBufSummaryProvider,
        lldb.SBTypeNameSpecifier(
            r"^(std::([a-z_]+::)+)PathBuf$",
            True,
        ),
    )

    # Path
    register_summary(
        StdPathSummaryProvider,
        lldb.SBTypeNameSpecifier(
            r"^&(mut )?(std::([a-z_]+::)+)Path$",
            True,
        ),
    )

    # Enum MSVC
    register(
        MSVCEnumSyntheticProvider,
        MSVCEnumSummaryProvider,
        r"^enum2\$<.+>$",
    )

    # Tuple GNU
    register(
        TupleSyntheticProvider,
        TupleSummaryProvider,
        r"^\(.*\)$",
        type_options=DEFAULT_TYPE_OPTIONS | lldb.eTypeOptionHideChildren,
    )

    # Tuple MSVC
    register(
        MSVCTupleSyntheticProvider,
        TupleSummaryProvider,
        r"^tuple\$<.+>$",
        type_options=DEFAULT_TYPE_OPTIONS | lldb.eTypeOptionHideChildren,
    )


def register(
    synth_provider: Callable[[SBValue, LLDBOpaque], object],
    summary_provider: Callable[[SBValue, LLDBOpaque], str],
    match_str: str,
    regex: bool = True,
    type_options: int = DEFAULT_TYPE_OPTIONS,
):
    global RUST_CATEGORY
    sb_name: lldb.SBTypeNameSpecifier = lldb.SBTypeNameSpecifier(match_str, regex)

    register_synth(synth_provider, sb_name, type_options)
    register_summary(summary_provider, sb_name, type_options)


def register_synth(
    provider: Callable[[SBValue, LLDBOpaque], object],
    sb_name: lldb.SBTypeNameSpecifier,
    type_options: int = DEFAULT_TYPE_OPTIONS,
):
    sb_synth: lldb.SBTypeSynthetic = lldb.SBTypeSynthetic.CreateWithClassName(
        MOD_PREFIX + provider.__name__
    )
    sb_synth.SetOptions(type_options)

    global RUST_CATEGORY
    # returns false for failures, does not provide any info to determine what the failure was

    res: bool = RUST_CATEGORY.AddTypeSynthetic(sb_name, sb_synth)

    if not res:
        print(
            "Warning: unable to register summary: "
            + f"{MOD_PREFIX + provider.__name__} with specifier '{sb_name.GetName()}'"
        )


def register_summary(
    provider: Callable[[SBValue, LLDBOpaque], object],
    sb_name: lldb.SBTypeNameSpecifier,
    type_options: int = DEFAULT_TYPE_OPTIONS,
):
    sb_summary: lldb.SBTypeSummary = lldb.SBTypeSummary.CreateWithFunctionName(
        MOD_PREFIX + provider.__name__
    )

    sb_summary.SetOptions(type_options)

    global RUST_CATEGORY
    # returns false for failures, does not provide any info to determine what the failure was
    res: bool = RUST_CATEGORY.AddTypeSummary(sb_name, sb_summary)

    if not res:
        print(
            "Warning: unable to register summary: "
            + f"{MOD_PREFIX + provider.__name__} with specifier '{sb_name.GetName()}'"
        )


# BACKCOMPAT: rust 1.35
def is_hashbrown_hashmap(hash_map: lldb.SBValue) -> bool:
    return len(hash_map.type.fields) == 1


def classify_hashmap(valobj: lldb.SBValue, _dict: LLDBOpaque) -> object:
    if is_hashbrown_hashmap(valobj):
        return StdHashMapSyntheticProvider(valobj, _dict)
    else:
        return StdOldHashMapSyntheticProvider(valobj, _dict)


def classify_hashset(valobj: lldb.SBValue, _dict: LLDBOpaque) -> object:
    hash_map = valobj.GetChildAtIndex(0)
    if is_hashbrown_hashmap(hash_map):
        return StdHashMapSyntheticProvider(valobj, _dict, show_values=False)
    else:
        return StdOldHashMapSyntheticProvider(hash_map, _dict, show_values=False)


def arc_synthetic(valobj: lldb.SBValue, _dict: LLDBOpaque) -> object:
    return StdRcSyntheticProvider(valobj, _dict, is_atomic=True)


def is_udt(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    return (
        type.GetBasicType() == lldb.eBasicTypeInvalid
        and not type.GetEnumerationIntegerType().IsValid()
        and not type.IsPointerType()
        and not type.IsArrayType()
    )


def is_gnu_enum(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    return (
        type.GetNumberOfFields() == 1
        and type.GetFieldAtIndex(0).GetName() == "$variants$"
    )


def is_tuple_type(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    fields = type.fields
    return len(fields) != 0 and is_tuple_fields(fields)


def is_msvc_f16(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    # DWARF has a proper tag for f16, PDB does not.
    return type.GetName() == "f16" and type.IsAggregateType()


def is_msvc_f128(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    # Most Windows debuggers don't support PDB f128.
    return type.GetName() == "f128" and type.IsAggregateType()


def is_wide_ptr_type(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    if type.GetNumberOfFields() == 2:
        data_ptr = None
        length = None

        for f in type.fields:
            if f.GetName() == "data_ptr":
                data_ptr = f
            elif f.GetName() == "length":
                length = f

        return (
            length is not None
            and data_ptr is not None
            and data_ptr.GetType().IsPointerType()
        )

    return False


def is_empty_array_type(type: lldb.SBType, _dict: LLDBOpaque) -> bool:
    # there's not a great way to check if an array is 0-sized. `GetByteSize` returns the
    # same size as an array of length 1. The length isn't considered a template arg.
    # `GetNumberOfFields` returns 0 regardless of the number of elements.
    # While we could just check if the type name ends in `[]` (normalized) or starts
    # with '[' and ends with ']' (non-normalized), it's a bit safer and more general
    # purpose to compare it with the expected type.
    if not type.IsArrayType():
        return False
    expected = type.GetArrayElementType().GetArrayType(0)

    return type.GetName() == expected.GetName()


def classify_rust_type(type: lldb.SBType, is_msvc: bool) -> RustType:
    if type.IsPointerType():
        return RustType.Indirection

    # there is a bit of code duplication here because we don't want to check all of the standard
    # library regexes since LLDB handles that for us
    type_class = type.GetTypeClass()
    if type_class == lldb.eTypeClassStruct:
        fields: List[lldb.SBTypeMember] = type.fields
        if len(fields) == 0:
            return RustType.Empty

        # <<variant>> is emitted by GDB while LLDB(18.1+) emits "$variants$"
        if (
            fields[0].name == ENUM_DISR_FIELD_NAME
            or fields[0].name == ENUM_LLDB_ENCODED_VARIANTS
        ):
            return RustType.Enum

        if is_tuple_fields(fields):
            return RustType.Tuple

        return RustType.Struct
    if type_class == lldb.eTypeClassUnion:
        # If we're debugging msvc, sum-type enums should have been caught by the regex in lldb
        # commands since they all start with "enum2$<"
        if is_msvc:
            return RustType.Union
        return classify_union(type.fields)

    return RustType.Other


def synthetic_lookup(valobj: lldb.SBValue, _dict: LLDBOpaque) -> object:
    """Returns the synthetic provider for the given value"""

    # small hack to check for the DWARF debug info section, since SBTarget.triple and
    # SBProcess.triple report lldb's target rather than the executable's. SBProcessInfo.triple
    # returns a triple without the ABI. It is also possible for any of those functions to return a
    # None object.
    # Instead, we look for the GNU `.debug_info` section, as MSVC does not have one with the same
    # name
    # FIXME: I don't know if this works when the DWARF lives in a separate file
    # (see: https://gcc.gnu.org/wiki/DebugFissionDWP). Splitting the DWARF is very uncommon afaik so
    # it should be okay for the time being.
    is_msvc = not valobj.GetFrame().GetModule().FindSection(".debug_info").IsValid()

    rust_type = classify_rust_type(valobj.GetType(), is_msvc)

    if rust_type == RustType.Struct or rust_type == RustType.Union:
        return StructSyntheticProvider(valobj, _dict)
    if rust_type == RustType.StructVariant:
        return StructSyntheticProvider(valobj, _dict, is_variant=True)
    if rust_type == RustType.Tuple:
        return TupleSyntheticProvider(valobj, _dict)
    if rust_type == RustType.TupleVariant:
        return TupleSyntheticProvider(valobj, _dict, is_variant=True)
    if rust_type == RustType.Empty:
        return EmptySyntheticProvider(valobj, _dict)
    if rust_type == RustType.RegularEnum:
        discriminant = valobj.GetChildAtIndex(0).GetChildAtIndex(0).GetValueAsUnsigned()
        return synthetic_lookup(valobj.GetChildAtIndex(discriminant), _dict)
    if rust_type == RustType.SingletonEnum:
        return synthetic_lookup(valobj.GetChildAtIndex(0), _dict)
    if rust_type == RustType.Enum:
        # this little trick lets us treat `synthetic_lookup` as a "recognizer function" for the enum
        # summary providers, reducing the number of lookups we have to do. This is a huge time save
        # because there's no way (via type name) to recognize sum-type enums on `*-gnu` targets. The
        # alternative would be to shove every single type through `summary_lookup`, which is
        # incredibly wasteful. Once these scripts are updated for LLDB 19.0 and we can use
        # `--recognizer-function`, this hack will only be needed for backwards compatibility.
        summary: lldb.SBTypeSummary = valobj.GetTypeSummary()
        if (
            summary.summary_data is None
            or summary.summary_data.strip()
            != "lldb_lookup.ClangEncodedEnumSummaryProvider(valobj,internal_dict)"
        ):
            sb_summary = lldb.SBTypeSummary().CreateWithFunctionName(
                MOD_PREFIX + ClangEncodedEnumSummaryProvider.__name__
            )
            sb_summary.SetOptions(DEFAULT_TYPE_OPTIONS)

            RUST_CATEGORY.AddTypeSummary(
                lldb.SBTypeNameSpecifier(valobj.GetTypeName()),
                sb_summary,
            )

        return ClangEncodedEnumProvider(valobj, _dict)

    return DefaultSyntheticProvider(valobj, _dict)

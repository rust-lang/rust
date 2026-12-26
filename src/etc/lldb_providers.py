from __future__ import annotations

import sys
from collections.abc import Sequence
from enum import Flag, auto
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Dict,
    Final,
    Generator,
    List,
    Optional,
    Tuple,
)
from weakref import WeakValueDictionary

from lldb import (
    SBData,
    SBError,
    SBTarget,
    SBType,
    SBValue,
    eBasicTypeChar32,
    eBasicTypeDouble,
    eBasicTypeFloat,
    eBasicTypeHalf,
    eBasicTypeLong,
    eBasicTypeLongLong,
    eBasicTypeShort,
    eBasicTypeSignedChar,
    eBasicTypeUnsignedChar,
    eBasicTypeUnsignedLong,
    eBasicTypeUnsignedLongLong,
    eBasicTypeUnsignedShort,
    eFormatChar,
)
from rust_types import is_tuple_fields

if TYPE_CHECKING:
    from lldb import SBProcess, SBTarget

# from lldb.formatters import Logger

####################################################################################################
# This file contains two kinds of pretty-printers: summary and synthetic.
#
# Important classes from LLDB module:
#   SBValue: the value of a variable, a register, or an expression
#   SBType:  the data type; each SBValue has a corresponding SBType
#
# Summary provider is a function with the type `(SBValue, dict) -> str`.
#   The first parameter is the object encapsulating the actual variable being displayed;
#   The second parameter is an internal support parameter used by LLDB, and you should not touch it.
#
# Synthetic children is the way to provide a children-based representation of the object's value.
# Synthetic provider is a class that implements the following interface:
#
#     class SyntheticChildrenProvider:
#         def __init__(self, SBValue, dict)
#         def num_children(self)
#         def get_child_index(self, str)
#         def get_child_at_index(self, int)
#         def update(self)
#         def has_children(self)
#         def get_value(self)
#
#
# You can find more information and examples here:
#   1. https://lldb.llvm.org/varformats.html
#   2. https://lldb.llvm.org/use/python-reference.html
#   3. https://github.com/llvm/llvm-project/blob/llvmorg-8.0.1/lldb/www/python_reference/lldb.formatters.cpp-pysrc.html
#   4. https://github.com/llvm-mirror/lldb/tree/master/examples/summaries/cocoa
####################################################################################################

PY3 = sys.version_info[0] == 3


class LLDBFeature(Flag):
    """Used to track which features we rely on and whether or not we can access them. The global
    `lldb_providers.FEATURE_FLAGS` is initialized in `lldb_lookup.__lldb_init_module` and is
    expected not to change after that point.

    This is used rather than `debugger.GetVersionString` because Apple's fork of LLDB (used for
    xcode) uses a non-standard versioning scheme that has no relation to LLVM's.
    """

    StaticFields = auto()
    """Added in LLDB 18. Adds functions to `SBType` the inspection of a struct's static fields."""
    TypeRecognizers = auto()
    """Added in LLDB 19. Callback-based type matching for synthetic/summary providers."""
    Float128 = auto()
    """Added in LLDB 22.1. Adds builtin support for Float 128's, including an `eBasicTypeFloat128`,
    a formatter, and handlers in `TypeSystemClang`"""
    GetParent = auto()
    """Added in LLDB 23.1. Adds `SBValue.GetParent`, which retrieves the `SBValue` that the caller
    originates from. Useful when a child object must be modified/styled based on information only
    available to is parent e.g. unsized array types that must determine their length via the parent
    wide pointer value."""
    ProviderDecorator = auto()
    """Added in LLDB 23.1. Adds `@lldb.summary` and `@lldb.synthetic`, which can automatically
    register decorated providers. At time of writing, we do not use this feature for the following
    reasons:

    1. backwards compatibility
    2. to maintain more strict control over the order in which providers are loaded"""
    PerObjectSynthetics = auto()
    """Currently only available in prerelease. Adds:

    * `SBValue.SetTypeSynthetic` - allows synthetic providers to override their children's synthetic
    provider without overriding the synthetic provider of all objects with that share a type name.
    * `SBValue.GetTypeSyntheticImplementation` - retrieves the *instance* of the synthetic provider
    associated with that variable. This allows us to easily inspect the state of a parent/child
    and use it to make decisions about the current object without needing to redo work. It is worth
    noting that this can be achieved backwards-compatibly (though less elegantly) by using a global
    `weakref.WeakValueDictionary`, with the keys being `SBValue.GetID()` (which are unique per
    session) and the values being the provider instance."""


def detect_features() -> LLDBFeature:
    import lldb

    features = LLDBFeature(0)

    # Most feature checks should be possible via simple "does this API exist at all" checks.
    if getattr(lldb.SBType, "GetStaticFieldWithName", None) is not None:
        features |= LLDBFeature.StaticFields
    if getattr(lldb, "eFormatterMatchCallback", None) is not None:
        features |= LLDBFeature.TypeRecognizers
    if getattr(lldb, "eBasicTypeFloat128", None) is not None:
        features |= LLDBFeature.Float128
    if getattr(lldb.SBValue, "GetParent", None) is not None:
        features |= LLDBFeature.GetParent
    if getattr(lldb, "summary", None) is not None:
        features |= LLDBFeature.ProviderDecorator
    if getattr(lldb.SBValue, "SetTypeSynthetic", None) is not None:
        features |= LLDBFeature.PerObjectSynthetics

    return features


FEATURE_FLAGS: LLDBFeature = detect_features()


class LLDBOpaque:
    """
    An marker type for use in type hints to denote LLDB bookkeeping variables. Values marked with
    this type should never be used except when passing as an argument to an LLDB function.
    """


class ValueBuilder:
    def __init__(self, valobj: SBValue):
        self.valobj = valobj
        process = valobj.GetProcess()
        self.endianness = process.GetByteOrder()
        self.pointer_size = process.GetAddressByteSize()

    def from_int(self, name: str, value: int) -> SBValue:
        type = self.valobj.GetType().GetBasicType(eBasicTypeLong)
        data = SBData.CreateDataFromSInt64Array(
            self.endianness,
            self.pointer_size,
            [value],
        )
        return self.valobj.CreateValueFromData(name, data, type)

    def from_uint(self, name: str, value: int) -> SBValue:
        type = self.valobj.GetType().GetBasicType(eBasicTypeUnsignedLong)
        data = SBData.CreateDataFromUInt64Array(
            self.endianness,
            self.pointer_size,
            [value],
        )
        return self.valobj.CreateValueFromData(name, data, type)


# Gets the raw pointer out of a `NonNull` or a wrapper struct with a
# `pointer: NonNull` field (with that exact name)
def unwrap_non_null_or_wrapper(ptr: SBValue) -> SBValue:
    # BACKCOMPAT: rust 1.32
    # https://github.com/rust-lang/rust/commit/7a0911528058e87d22ea305695f4047572c5e067
    # BACKCOMPAT: rust 1.60
    # https://github.com/rust-lang/rust/commit/2a91eeac1a2d27dd3de1bf55515d765da20fd86f
    ptr = ptr.GetChildMemberWithName("pointer")
    return ptr if ptr.TypeIsPointerType() else ptr.GetChildAtIndex(0)


class DefaultSyntheticProvider:
    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        # logger = Logger.Logger()
        # logger >> "Default synthetic provider for " + str(valobj.GetName())
        self.valobj = valobj
        self.is_ptr = valobj.GetType().IsPointerType()

    def num_children(self) -> int:
        return self.valobj.GetNumChildren()

    def get_child_index(self, name: str) -> int:
        return self.valobj.GetIndexOfChildWithName(name)

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return self.valobj.GetChildAtIndex(index)

    def update(self):
        pass

    def has_children(self) -> bool:
        return self.valobj.MightHaveChildren()

    def get_value(self):
        return self.valobj.value


class EmptySyntheticProvider:
    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        # logger = Logger.Logger()
        # logger >> "[EmptySyntheticProvider] for " + str(valobj.GetName())
        self.valobj = valobj

    def num_children(self) -> int:
        return 0

    def get_child_index(self, name: str) -> int:
        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return None

    def update(self):
        pass

    def has_children(self) -> bool:
        return False


MSVC_STR_NAMES: List[str] = [
    "ref$<str$>",
    "ref_mut$<str$>",
    "ptr_const$<str$>",
    "ptr_mut$<str$>",
]


def get_template_args(type_name: str) -> Generator[str, None, None]:
    """
    Takes a type name `T<A, tuple$<B, C>, D>` and returns a list of its generic args
    `["A", "tuple$<B, C>", "D"]`.

    Always returns an empty generator for `&str`, `&mut str`, `*const str`, and `*mut str`

    Strips off `enum2$<>` wrapper from enum types before checking for template args

    String-based replacement for LLDB's `SBType.template_args`, as LLDB is currently unable to
    populate this field for targets with PDB debug info. Also useful for manually altering the type
    name of generics (e.g. `Vec<ref$<str$> >` -> `Vec<&str>`).

    Each element of the returned list can be looked up for its `SBType` value via
    `SBTarget.FindFirstType()`
    """
    if type_name in MSVC_STR_NAMES:
        return

    if type_name.startswith(("enum2$<", "slice2$<")):
        # remove the prefix and the trailing ">"
        type_name = type_name.split("<", 1)[0][:-1].strip()

    level = 0
    start = 0
    for i, c in enumerate(type_name):
        if c == "<":
            level += 1
            if level == 1:
                start = i + 1
        elif c == ">":
            level -= 1
            if level == 0:
                yield type_name[start:i].strip()
        elif c == "," and level == 1:
            yield type_name[start:i].strip()
            start = i + 1


MSVC_PTR_PREFIX = ("ref$<", "ref_mut$<", "ptr_const$<", "ptr_mut$<")

PRIMITIVE_TYPES: Dict[str, int] = {
    "u8": eBasicTypeUnsignedChar,
    "u16": eBasicTypeUnsignedShort,
    "u32": eBasicTypeUnsignedLong,
    "u64": eBasicTypeUnsignedLongLong,
    "i8": eBasicTypeSignedChar,
    "i16": eBasicTypeShort,
    "i32": eBasicTypeLong,
    "i64": eBasicTypeLongLong,
    "f16": eBasicTypeHalf,
    "f32": eBasicTypeFloat,
    "f64": eBasicTypeDouble,
    "char": eBasicTypeChar32,
}


def resolve_msvc_template_arg(arg_name: str, target: SBTarget) -> SBType:
    """
    RECURSIVE when arrays or references are nested (e.g. `ref$<ref$<u8> >`, `array$<ref$<u8> >`)

    Takes the template arg's name (likely from `get_template_args`) and finds/creates its
    corresponding SBType.

    For non-reference/pointer/array types this is identical to calling
    `target.FindFirstType(arg_name)`

    LLDB internally interprets refs, pointers, and arrays C-style (`&u8` -> `u8 *`,
    `*const u8` -> `u8 *`, `[u8; 5]` -> `u8 [5]`). Looking up these names still doesn't work in the
    current version of LLDB, so instead the types are generated via `base_type.GetPointerType()` and
    `base_type.GetArrayType()`, which bypass the PDB file and ask clang directly for the type node.
    """

    result = target.FindFirstType(arg_name)

    if result.IsValid():
        return result

    if arg_name in MSVC_STR_NAMES:
        return target.FindFirstType(arg_name)

    # As of LLDB 22, finding primitives based on `FindFirstType` with their rust name no longer
    # works. Instead, we can look them up by their `eBasicType` equivalent. For usize and isize,
    # we convert them to their bit-sized counterpart before the lookup
    if arg_name == "isize" or arg_name == "usize":
        equivalent = f"{arg_name[0]}{target.GetAddressByteSize() * 8}"
        return target.GetBasicType(PRIMITIVE_TYPES[equivalent])

    if (basic_type := PRIMITIVE_TYPES.get(arg_name)) is not None:
        return target.GetBasicType(basic_type)

    if arg_name == "f128" and LLDBFeature.Float128 in FEATURE_FLAGS:
        from lldb import eBasicTypeFloat128

        return target.GetBasicType(eBasicTypeFloat128)

    for prefix in MSVC_PTR_PREFIX:
        if arg_name.startswith(prefix):
            arg_name = arg_name[len(prefix) : -1].strip()

            result = resolve_msvc_template_arg(arg_name, target)
            return result.GetPointerType()

    if arg_name.startswith("slice2$<"):
        arg_name = arg_name[len("slice2$<") : -1].strip()
        return resolve_msvc_template_arg(arg_name, target)

    if arg_name.startswith("array$<"):
        template_args = get_template_args(arg_name)

        element_name = next(template_args)
        length = next(template_args)

        result = resolve_msvc_template_arg(element_name, target)

        return result.GetArrayType(int(length))

    return result


def get_generic_at_index(valobj: SBValue, idx: int) -> SBType:
    """
    Emulates the behavior of `SBType.GetTemplateArgumentType`, but abstracts over the differences
    between DWARF and PDB template arg handling. Fallback methods are used to acquire the template
    arg if any step fails.

    Returns an invalid `SBType` if all fallbacks fail.
    """

    ty = valobj.GetType()

    generic = ty.GetTemplateArgumentType(0)

    if generic.IsValid():
        return generic

    # Likely dealing with PDB debug info. Since PDB can't represent generics, we attempt to pull
    # the type from the artificial nested type.
    generic = ty.FindDirectNestedType(f"__rustc_generic_arg_{idx}")

    if generic.IsValid():
        return generic

    # It's possible this was compiled for a version of Rust prior to when we started outputting the
    # artifical static, so we can try looking the generic up by type name.
    arg_name = next(get_template_args(ty.GetName()))

    if arg_name is None:
        return SBType()

    return resolve_msvc_template_arg(arg_name, valobj.GetTarget())


def StructSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    # structs need the field name before the field value
    output = (
        f"{valobj.GetChildAtIndex(i).GetName()}:{child}"
        for i, child in enumerate(aggregate_field_summary(valobj, _dict))
    )

    return "{" + ", ".join(output) + "}"


def TupleSummaryProvider(valobj: SBValue, _dict: LLDBOpaque):
    return "(" + ", ".join(aggregate_field_summary(valobj, _dict)) + ")"


def aggregate_field_summary(valobj: SBValue, _dict) -> Generator[str, None, None]:
    for i in range(valobj.GetNumChildren()):
        child: SBValue = valobj.GetChildAtIndex(i)
        summary = child.summary
        if summary is None:
            summary = child.value
            if summary is None:
                if is_tuple_fields(child.GetType().fields):
                    summary = TupleSummaryProvider(child, _dict)
                else:
                    summary = StructSummaryProvider(child, _dict)
        yield summary


def SizeSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    return "size=" + str(valobj.GetNumChildren())


def read_string(
    process: SBProcess, address: int, length: int, error: Optional[SBError] = None
) -> str:
    """Reads a string from running process's memory. If `error` is passed in, it will be passed
    to the `SBProcess.ReadMemory` call, and will reflect any errors after the function is called.

    If any error or exception occurs, a placeholder byte array of the form "<error: [reason]>" will
    be returned instead."""

    truncated = 0
    # LLDB can sometimes read garbage values for the length of strings due to niche optimization +
    # one of several bugs regarding how LLDB handles discriminant values from DWARF debug info. This
    # can result in attempted reads in sizes upwards of several thousand petabytes. To help prevent
    # the debugger from hard-crashing or eating all the OS's RAM, we defer to LLDB's setting
    max_len = (
        process.GetTarget()
        .GetDebugger()
        .GetSetting("target.max-string-summary-length")
        .GetIntegerValue(fail_value=1024)  # fall-back to LLDB default
    )
    if length > max_len:
        truncated = length - max_len
        length = max_len

    if error is None:
        error = SBError()
    try:
        data = process.ReadMemory(address, length, error)
        if error.Success():
            output = f"\"{data.decode('utf-8', 'replace')}\""
            if truncated > 0:
                output += f" <summary truncated by {truncated} bytes>"

            return output
        else:
            return f"<error: {error.GetCString()}>"
    except Exception as e:
        print(f"Unable to generate String summary: {e.__cause__}")
        return "<error: Unable to read memory>"


def StdStringSummaryProvider(valobj: SBValue, dict: LLDBOpaque):
    inner_vec = (
        valobj.GetNonSyntheticValue()
        .GetChildMemberWithName("vec")
        .GetNonSyntheticValue()
    )

    pointer = unwrap_non_null_or_wrapper(
        inner_vec.GetChildMemberWithName("buf")
        .GetChildMemberWithName("inner")
        .GetChildMemberWithName("ptr")
    )

    length = inner_vec.GetChildMemberWithName("len").GetValueAsUnsigned()
    capacity = (
        inner_vec.GetChildMemberWithName("buf")
        .GetChildMemberWithName("cap")
        .GetValueAsUnsigned()
    )

    if length <= 0:
        return '""'

    no_hi_bit_max: int = 1 << ((pointer.GetByteSize() * 8) - 1)
    # technically length isn't a NoHighBit<usize>, but length should always be <= capacity
    if length >= no_hi_bit_max or capacity >= no_hi_bit_max:
        return "<error: invalid len/capacity>"
    if pointer.GetValueAsUnsigned() == 0:
        return "<error: String pointer is null>"

    process = pointer.GetProcess()

    return read_string(process, pointer.GetValueAsAddress(), length)


def StdOsStringSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    inner_vec = valobj.GetNonSyntheticValue().GetChildAtIndex(0).GetChildAtIndex(0)

    is_windows = inner_vec.GetTypeName().endswith("Wtf8Buf")

    if is_windows:
        inner_vec = inner_vec.GetChildAtIndex(0)

    pointer = unwrap_non_null_or_wrapper(
        inner_vec.GetChildMemberWithName("buf")
        .GetChildMemberWithName("inner")
        .GetChildMemberWithName("ptr")
    )

    length = inner_vec.GetChildMemberWithName("len").GetValueAsUnsigned()
    capacity = (
        inner_vec.GetChildMemberWithName("buf")
        .GetChildMemberWithName("cap")
        .GetValueAsUnsigned()
    )

    if length <= 0:
        return '""'

    no_hi_bit_max: int = 1 << ((pointer.GetByteSize() * 8) - 1)
    # technically length isn't a NoHighBit<usize>, but length should always be <= capacity
    if length >= no_hi_bit_max or capacity >= no_hi_bit_max:
        return "<error: invalid len/capacity>"
    if pointer.GetValueAsUnsigned() == 0:
        return "<error: OsString pointer is null>"

    process = pointer.GetProcess()

    return read_string(process, pointer.GetValueAsAddress(), length)


def StdStrSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    # logger = Logger.Logger()
    # logger >> "[StdStrSummaryProvider] for " + str(valobj.GetName())

    # the code below assumes non-synthetic value, this makes sure the assumption holds
    valobj = valobj.GetNonSyntheticValue()

    length = valobj.GetChildMemberWithName("length").GetValueAsUnsigned()
    if length == 0:
        return '""'

    data_ptr = valobj.GetChildMemberWithName("data_ptr")

    start = data_ptr.GetValueAsUnsigned()
    process = data_ptr.GetProcess()

    return read_string(process, start, length)


def StdPathBufSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    # logger = Logger.Logger()
    # logger >> "[StdPathBufSummaryProvider] for " + str(valobj.GetName())
    return StdOsStringSummaryProvider(valobj.GetChildMemberWithName("inner"), _dict)


def StdPathSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    # logger = Logger.Logger()
    # logger >> "[StdPathSummaryProvider] for " + str(valobj.GetName())
    length = valobj.GetChildMemberWithName("length").GetValueAsUnsigned()
    if length == 0:
        return '""'

    data_ptr = valobj.GetChildMemberWithName("data_ptr")

    start = data_ptr.GetValueAsUnsigned()
    process = data_ptr.GetProcess()

    return read_string(process, start, length)


def f16SummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    return (
        valobj.GetChildAtIndex(0)
        .Cast(valobj.GetTarget().GetBasicType(eBasicTypeHalf))
        .GetValue()
    )


def f128SummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    from lldb import eBasicTypeFloat128

    return valobj.Cast(valobj.GetTarget().GetBasicType(eBasicTypeFloat128)).GetValue()


def sequence_formatter(output: str, valobj: SBValue, _dict: LLDBOpaque):
    length: int = valobj.GetNumChildren()

    if length == 0:
        return output

    long: bool = False
    for i in range(length):
        if len(output) > 32:
            long = True
            break

        child: SBValue = valobj.GetChildAtIndex(i)

        summary = child.summary
        if summary is None:
            summary = child.value
            if summary is None:
                summary = "{...}"
        output += f"{summary}, "
    if long:
        output = f"(len: {length}) " + output + "..."
    else:
        output = output[:-2]

    return output


class StructSyntheticProvider:
    """Pretty-printer for structs and struct enum variants"""

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, is_variant: bool = False):
        # logger = Logger.Logger()
        self.valobj = valobj
        self.is_variant = is_variant
        self.type = valobj.GetType()
        self.fields = {}

        if is_variant:
            self.fields_count = self.type.GetNumberOfFields() - 1
            real_fields = self.type.fields[1:]
        else:
            self.fields_count = self.type.GetNumberOfFields()
            real_fields = self.type.fields

        for number, field in enumerate(real_fields):
            self.fields[field.name] = number

    def num_children(self) -> int:
        return self.fields_count

    def get_child_index(self, name: str) -> int:
        return self.fields.get(name, -1)

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if self.is_variant:
            field = self.type.GetFieldAtIndex(index + 1)
        else:
            field = self.type.GetFieldAtIndex(index)
        return self.valobj.GetChildMemberWithName(field.name)

    def update(self):
        # type: () -> None
        pass

    def has_children(self) -> bool:
        return True


class StdStringSyntheticProvider:
    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        ptr_size = valobj.GetTarget().GetAddressByteSize() * 8
        self.no_hi_bit_max = 1 << (ptr_size - 1)

        self.element_type = valobj.GetType().GetBasicType(eBasicTypeUnsignedChar)

        self.update()

    def update(self):
        inner_vec = self.valobj.GetChildMemberWithName("vec").GetNonSyntheticValue()
        self.data_ptr = unwrap_non_null_or_wrapper(
            inner_vec.GetChildMemberWithName("buf")
            .GetChildMemberWithName("inner")
            .GetChildMemberWithName("ptr")
        )

        self.capacity = (
            inner_vec.GetChildMemberWithName("buf")
            .GetChildMemberWithName("cap")
            .GetValueAsUnsigned()
        )

        # As of 4/18/2026, LLDB cannot accurately determine the difference between Some("") and None
        # this just makes sure we're not trying to access data when the string is clearly in an
        # invalid state.
        if (
            self.capacity >= self.no_hi_bit_max
            or self.data_ptr.GetValueAsUnsigned() == 0
        ):
            self.capacity = 0
            self.length = 0
        else:
            self.length = inner_vec.GetChildMemberWithName("len").GetValueAsUnsigned()

    def has_children(self) -> bool:
        return True

    def num_children(self) -> int:
        return self.length

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)

        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if not 0 <= index < self.length:
            return None
        start = self.data_ptr.GetValueAsUnsigned()
        address = start + index
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.element_type
        )
        element.SetFormat(eFormatChar)
        return element


class MSVCStrSyntheticProvider:
    _name_map: ClassVar[Dict[str, str]] = {
        "ref$<str$>": "&str",
        "ref_mut$<str$>": "&mut str",
        "ptr_const$<str$>": "*const str",
        "ptr_mut$<str$>": "*mut str",
    }
    __slots__ = ("data_ptr", "length", "type_name", "valobj")

    @staticmethod
    def _normalize_type_name(name: str):
        if (type_name := MSVCStrSyntheticProvider._name_map.get(name)) is not None:
            return type_name
        # we use `startswith` instead of an exact match because we don't know for sure which
        # allocator is being used
        elif name.startswith("alloc::boxed::Box<str$"):
            return "Box<str>"
        else:
            return name

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        self.type_name = self._normalize_type_name(self.valobj.GetTypeName())
        self.update()

    def update(self):
        self.data_ptr = self.valobj.GetChildMemberWithName("data_ptr")
        self.length = self.valobj.GetChildMemberWithName("length").GetValueAsUnsigned()

    def has_children(self) -> bool:
        return True

    def num_children(self) -> int:
        return self.length

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)

        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if not 0 <= index < self.length:
            return None
        start = self.data_ptr.GetValueAsUnsigned()
        address = start + index
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.data_ptr.GetType().GetPointeeType()
        )

        element.SetFormat(eFormatChar)

        return element

    def get_type_name(self):
        return self.type_name


class EnumLayout:
    exact_variants: Dict[int, Tuple[int, str]]
    """
    A dict of `discriminant: (variant_index, variant_name)`
    """

    # I'm like 95% sure there can only ever be 1 range variant, but the niche enum generation is a
    # bit obtuse so just to be safe, we'll store them as if there can be more than one
    range_variants: Sequence[Tuple[int, str, Optional[range]]]
    """
    A sequence of `(variant_index, variant_name, discriminant)` tuples. `discriminant` comes in 2
    varieties:
        1. `range` - discr must be within range, note that `start` can be greater than `end`, in
        which case a discr match is `discr <= end or discr >= start`

        2. `None` - is matched when no other variant matches
    """

    __slots__ = ("exact_variants", "range_variants")

    def __init__(self, ty: SBType, target: SBTarget):
        self.exact_variants = {}
        self.range_variants = []
        if ty.GetName().startswith("enum2$<"):
            self.variants_from_msvc(ty, target)
        else:
            self.variants_from_gnu(ty)

    def get_variant_idx_and_name(self, tag: int) -> Optional[Tuple[int, str]]:
        if (result := self.exact_variants.get(tag)) is not None:
            return result

        for variant in self.range_variants:
            discr = variant[2]
            if discr is None:  # for non-msvc targets
                return variant[:-1]

            # Discriminants are implemented via `WrappingRange` in Rust, which is an
            # *inclusive range* (e.g. 0..=n). If `start` is greater than `end`, the range
            # wraps.
            if discr.start <= discr.stop:
                if discr.start <= tag <= discr.stop:
                    return variant[:-1]
            elif tag >= discr.start or tag <= discr.stop:
                return variant[:-1]

        return None

    def get_idx_of_variant_with_discr(self) -> Optional[int]:
        """Useful for GNU enums, which only have a `$discr$` field on variants with exact values"""
        if len(self.exact_variants) != 0:
            return next(iter(self.exact_variants.values()))[0]
        else:
            return None

    def variants_from_gnu(self, ty: SBType):
        all_variants = ty.GetFieldAtIndex(0).GetType()

        range_variants = []

        for i, field in enumerate(all_variants.fields):
            name = field.GetName()

            # Shouldn't ever happen, but better safe than sorry
            if not name.startswith("$variant$"):
                continue

            discr_str = name[len("$variant$") :]

            variant_name = field.GetType().GetName()
            if variant_name.endswith("$Variant"):
                # trim off path and "$Variant"
                variant_name = variant_name.rsplit("::", 1)[1][: -len("$Variant")]

            if len(discr_str) == 0:
                # variant has no discriminant, so it must be the range variant.
                # There should only ever be one of these, but we put them in a
                # list just to be safe.
                range_variants.append((i, variant_name, None))
            else:
                discr = int(discr_str)
                self.exact_variants[discr] = (i, variant_name)

        self.range_variants = tuple(range_variants)

    def variants_from_msvc(self, ty: SBType, target: SBTarget):
        field_count: int = ty.GetNumberOfFields()

        # single variant enums output the `tag` field as a static instead of a field
        # See: compiler/rustc_codegen_llvm/src/debuginfo/metadata/enums/cpp_like.rs
        # `build_single_variant_union_fields`
        if field_count == 1:
            # `GetConstantValue` doesn't work here because this tag value isn't `const` qualified.
            # There's only one variant though, so no trouble pulling the name from the enum type.
            name = ty.GetStaticFieldWithName("tag").GetType().GetEnumMembers()[0].name
            self.range_variants = ((0, name, None),)
            return

        # at time of writing (Nov 2026), `tag` is ALWAYS the last field.
        # for 128 bit enums, the final field is an anonymous struct w/ no field name:
        # ```
        # (lldb) script lldb.frame.var("big_discr").GetType().GetFieldAtIndex(2)
        # +0: (struct  {
        #     unsigned long long tag128_lo;
        #     unsigned long long tag128_hi;
        # }) (null)
        # ```
        # We can use the absence of a name on that field to check
        # if we need to process 128-bit discrs
        is_128bit = ty.GetFieldAtIndex(ty.GetNumberOfFields() - 1).GetName() is None
        range_variants = []

        for i in range(ty.GetNumberOfFields() - 1):
            field = ty.GetFieldAtIndex(i)
            variant = field.GetType()

            if is_128bit:
                discr = EnumLayout.msvc_discr_128(variant, target)
            else:
                discr = EnumLayout.msvc_discr(variant, target)

            name = (
                variant.GetStaticFieldWithName("NAME")
                .GetConstantValue(target)
                .GetValue()
            )

            if isinstance(discr, int):
                self.exact_variants[discr] = (i, name)
            else:
                range_variants.append((i, name, discr))

        self.range_variants = tuple(range_variants)

    @staticmethod
    def msvc_discr(ty: SBType, target: SBTarget) -> int | range:
        if (discr := ty.GetStaticFieldWithName("DISCR_EXACT")).IsValid():
            return discr.GetConstantValue(target).GetValueAsUnsigned()

        start = (
            ty.GetStaticFieldWithName("DISCR_BEGIN")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )
        end = (
            ty.GetStaticFieldWithName("DISCR_END")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )

        return range(start, end)

    @staticmethod
    def msvc_discr_128(ty: SBType, target: SBTarget) -> int | range:
        if (lo := ty.GetStaticFieldWithName("DISCR128_EXACT_LO")).IsValid():
            hi = ty.GetStaticFieldWithName("DISCR128_EXACT_HI")

            return (
                hi.GetConstantValue(target).GetValueAsUnsigned() << 64
            ) | lo.GetConstantValue(target).GetValueAsUnsigned()

        start_hi = (
            ty.GetStaticFieldWithName("DISCR128_BEGIN_HI")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )
        start_lo = (
            ty.GetStaticFieldWithName("DISCR128_BEGIN_LO")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )

        end_hi = (
            ty.GetStaticFieldWithName("DISCR128_END_HI")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )
        end_lo = (
            ty.GetStaticFieldWithName("DISCR128_END_LO")
            .GetConstantValue(target)
            .GetValueAsUnsigned()
        )

        start = (start_hi << 64) | start_lo
        end = (end_hi << 64) | end_lo

        return range(start, end)


class EnumLayoutCache:
    # Caching without 1. offering outdated info and 2. becoming a memory leak is somewhat difficult.
    # I'm going to describe a bunch of different options and their tradeoffs so that nobody wastes
    # their time investigating them again, so bear with me.
    #
    # The major issues are:
    #   * What can we use as a top-level key?
    #   * If the user recompiles and relaunches the application without closing LLDB, how can we
    # ensure that the outdated entries are removed?
    #
    # While the second point isn't a super common usecase of LLDB, we don't want to throw it under
    # the bus.
    #
    # SBType
    # Using SBType as the key is difficult. SBType does not have a `GetID()`. `id(ty)` also doesn't
    # work because LLDB creates a new python object each time a type is asked for, even if it's the
    # same underlying type. `SBType` isn't hashable either. One option is to use `str(type)`, since
    # that dumps the full type layout. Unfortunately, the way LLDB process PDB debuginfo can result
    # in strange handling of types with identical fully qualified paths (e.g. if 2 dependencies
    # depend on 2 different versions of the same crate), so the layout isn't guaranteed to be unique
    # either.
    #
    # SBModule
    # Since the enum debuginfo is "artificial", `.GetModule` often returns an
    # invalid module, so we aren't always able to use that UUID.
    #
    # SBTarget
    # `SBTarget.GetID` exists, but I don't think a recompiled target counts as a "new" target w.r.t.
    # this ID.
    #
    # SBProcess
    # `SBProcess.GetUniqueID` is pretty reliable. This isn't the OS process ID, it's a unique int
    # within LLDB itself. Since it's just an int, it's fast to use as a key, but also ends up
    # not using info that doesn't change from launch-to-launch.
    #
    # SBValue.GetOpaqueType
    # This function returns the underlying `clang::QualType *` that LLDB's `TypeSystemClang` uses to
    # represent parsed types. It's still wrapped in a SWIG object, so we can't use `id()` but
    # `int()` conversion is allowed, and returns the address of the raw pointer inside. AFAICT, this
    # address is stable between invocations and compares as equal between different SBValue objects
    # of the same type. We can't guarantee that the address won't be recycled if the `QualType` is
    # ever deallocated though.
    #
    # So, all things considered, the safest option is probably the type name +
    # `SBValue.GetOpaqueType`, with `SBProcess.GetUniqueID` on the top level as a small safety
    # precaution (and to prevent e.g. lldb running in server-mode from slowly accumulating more and
    # more memory as more processes are debugged).

    # We have to be somewhat careful to ensure that running multiple processes at once doesn't cause
    # constant cache thrashing. Again, not super common, but something to be careful of. 8 was
    # chosen somewhat arbitrarily, so this can be changed if it causes issues.
    MAX_CACHE_SIZE: Final[int] = 8
    cache: ClassVar[Dict[int, Dict[Tuple[str, int], EnumLayout]]] = {}

    @classmethod
    def layout_for_valobj(cls, valobj: SBValue) -> EnumLayout:
        uid = valobj.GetProcess().GetUniqueID()
        if uid not in cls.cache:
            if len(cls.cache) >= cls.MAX_CACHE_SIZE:
                # Evict the oldest process
                del cls.cache[next(iter(cls.cache))]

            EnumLayoutCache.cache[uid] = {}

        process = cls.cache[uid]

        qualtype_ptr_addr = int(valobj.GetOpaqueType())
        type_name = valobj.GetType().GetName()

        if (layout := process.get((type_name, qualtype_ptr_addr))) is not None:
            return layout

        layout = EnumLayout(valobj.GetType(), valobj.GetTarget())
        process[(type_name, qualtype_ptr_addr)] = layout
        return layout


class ClangEncodedEnumProvider:
    """Pretty-printer for 'clang-encoded' enums support implemented in LLDB"""

    valobj: SBValue
    value: SBValue
    layout: EnumLayout

    DISCRIMINANT_MEMBER_NAME = "$discr$"
    VALUE_MEMBER_NAME = "value"

    __slots__ = ("layout", "valobj", "value")

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        self.layout = EnumLayoutCache.layout_for_valobj(valobj)
        self.update()

    def has_children(self) -> bool:
        return self.value.MightHaveChildren()

    def num_children(self) -> int:
        return self.value.GetNumChildren()

    def get_child_index(self, name: str) -> int:
        return self.value.GetIndexOfChildWithName(name)

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return self.value.GetChildAtIndex(index)

    def update(self):
        all_variants = self.valobj.GetChildAtIndex(0)
        # since LLDB decodes it into a tagged union, the `discr` field should be identical
        # regardless of which exact-variant we pick. As such, we just use the first one available,
        # and default to the 0th variant if there are no exact variants.
        variant_idx = self.layout.get_idx_of_variant_with_discr()

        if variant_idx is None:
            variant_idx = 0

        discr_valobj = all_variants.GetChildAtIndex(variant_idx).GetChildMemberWithName(
            ClangEncodedEnumProvider.DISCRIMINANT_MEMBER_NAME
        )

        if not discr_valobj.IsValid():
            # If `$discr$` isn't a valid child, this is almost certainly a single-variant enum. If
            # it isn't, we default to treating this as a transparent wrapper around all variants.
            self.value = all_variants.GetChildAtIndex(0).GetChildMemberWithName(
                ClangEncodedEnumProvider.VALUE_MEMBER_NAME
            )

            if not self.value.IsValid():
                self.value = all_variants
                return
        else:
            discr = discr_valobj.GetValueAsUnsigned()
            result = self.layout.get_variant_idx_and_name(discr)

            if result is None:
                # same as an invalid discr: if we can't find a match, just
                # act as a transparent wrapper
                self.value = all_variants
                return

            self.value = all_variants.GetChildAtIndex(result[0]).GetChildMemberWithName(
                ClangEncodedEnumProvider.VALUE_MEMBER_NAME
            )

        if (synth := self.value.GetSyntheticValue()).IsValid():
            self.value = synth


def ClangEncodedEnumSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    if valobj.TypeIsPointerType():
        valobj = valobj.Dereference()

    non_synth = valobj.GetNonSyntheticValue()

    layout = EnumLayoutCache.layout_for_valobj(non_synth)

    variant_idx = layout.get_idx_of_variant_with_discr()
    if variant_idx is None:
        variant_idx = 0

    discr_valobj = (
        non_synth.GetChildAtIndex(0)
        .GetChildAtIndex(variant_idx)
        .GetChildMemberWithName(ClangEncodedEnumProvider.DISCRIMINANT_MEMBER_NAME)
    )

    if not discr_valobj.IsValid():
        # if `$discr$` isn't a valid child, this is probably a single-variant enum,
        # in which case we can look up the variant using any number at all.
        discr = 0
    else:
        discr = discr_valobj.GetValueAsUnsigned()

    result = layout.get_variant_idx_and_name(discr)

    if result is None:
        return StructSummaryProvider(valobj, _dict)

    if valobj.GetNumChildren() == 0:
        return result[1]

    child_name: str = valobj.GetChildAtIndex(0).GetName()
    if child_name == "0" or child_name == "__0":
        # enum variant is a tuple struct
        return result[1] + TupleSummaryProvider(valobj, _dict)
    else:
        # enum variant is a regular struct
        return result[1] + StructSummaryProvider(valobj, _dict)


class MSVCEnumSyntheticProvider:
    """
    Synthetic provider for sum-type enums on MSVC. For a detailed explanation of the internals,
    see:

    https://github.com/rust-lang/rust/blob/HEAD/compiler/rustc_codegen_llvm/src/debuginfo/metadata/enums/cpp_like.rs
    """

    valobj: SBValue
    variant: SBValue
    value: SBValue
    type_name: str
    layout: EnumLayout

    __slots__ = ("layout", "type_name", "valobj", "value", "variant")

    @staticmethod
    def _normalize_type_name(name: str) -> str:
        # remove "enum2$<", str.removeprefix() is python 3.9+
        name = name[7:]

        # MSVC misinterprets ">>" as a shift operator, so spaces are inserted by rust to
        # avoid that
        if name.endswith(" >"):
            name = name[:-2]
        elif name.endswith(">"):
            name = name[:-1]

        return name

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        # This allows the summary provider to still print something
        # even if we can't find the variant for whatever reason
        self.variant = valobj
        self.value = valobj
        self.type_name = self._normalize_type_name(self.valobj.GetTypeName())
        self.layout = EnumLayoutCache.layout_for_valobj(valobj)
        self.update()

    def update(self):
        if LLDBFeature.StaticFields not in FEATURE_FLAGS:
            # LLDB versions prior to 19.0.0 do not have the `SBTypeGetStaticField` API.
            # With current DI generation there's not a great way to provide a "best effort"
            # evaluation either, so we just return the object itself with no further
            # attempts to inspect the type information
            self.variant = self.valobj
            self.value = self.valobj
            return

        tag_val: SBValue = self.valobj.GetChildMemberWithName("tag")

        if tag_val.IsValid():
            tag: int = tag_val.GetValueAsUnsigned()
        else:  # if invalid, tag is a 128 bit value
            tag_lo: int = self.valobj.GetChildMemberWithName(
                "tag128_lo"
            ).GetValueAsUnsigned()
            tag_hi: int = self.valobj.GetChildMemberWithName(
                "tag128_hi"
            ).GetValueAsUnsigned()

            tag: int = (tag_hi << 64) | tag_lo

        result = self.layout.get_variant_idx_and_name(tag)

        if result is None:
            self.variant = self.valobj
            self.value = self.valobj
            return

        self.variant = self.valobj.GetChildAtIndex(result[0])
        self.value = self.variant.GetChildMemberWithName("value")
        if (synth := self.value.GetSyntheticValue()).IsValid():
            self.value = synth

    def num_children(self) -> int:
        return self.value.GetNumChildren()

    def get_child_index(self, name: str) -> int:
        return self.value.GetIndexOfChildWithName(name)

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return self.value.GetChildAtIndex(index)

    def has_children(self) -> bool:
        return self.value.MightHaveChildren()

    def get_type_name(self) -> str:
        return self.type_name


def MSVCEnumSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    if valobj.TypeIsPointerType():
        valobj = valobj.Dereference()

    if LLDBFeature.StaticFields not in FEATURE_FLAGS:
        # LLDB versions prior to 19 do not have the `SBTypeGetStaticField` API, and have no way
        # to determine the value based on the tag field.
        tag_val: SBValue = valobj.GetChildMemberWithName("tag")

        if tag_val.IsValid():
            tag: int = tag_val.GetValueAsUnsigned()
        else:
            tag_lo: int = valobj.GetChildMemberWithName(
                "tag128_lo"
            ).GetValueAsUnsigned()
            tag_hi: int = valobj.GetChildMemberWithName(
                "tag128_hi"
            ).GetValueAsUnsigned()

            tag: int = (tag_hi << 64) | tag_lo

        return f"{{tag = {tag}}}"

    non_synth = valobj.GetNonSyntheticValue()
    tag_val: SBValue = non_synth.GetChildMemberWithName("tag")

    if tag_val.IsValid():
        tag: int = tag_val.GetValueAsUnsigned()
    else:  # if invalid, tag is a 128 bit value
        tag_lo: int = non_synth.GetChildMemberWithName("tag128_lo").GetValueAsUnsigned()
        tag_hi: int = non_synth.GetChildMemberWithName("tag128_hi").GetValueAsUnsigned()

        tag: int = (tag_hi << 64) | tag_lo

    result = EnumLayoutCache.layout_for_valobj(non_synth).get_variant_idx_and_name(tag)

    if result is None:
        return f"{{tag = {tag}}}"

    if valobj.GetNumChildren() == 0:
        return result[1]

    child_name: str = valobj.GetChildAtIndex(0).GetName()
    if child_name == "0" or child_name == "__0":
        # enum variant is a tuple struct
        return result[1] + TupleSummaryProvider(valobj, _dict)
    else:
        # enum variant is a regular struct
        return result[1] + StructSummaryProvider(valobj, _dict)


class TupleSyntheticProvider:
    """Pretty-printer for tuples and tuple enum variants"""

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, is_variant: bool = False):
        # logger = Logger.Logger()
        self.valobj = valobj
        self.is_variant = is_variant
        self.type = valobj.GetType()

        if is_variant:
            self.size = self.type.GetNumberOfFields() - 1
        else:
            self.size = self.type.GetNumberOfFields()

    def num_children(self) -> int:
        return self.size

    def get_child_index(self, name: str) -> int:
        if name.isdigit():
            return self.valobj.GetIndexOfChildWithName(f"__{name}")
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return self.valobj.GetChildAtIndex(
            self.valobj.GetIndexOfChildWithName(f"__{index}")
        ).Clone(str(index))

    def update(self):
        pass

    def has_children(self) -> bool:
        return True


class MSVCTupleSyntheticProvider:
    __slots__ = ("type_name", "valobj")

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        type_name = self.valobj.GetTypeName()
        # remove "tuple$<" and ">", str.removeprefix and str.removesuffix require python 3.9+
        self.type_name = f"({type_name[7:-1].strip()})"

    def num_children(self) -> int:
        return self.valobj.GetNumChildren()

    def get_child_index(self, name: str) -> int:
        if name.isdigit():
            return self.valobj.GetIndexOfChildWithName(f"__{name}")
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        return self.valobj.GetChildAtIndex(
            self.valobj.GetIndexOfChildWithName(f"__{index}")
        ).Clone(str(index))

    def update(self):
        pass

    def has_children(self) -> bool:
        return self.valobj.MightHaveChildren()

    def get_type_name(self) -> str:
        return self.type_name


class StdVecSyntheticProvider:
    """Pretty-printer for alloc::vec::Vec<T>

    struct Vec<T> { buf: RawVec<T>, len: usize }
    rust 1.75: struct RawVec<T> { ptr: Unique<T>, cap: usize, ... }
    rust 1.76: struct RawVec<T> { ptr: Unique<T>, cap: Cap(usize), ... }
    rust 1.31.1: struct Unique<T: ?Sized> { pointer: NonZero<*const T>, ... }
    rust 1.33.0: struct Unique<T: ?Sized> { pointer: *const T, ... }
    rust 1.62.0: struct Unique<T: ?Sized> { pointer: NonNull<T>, ... }
    struct NonZero<T>(T)
    struct NonNull<T> { pointer: *const T }

    FIXME: This version history has been incomplete for a long time.
    Maybe either update it to reflect all the version changes,
    including addition of RawVecInner and allocators, or just delete it entirely.
    """

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        # logger = Logger.Logger()
        # logger >> "[StdVecSyntheticProvider] for " + str(valobj.GetName())
        self.valobj = valobj
        self.element_type = None
        ptr_size = valobj.GetTarget().GetAddressByteSize() * 8
        self.no_hi_bit_max = 1 << (ptr_size - 1)

        self.element_type = get_generic_at_index(valobj, 0)

        self.element_type_size = self.element_type.GetByteSize()
        self.update()

    def num_children(self) -> int:
        return self.length

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        start = self.data_ptr.GetValueAsUnsigned()
        address = start + index * self.element_type_size
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.element_type
        )
        return element

    def update(self):
        buf: SBValue = self.valobj.GetChildMemberWithName("buf")
        self.data_ptr = unwrap_non_null_or_wrapper(
            buf.GetChildMemberWithName("inner").GetChildMemberWithName("ptr")
        )

        capacity: int = buf.GetChildMemberWithName("cap").GetValueAsUnsigned()

        if capacity >= self.no_hi_bit_max or self.data_ptr.GetValueAsUnsigned() == 0:
            self.capacity = 0
            self.length = 0
        else:
            self.length = self.valobj.GetChildMemberWithName("len").GetValueAsUnsigned()

    def has_children(self) -> bool:
        return True


class StdSliceSyntheticProvider:
    __slots__ = (
        "data_ptr",
        "element_size",
        "element_type",
        "is_str",
        "length",
        "valobj",
    )

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        type_name = self.valobj.GetTypeName()
        self.is_str = type_name.startswith("alloc::boxed::Box<str") or type_name in {
            "&str",
            "&mut str",
            "*const str",
            "*mut str",
            "ref$<str>",
            "ref_mut$<str>",
            "ptr_const$<str>",
            "ptr_mut$<str>",
        }

        self.update()

        self.element_type = self.data_ptr.GetType().GetPointeeType()
        self.element_size = self.element_type.GetByteSize()

    def num_children(self) -> int:
        return self.length

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        start = self.data_ptr.GetValueAsUnsigned()
        address = start + index * self.element_size
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.element_type
        )

        if self.is_str:
            element.SetFormat(eFormatChar)
        return element

    def update(self):
        self.length = self.valobj.GetChildMemberWithName("length").GetValueAsUnsigned()
        self.data_ptr = self.valobj.GetChildMemberWithName("data_ptr")

    def has_children(self) -> bool:
        return True


class MSVCStdSliceSyntheticProvider(StdSliceSyntheticProvider):
    type_name: Optional[str] = None

    def get_type_name(self) -> str:
        if self.type_name is not None:
            return self.type_name

        name = self.valobj.GetTypeName()

        if name.startswith("ref_mut"):
            name = name[len("ref_mut$<slice2$<") :].rstrip("> ")
            self.type_name = f"&mut [{name}]"
        elif name.startswith("ref"):
            name = name[len("ref$<slice2$<") :].rstrip("> ")
            self.type_name = f"&[{name}]"
        elif name.startswith("ptr_mut"):
            name = name[len("ptr_mut$<slice2$<") :].rstrip("> ")
            self.type_name = f"*mut [{name}]"
        elif name.startswith("ptr_const"):
            name = name[len("ptr_const$<slice2$<") :].rstrip("> ")
            self.type_name = f"*const [{name}]"
        elif name.startswith("alloc::boxed::Box"):
            prefix_len = len("alloc::boxed::Box<slice2$<")
            suffix_len = len(">,alloc::alloc::Global>")
            if name.endswith(",alloc::alloc::Global>"):
                name = name[prefix_len : len(name) - suffix_len]

                self.type_name = f"Box<[{name}]>"
            else:
                [element_name, alloc_name] = name[prefix_len:].split(">", 1)

                name = f"{element_name}{alloc_name}"

                # alloc name contains the trailing ">", so we don't need to add it
                self.type_name = f"Box<[{element_name}]{alloc_name}"
        else:
            self.type_name = name

        return self.type_name


def StdSliceSummaryProvider(valobj, dict):
    output = sequence_formatter("[", valobj, dict)
    output += "]"
    return output


class StdVecDequeSyntheticProvider:
    """Pretty-printer for alloc::collections::vec_deque::VecDeque<T>

    struct VecDeque<T> { head: WrappedIndex, len: usize, buf: RawVec<T> }
    """

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        # logger = Logger.Logger()
        # logger >> "[StdVecDequeSyntheticProvider] for " + str(valobj.GetName())
        self.valobj = valobj
        self.element_type = get_generic_at_index(valobj, 0)

        self.element_type_size = self.element_type.GetByteSize()

        self.update()

    def num_children(self) -> int:
        return self.size

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit() and int(index) < self.size:
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        start = self.data_ptr.GetValueAsUnsigned()
        address = start + ((index + self.head) % self.cap) * self.element_type_size
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.element_type
        )
        return element

    def update(self):
        head = self.valobj.GetChildMemberWithName("head")
        # BACKCOMPAT: rust 1.95
        if head.GetType().num_fields == 1:
            head = head.GetChildAtIndex(0)
        self.head = head.GetValueAsUnsigned()
        self.size = self.valobj.GetChildMemberWithName("len").GetValueAsUnsigned()
        self.buf = self.valobj.GetChildMemberWithName("buf").GetChildMemberWithName(
            "inner"
        )
        cap = self.buf.GetChildMemberWithName("cap")
        if cap.GetType().num_fields == 1:
            cap = cap.GetChildAtIndex(0)
        self.cap = cap.GetValueAsUnsigned()

        self.data_ptr = unwrap_non_null_or_wrapper(
            self.buf.GetChildMemberWithName("ptr")
        )

    def has_children(self) -> bool:
        return True


# BACKCOMPAT: rust 1.35
class StdOldHashMapSyntheticProvider:
    """Pretty-printer for std::collections::hash::map::HashMap<K, V, S>

    struct HashMap<K, V, S> {..., table: RawTable<K, V>, ... }
    struct RawTable<K, V> { capacity_mask: usize, size: usize, hashes: TaggedHashUintPtr, ... }
    """

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, show_values: bool = True):
        self.valobj = valobj
        self.show_values = show_values
        self.update()

    def num_children(self) -> int:
        return self.size

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        # logger = Logger.Logger()
        start = self.data_ptr.GetValueAsUnsigned() & ~1

        # See `libstd/collections/hash/table.rs:raw_bucket_at
        hashes = self.hash_uint_size * self.capacity
        align = self.pair_type_size
        # See `libcore/alloc.rs:padding_needed_for`
        len_rounded_up = (
            (
                (((hashes + align) % self.modulo - 1) % self.modulo)
                & ~((align - 1) % self.modulo)
            )
            % self.modulo
            - hashes
        ) % self.modulo
        # len_rounded_up = ((hashes + align - 1) & ~(align - 1)) - hashes

        pairs_offset = hashes + len_rounded_up
        pairs_start = start + pairs_offset

        table_index = self.valid_indices[index]
        idx = table_index & self.capacity_mask
        address = pairs_start + idx * self.pair_type_size
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.pair_type
        )
        if self.show_values:
            return element
        else:
            key = element.GetChildAtIndex(0)
            return self.valobj.CreateValueFromData(
                f"[{index}]", key.GetData(), key.GetType()
            )

    def update(self):
        # logger = Logger.Logger()

        self.table = self.valobj.GetChildMemberWithName("table")  # type: SBValue
        self.size = self.table.GetChildMemberWithName("size").GetValueAsUnsigned()
        self.hashes = self.table.GetChildMemberWithName("hashes")
        self.hash_uint_type = self.hashes.GetType()
        self.hash_uint_size = self.hashes.GetType().GetByteSize()
        self.modulo = 2**self.hash_uint_size
        self.data_ptr = self.hashes.GetChildAtIndex(0).GetChildAtIndex(0)

        self.capacity_mask = self.table.GetChildMemberWithName(
            "capacity_mask"
        ).GetValueAsUnsigned()
        self.capacity = (self.capacity_mask + 1) % self.modulo

        marker = self.table.GetChildMemberWithName("marker").GetType()  # type: SBType
        self.pair_type = marker.template_args[0]
        self.pair_type_size = self.pair_type.GetByteSize()

        self.valid_indices = []
        for idx in range(self.capacity):
            address = self.data_ptr.GetValueAsUnsigned() + idx * self.hash_uint_size
            hash_uint = self.data_ptr.CreateValueFromAddress(
                f"[{idx}]", address, self.hash_uint_type
            )
            hash_ptr = hash_uint.GetChildAtIndex(0).GetChildAtIndex(0)
            if hash_ptr.GetValueAsUnsigned() != 0:
                self.valid_indices.append(idx)

        # logger >> "Valid indices: {}".format(str(self.valid_indices))

    def has_children(self) -> bool:
        return True


class StdHashMapSyntheticProvider:
    """Pretty-printer for hashbrown's HashMap"""

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, show_values: bool = True):
        self.valobj = valobj
        self.show_values = show_values
        self.update()

    def num_children(self) -> int:
        return self.size

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        pairs_start = self.data_ptr.GetValueAsUnsigned()
        idx = self.valid_indices[index]
        if self.new_layout:
            idx = -(idx + 1)
        address = pairs_start + idx * self.pair_type_size
        element = self.data_ptr.CreateValueFromAddress(
            f"[{index}]", address, self.pair_type
        )

        if self.show_values:
            return element
        else:
            key = element.GetChildAtIndex(0)
            return self.valobj.CreateValueFromData(
                f"[{index}]", key.GetData(), key.GetType()
            )

    def update(self):
        table = self.table()
        inner_table = table.GetChildMemberWithName("table")

        capacity = (
            inner_table.GetChildMemberWithName("bucket_mask").GetValueAsUnsigned() + 1
        )
        ctrl = inner_table.GetChildMemberWithName("ctrl").GetChildAtIndex(0)

        self.size = inner_table.GetChildMemberWithName("items").GetValueAsUnsigned()

        self.pair_type = get_generic_at_index(table, 0)

        if self.pair_type.IsTypedefType():
            self.pair_type = self.pair_type.GetTypedefedType()
        self.pair_type_size = self.pair_type.GetByteSize()

        self.new_layout = not inner_table.GetChildMemberWithName("data").IsValid()
        if self.new_layout:
            self.data_ptr = ctrl.Cast(self.pair_type.GetPointerType())
        else:
            self.data_ptr = inner_table.GetChildMemberWithName("data").GetChildAtIndex(
                0
            )

        u8_type = self.valobj.GetTarget().GetBasicType(eBasicTypeUnsignedChar)
        u8_type_size = (
            self.valobj.GetTarget().GetBasicType(eBasicTypeUnsignedChar).GetByteSize()
        )

        self.valid_indices = []
        for idx in range(capacity):
            address = ctrl.GetValueAsUnsigned() + idx * u8_type_size
            value = ctrl.CreateValueFromAddress(
                f"ctrl[{idx}]", address, u8_type
            ).GetValueAsUnsigned()
            is_present = value & 128 == 0
            if is_present:
                self.valid_indices.append(idx)

    def table(self) -> SBValue:
        if self.show_values:
            hashbrown_hashmap = self.valobj.GetChildMemberWithName("base")
        else:
            # BACKCOMPAT: rust 1.47
            # HashSet wraps either std HashMap or hashbrown::HashSet, which both
            # wrap hashbrown::HashMap, so either way we "unwrap" twice.
            hashbrown_hashmap = self.valobj.GetChildAtIndex(0).GetChildAtIndex(0)
        return hashbrown_hashmap.GetChildMemberWithName("table")

    def has_children(self) -> bool:
        return True


def StdRcSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    strong = valobj.GetChildMemberWithName("strong")
    weak = valobj.GetChildMemberWithName("weak")

    if not (strong.IsValid() and weak.IsValid()):
        strong = "?"
        weak = "?"
    else:
        strong = strong.GetValueAsUnsigned()
        weak = weak.GetValueAsUnsigned()

    return f"strong={strong}, weak={weak}"


class StdRcSyntheticProvider:
    """Pretty-printer for alloc::rc::Rc<T> and alloc::sync::Arc<T>

    struct Rc<T> { ptr: NonNull<RcInner<T>>, ... }
    rust 1.31.1: struct NonNull<T> { pointer: NonZero<*const T> }
    rust 1.33.0: struct NonNull<T> { pointer: *const T }
    struct NonZero<T>(T)
    struct RcInner<T> { strong: Cell<usize>, weak: Cell<usize>, value: T }

    struct Arc<T> { ptr: NonNull<ArcInner<T>>, ... }
    struct ArcInner<T> { strong: atomic::Atomic<usize>, weak: atomic::Atomic<usize>, data: T }
    """

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, is_atomic: bool = False):
        self.valobj = valobj

        self.ptr = unwrap_non_null_or_wrapper(self.valobj.GetChildMemberWithName("ptr"))

        self.value = self.ptr.GetChildMemberWithName("data" if is_atomic else "value")

        # infallibly gets an unsigned integer type of at least 64 bits. We don't need to worry about
        # whether or not `usize` is actually smaller than that since we don't ever display the
        # underlying type to the user anyway
        usize_type = valobj.GetTarget().GetBasicType(eBasicTypeUnsignedLongLong)

        self.strong = self.ptr.GetChildMemberWithName("strong").Cast(usize_type)
        self.weak = self.ptr.GetChildMemberWithName("weak").Cast(usize_type)

        # If the usize type isn't valid due to llvm/llvm-project#196812, not even the type's fields
        # will populate. Luckily, `RcInner` is `#[repr(C)]`, so we can infallibly find the strong
        # and weak values in memory
        if not self.strong.IsValid() or not self.weak.IsValid():
            raw_ptr = self.ptr.Cast(usize_type.GetPointerType())
            addr = raw_ptr.GetValueAsAddress()
            self.strong = self.valobj.CreateValueFromAddress("strong", addr, usize_type)
            self.weak = self.valobj.CreateValueFromAddress(
                "weak", addr + usize_type.GetByteSize(), usize_type
            )

        self.value_builder = ValueBuilder(valobj)

        self.update()

    def num_children(self) -> int:
        # Actually there are 3 children, but only the `value` should be shown as a child
        return 1

    def get_child_index(self, name: str) -> int:
        if name == "value":
            return 0
        if name == "strong":
            return 1
        if name == "weak":
            return 2
        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if index == 0:
            return self.value
        if index == 1:
            return self.strong
        if index == 2:
            return self.weak

        return None

    def update(self):
        pass

    def has_children(self) -> bool:
        return True


class StdCellSyntheticProvider:
    """Pretty-printer for std::cell::Cell"""

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        self.value = valobj.GetChildMemberWithName("value").GetChildAtIndex(0)

    def num_children(self) -> int:
        return 1

    def get_child_index(self, name: str) -> int:
        if name == "value":
            return 0
        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if index == 0:
            return self.value
        return None

    def update(self):
        pass

    def has_children(self) -> bool:
        return True


def StdRefSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    borrow = valobj.GetChildMemberWithName("borrow").GetValueAsSigned()
    return f"borrow={borrow}" if borrow >= 0 else f"borrow_mut={-borrow}"


class StdRefSyntheticProvider:
    """Pretty-printer for std::cell::Ref, std::cell::RefMut, and std::cell::RefCell"""

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque, is_cell: bool = False):
        self.valobj = valobj

        borrow = valobj.GetChildMemberWithName("borrow")
        value = valobj.GetChildMemberWithName("value")
        if is_cell:
            self.borrow = borrow.GetChildMemberWithName("value").GetChildMemberWithName(
                "value"
            )
            self.value = value.GetChildMemberWithName("value")
        else:
            self.borrow = (
                borrow.GetChildMemberWithName("borrow")
                .GetChildMemberWithName("value")
                .GetChildMemberWithName("value")
            )
            self.value = value.Dereference()

        self.value_builder = ValueBuilder(valobj)

        self.update()

    def num_children(self) -> int:
        # Actually there are 2 children, but only the `value` should be shown as a child
        return 1

    def get_child_index(self, name: str) -> int:
        if name == "value":
            return 0
        if name == "borrow":
            return 1
        return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if index == 0:
            return self.value
        if index == 1:
            return self.value_builder.from_int("borrow", self.borrow_count)
        return None

    def update(self):
        self.borrow_count = self.borrow.GetValueAsSigned()

    def has_children(self) -> bool:
        return True


def StdNonZeroNumberSummaryProvider(valobj: SBValue, _dict: LLDBOpaque) -> str:
    inner = valobj.GetChildAtIndex(0)
    inner_inner = inner.GetChildAtIndex(0)

    # FIXME: Avoid printing as character literal,
    #        see https://github.com/llvm/llvm-project/issues/65076.
    if inner_inner.GetTypeName() in ["char", "unsigned char"]:
        return str(inner_inner.GetValueAsSigned())
    else:
        return inner_inner.GetValue()


class WidePtrSyntheticProvider:
    """
    Visualizer for pointers to dynamically sized types. This DOES NOT cover slices (`&[T]`) or
    `&str`. Those have fast-path providers. This is specifically meant to handle references/pointers
    to structs with unsized tails, such as:

    ```
    struct T {
        a: u8,
        b: f64,
        c: [i32],
    }
    ```
    """

    WIDE_PTR_BY_UNSIZED_CHILD_ID: ClassVar[WeakValueDictionary[int, SBValue]] = (
        WeakValueDictionary()
    )

    __slots__ = ("data_ptr", "unsized_child_depth", "valobj")

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        self.data_ptr = valobj.GetChildMemberWithName("data_ptr")
        self.unsized_child_depth = self._find_unsized_child()

    def _find_unsized_child(self) -> Optional[int]:
        """Returns the depth of the unsized child. This is the number of times one must execute:

        ```
        valobj = valobj.GetChildAtIndex(valobj.GetNumChildren() - 1).GetNonSyntheticValue()
        ```

        to retrieve the unsized child

        """
        ty = self.data_ptr.Dereference().GetType()
        depth = 0

        while ty.IsValid() and depth < 1000:
            depth += 1
            ty = ty.GetFieldAtIndex(max(0, ty.GetNumberOfFields() - 1)).GetType()

            if ty.IsArrayType():
                # ensure that we actually have a 0-length array as the final field
                expected = ty.GetArrayElementType().GetArrayType(0)
                if expected.GetName() == ty.GetName():
                    return depth

        return None

    def _get_unsized_child(self) -> SBValue:
        if self.unsized_child_depth is None:
            return SBValue()

        valobj = self.data_ptr.GetNonSyntheticValue()

        for _ in range(self.unsized_child_depth):
            valobj = valobj.GetChildAtIndex(
                max(0, valobj.GetNumChildren() - 1)
            ).GetNonSyntheticValue()

        return valobj

    def update(self):
        # If the `UnsizedSyntheticProvider` can't find this by itself, we need to cache this class
        # manually so that `UnsizedSyntheticProvider` can still look it up.
        if LLDBFeature.GetParent not in FEATURE_FLAGS:
            unsized_child = self._get_unsized_child()
            if unsized_child.IsValid():
                print(f"found child (id#{unsized_child.GetID()}): {unsized_child}")
                WidePtrSyntheticProvider.WIDE_PTR_BY_UNSIZED_CHILD_ID[
                    unsized_child.GetID()
                ] = self.valobj

    def has_children(self) -> bool:
        return True

    def num_children(self) -> int:
        return self.data_ptr.GetNumChildren()

    def get_child_idx(self, name: str) -> int:
        return self.data_ptr.GetIndexOfChildWithName(name)

    def get_child_at_index(self, idx: int) -> Optional[SBValue]:
        return self.data_ptr.GetChildAtIndex(idx)


class UnsizedSyntheticProvider:
    valobj: SBValue
    parent: SBValue
    as_array: SBValue
    len: int
    __slots__ = ("as_array", "len", "parent", "type_name", "valobj")

    def __init__(self, valobj: SBValue, _dict: LLDBOpaque):
        self.valobj = valobj
        self.as_array = valobj
        self.parent = SBValue()
        self.len = 0

        self.type_name = f"[{valobj.GetType().GetArrayElementType().GetName()}]"

        # `GetParent` allows us to traverse up the valobj tree until we find the pointer, which we
        # can grab the length from. Without the ability to do that, we need to look up the parent
        # from the cache
        if LLDBFeature.GetParent in FEATURE_FLAGS:
            self._find_parent_wideptr()
        else:
            self.parent = WidePtrSyntheticProvider.WIDE_PTR_BY_UNSIZED_CHILD_ID.get(
                self.valobj.GetID(), self.parent
            )

    def _find_parent_wideptr(self):
        valobj = self.valobj
        # just in case
        no_inf_loop = 0

        while valobj.IsValid() and no_inf_loop < 1000:
            no_inf_loop += 1
            valobj = valobj.GetParent().GetNonSyntheticValue()

            if (
                valobj.GetNumChildren() == 2
                and valobj.GetChildMemberWithName("data_ptr").IsValid()
                and (len := valobj.GetChildMemberWithName("length")).IsValid()
            ):
                self.parent = valobj
                self.len = len.GetValueAsUnsigned()

    def update(self):
        if self.parent.IsValid():
            self.len = self.parent.GetChildMemberWithName("length").GetValueAsUnsigned(
                0
            )

            self.as_array = self.valobj.Cast(
                self.valobj.GetType().GetArrayElementType().GetArrayType(self.len)
            )
        else:
            self.as_array = self.valobj
            self.len = 0

    def has_children(self) -> bool:
        return self.len != 0

    def num_children(self):
        return self.len

    def get_child_index(self, name: str) -> int:
        index = name.lstrip("[").rstrip("]")
        if index.isdigit():
            return int(index)
        else:
            return -1

    def get_child_at_index(self, index: int) -> Optional[SBValue]:
        if index < self.len:
            return self.as_array.GetChildAtIndex(index)

    def get_type_name(self) -> str:
        return self.type_name

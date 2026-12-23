"""Contains the class definitions outlining the schema of the test data. For LLDB conversion
from/into these types, see `./from_lldb.py`"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from pprint import pformat
from typing import Any, Callable, Final, Optional, Union

NoneType = type(None)


class DbgType(ABC):
    """An interface to abstract over the differences between `gdb.Type` and `lldb.SBType`."""

    @abstractmethod
    def name(self) -> str:
        """Equivalent to `gdb.Type.name` and `lldb.SBValue.GetTypeName()"""

    @abstractmethod
    def field_types(self) -> list["DbgType"]:
        """Returns a list containing a type for each field of this type. For types without fields,
        the list will be empty."""

    @abstractmethod
    def generics(self) -> list["DbgType"]:
        """Returns a list containing a type for each generic parameter of this type. For types
        without generics, the list will be empty.

        Note: for PDB debug info, where there is no canonical way to represent generics, this
        function is expected to make a best-effort attempt to retrieve the generics using the best
        currently-available means (e.g. type name lookup).
        """

    @abstractmethod
    def basic_type(self, raw: Optional[int]) -> str:
        """Given the raw int returned by `lldbSBType.GetBasicType(), returns a string identifying
        the `lldb.eBasicType` variant. There is currently no equivalent for GDB, so it simply
        returns `str(raw)`. This is mainly used to provide more detail for error messages.
        """

    @abstractmethod
    def type_class(self, raw: Optional[int]) -> str:
        """Given the raw in returned by `lldb.SBType.GetTypeClass()`/`gdb.Type.code`, returns a
        string identifying the `lldb.eTypeClass`/`gdb.TYPE_CODE` variant. This is mainly used to
        provide more detail for error messages.
        """


class DbgValue(ABC):
    """An interface to abstract over the differences between `gdb.Value` and `lldb.SBValue`."""

    @abstractmethod
    def type(self) -> DbgType:
        """Returns either a `gdb.Type` or `lldb.SBType` object, wrapped in the `DbgType`
        interface.
        """

    @abstractmethod
    def children(self) -> list["DbgValue"]:
        """Equivalent to `lldb.SBValue.children`, with an equivalent implementation for `gdb`"""

    @abstractmethod
    def name(self) -> str:
        """Returns the variable name that this value was retrieved from"""

    @abstractmethod
    def error_hint(self, for_mismatch: str) -> str:
        """For a given error source, provides hints towards the specific API that the error was
        observed through. This extra context is only intended to be added to error output. e.g.:

        ```
        LldbValue.error_hint("type") == "SBValue.GetTypeName()"
        GdbValue.error_hint("type") == "gdb.Type.name"
        ```
        """

    @abstractmethod
    def invoke_summary_provider(self, import_path: str):
        """Given a summary provider's fully qualified name
        (e.g. `lldb_lookup.StdStrSummaryProvider`), imports the appropriate provider and runs the
        value through it. This is mainly meant to catch and display exceptions when the tests
        discover that the summary output does not match.
        """

    @abstractmethod
    def invoke_synthetic_provider(self, import_path: str):
        """Given a synthetic provider/`PrettyPrinter`'s fully qualified name
        (e.g. `lldb_lookup.StdStringSyntheticProvider`), imports the appropriate provider and runs
        the value through the initializer and checks for some known failure states. This is mainly
        meant to catch and display exceptions when the tests discover that the value's children do
        not match.
        """


char = str
Primitive = Union[int, float, bool, char]
ByteSize = int

# see: default json decoder docs https://docs.python.org/3/library/json.html#json.JSONDecoder
# The types we're dealing with can only be: int, str, float, list, dict, bool, and None
JsonType = Union[int, str, float, list["JsonType"], bool, None, dict[str, "JsonType"]]


class Result(Enum):
    Ok = True
    Mismatch = False

    def __and__(self, other: "Result") -> "Result":
        return Result(self.value & other.value)

    def __bool__(self) -> bool:
        return self.value


ANSI_RED = "\033[91m"
ANSI_END = "\033[0m"


def print_error(error_source: str, message: str):
    print(f"{ANSI_RED}  [repr error: {error_source}]{ANSI_END} {message}")


def format_mismatch(label: str, got: Optional[Any], expected: Optional[Any]) -> str:
    if got is None and expected is not None:
        return f"{label} not found, expected: {expected}"
    elif expected is not None and got is None:
        return f"{label} '{got}' found when none was expected."
    else:
        return f"{label} does not match.\n    Expected: {expected}\n    Got: {got}"


def print_mismatch(
    error_source: str, label: str, got: Optional[Any], expected: Optional[Any]
):
    print_error(error_source, format_mismatch(label, got, expected))


class Target(Enum):
    """Due to the differences between PDB and DWARF debug info, we cannot guarantee their output
    will be identical. Since LLDB can handle both, we need to conditionally select the correct
    test data to use.

    Additionally, since there are differences in the internals of some structs based on OS (e.g.
    `PathBuf`/`OsString`), we need to be aware of whether we're on Windows or not.

    A global var `TARGET` is set to the current variant upon `lldb_test.py`'s instantiation using an
    env var passed from `compiletest` and is not expected to change afterwards."""

    NonWindows = "non_windows"
    WindowsGnu = "windows_gnu"
    WindowsMsvc = "windows_msvc"


def get_target() -> Target:
    # set by compiletest when launching LLDB
    t: str = os.environ["DEBUGGER_TESTER_TARGET_TRIPLE"]

    if t.endswith("windows-msvc"):
        return Target.WindowsMsvc
    if t.endswith(("windows-gnu", "windows-gnullvm")):
        return Target.WindowsGnu

    return Target.NonWindows


BLESS: Final[bool] = os.environ["DEBUGGER_TESTER_BLESS_TEST_DATA"] == "1"
"""Global constant set by `compiletest` that determines whether or not we are blessing the test
data."""


TARGET: Final[Target] = get_target()
"""Global constant set by `compiletest`. Determines which target the tests were run for, thus which
set of test input we check."""


def dataclass_from_dict(
    ty: type[Any], data: dict[str, JsonType], /, **extra_handling: Callable[[Any], Any]
):
    """
    Converts a JSON dict `data` to an instance of `ty`. This mapping is done directly, none of the
    dict data is processed beyond assigning it to the appropriate field in the dataclass.

    For fields that need additional handling, pass a kwarg with the fields name and a callable that
    takes the field's raw data and outputs the processed data. For example, to process the list of
    JSON data that represents a `Type` into its size and fields, one could implement the following:

    ```
    @dataclass
    class Type:
        size: int
        # per dataclass `__init__` impl, if a default is provided,
        # `None` in the json is handled gracefully
        fields: Optional[list[Field]] = field(default_factory=list)

        @staticmethod
        def from_dict(data: dict[str, JsonType]) -> "Type":
            return dataclass_from_dict(
                Type,
                data,
                fields=lambda d: [Field.from_dict(f) for f in d],
            )
    ```

    Per dataclass `__init__` implementations, if a default value is provided in the field's
    definition, missing values in the JSON will be gracefully handled:

    ```
    >>> Type.from_dict({"size": 8, "fields": None})
    Type(size=8, fields=[])
    ```

    If a default is not provided, missing data is considered an error (as are unexpected extra
    fields):

    ```
    >>> Type.from_dict({"fields": None})
    Traceback (most recent call last):
        ...
    TypeError: Type.__init__() missing 1 required positional argument: 'size'
    >>> Type.from_dict({"eef": 8, "fields": None})
    Traceback (most recent call last):
        ...
    TypeError: Type.__init__() got an unexpected keyword argument 'eef'
    """
    assert isinstance(data, dict)

    field_data = {
        f.name: field_data
        for f in fields(ty)
        if (field_data := data.get(f.name)) is not None
    }

    for name, handler in extra_handling.items():
        if (d := data.get(name)) is not None:
            field_data[name] = handler(d)

    # if you've never seen this before, `**` is the splat operator. It expands a mapping
    # type (in this case a dict) to keyword arguments. The ordering of the mapping does not
    # matter, only that the mapping's keys match the functions keyword args, and
    # `len(mapping)` == the number of keyword args.
    return ty(**field_data)


@dataclass(frozen=True)
class Field:
    offset: ByteSize
    name: str
    type: str
    """The fully qualified name of the field's type. Full type information should be looked up
    via `TargetData.types`"""

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "Field":
        return dataclass_from_dict(Field, data)


@dataclass
class Type:
    size: ByteSize
    # When GDB support is added to the test framework, basic_type and type_class will probably be
    # converted to a wrapper IntEnum that converts GDB's equivalent information to
    type_class: int
    """The `lldb.eTypeClass` value associated with thjs type. Tested due to our use of it in type
    recognizer functions."""

    basic_type: Optional[int] = None
    """The `lldb.eBasicType` value associated with this type. Tested due to our use of it in type
    recognizer functions."""

    fields: Optional[list[Field]] = field(default_factory=list)
    """Stored as a list due to our reliance on `SBType.GetFieldAtIndex()`

    Note: LLDB **does not** reorder the fields of a type based on their offset. For example,
    `GetFieldAtIndex(0).GetByteOffset()` may return `8`. Instead, the order of the fields is a
    direct reflection of their ordering in the debug info (which, as far as I know, is the same as
    their declaration order in the source code).
    """

    generic_params: Optional[list[str]] = field(default_factory=list)
    """Stored as a list due to our reliance on `SBType.GetTemplateArgumentType()` and the sequential
    behavior of `lldb_providers.get_template_args`"""
    # FIXME the only way we can look up static fields is by name (as of lldb 22), so we need a way
    # to discover them. ATM only sum-type enums on MSVC use static fields, and those are fixed
    # values, so it's not super urgent.
    # static_fields: list[StaticField]

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "Type":
        return dataclass_from_dict(
            Type,
            data,
            fields=lambda d: [Field.from_dict(f) for f in d],
        )

    def matches(
        self, expected: "Type", type_name: str, provider_ok: bool = False
    ) -> Result:
        result = Result.Ok
        error_source = f"type '{type_name}'"
        # FIXME handle 32 bit targets
        if self.size != expected.size:
            result = Result.Mismatch
            print_mismatch(error_source, "size", self.size, expected.size)

        if self.fields != expected.fields:
            result = Result.Mismatch
            self.print_field_errors(expected, error_source)

        if self.generic_params != expected.generic_params:
            result = Result.Mismatch
            print_mismatch(
                error_source,
                "generic_params",
                self.generic_params,
                expected.generic_params,
            )

        if result == Result.Mismatch and provider_ok:
            print_error(
                error_source,
                "It appears these changes do not affect the type's providers. Consider rerunning \
with the `--bless` option",
            )

        return result

    def print_field_errors(self, expected: "Type", error_source: str):
        """Extra processing for better error messages. The following common cases are covered:
        * New/Missing fields
        * Source code rearranged fields
        * Rustc rearranged fields
        * Renamed fields

        If none of the common cases are encountered, we just generically print any mismatched
        fields.
        """

        # FIXME these checks aren't exactly the most efficient they could be. Luckily, the happy
        # path skips this function entirely, so passing tests are still fast. These checks could
        # probably all be done in 2ish total iters over each list, but optimization isn't a huge
        # concern at the moment.

        got_set = set(self.fields)
        expected_set = set(expected.fields)

        if len(self.fields) != len(expected.fields):
            new_fields = got_set.difference(expected_set)

            missing_fields = expected_set.difference(got_set)

            if len(missing_fields) != 0:
                print_error(
                    error_source,
                    f"The following field(s) appear to have been removed from the type:\n\
{missing_fields}",
                )

            if len(new_fields) != 0:
                print_error(
                    error_source,
                    f"The following field(s) appear to have been added to the type:\n\
{new_fields}",
                )

        # are all of the same fields present, regardless of order? If so, they were rearranged
        # in the source code, but the compiler kept the same ordering.
        elif got_set == expected_set:
            print_error(
                error_source,
                f"Field(s) appear to have been rearranged:\n    Expected:\n\
{pformat(self.fields, indent=6)}\n    Got:\n{pformat(expected.fields, indent=6)}",
            )
        else:
            # we know for sure that both sets of fields are the same length, but some parts of one
            # or more fields don't match
            types_match = True
            offsets_match = True
            names_match = True
            mismatches: list[tuple[Field, Field]] = []

            for g, e in zip(self.fields, expected.fields):
                if g.type != e.type:
                    types_match = False
                    mismatches.append((g, e))
                if g.offset != e.offset:
                    offsets_match = False
                    mismatches.append((g, e))
                if g.name != e.name:
                    names_match = False
                    mismatches.append((g, e))

            # If the types and offsets are the same but the names aren't, we know fields have
            # been renamed.
            if types_match and offsets_match:
                renames = "\n    ".join(
                    f"{m[1].name} -> {m[0].name}" for m in mismatches
                )
                print_error(
                    error_source,
                    f"The following field(s) appear to have been renamed (expected -> got):\n\
    {renames}",
                )

            # If the types and names are the same, but the offsets are different, we know that rustc
            # has decided to order the fields differently, despite the source code not changing
            elif types_match and names_match:
                reordered = "\n    ".join(
                    (
                        f"{m[1].name} offset: +{m[1].offset} -> {m[0].name} offset: +{m[0].offset}"
                    )
                    for m in mismatches
                )

                print_error(
                    error_source,
                    f"The following field(s) appear to have been reordered by rustc (expected -> \
got):\n    {reordered}",
                )

            else:
                mm_string = "\n    ".join(f"{m[1]} -> {m[0]}" for m in mismatches)

                print_error(
                    error_source,
                    f"The following field(s) do not match (expected -> got):\n\
    {mm_string}",
                )


@dataclass
class ArrayChild:
    """A child in `ArrayLikeChildren`"""

    value: Optional[Primitive] = None
    children: Optional[Union[list["Child"], "ArrayLikeChildren"]] = None

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "ArrayChild":
        return dataclass_from_dict(ArrayChild, data, children=Child.children_from_dict)


@dataclass
class ArrayLikeChildren:
    """Visualizers commonly output children in the form `[0]=<value>, [1]=<value>, ...` where the
    types of all elements are the same. This container allows for space-optimizing the output data
    by only storing the type once, and not storing the names of the children. During comparison,
    `ArrayLikeChildren` are converted to the equivalent `list[Child]` and compared as normal.

    To detect if a set of children are array-like, use `is_arraylike(children)`. To convert an
    array-like list into `ArrayLikeChildren`, use `make_arraylike(children)`
    """

    type: str
    vals: Union[list[ArrayChild], list[Primitive]] = field(default_factory=list)

    @staticmethod
    def from_dict(data: JsonType) -> "ArrayLikeChildren":
        assert isinstance(data, dict)

        def vals_handler(
            data: list[JsonType],
        ) -> Union[list[ArrayChild], list[Primitive]]:
            # if we have a list of dict, we know we have ArrayChild values,
            # otherwise we have a list of primitives that can be used
            # as-is
            if len(data) != 0 and isinstance(data[0], dict):
                return [ArrayChild.from_dict(c) for c in data]

            return data

        return dataclass_from_dict(ArrayLikeChildren, data, vals=vals_handler)

    def __len__(self):
        return len(self.vals)

    def __getitem__(self, idx):
        return self.vals[idx]


@dataclass
class Child:
    """Similar to `Variable`, but carries less information since we primarily test top-level
    values (and assume values of these child types have been tested thoroughly elsewhere).

    Note that if the type has a synthetic provider (lldb) or pretty printer (gdb), the child names
    and types can be set to anything at all, so we do need to test these separately from the
    parent's type's fields."""

    name: str
    """The name used to access the child. If the parent object has a synthetic, the child name can
    be overridden."""

    type: str
    """The fully qualified name of the child's type. Full type information should be looked up
    via `TargetData.types`"""

    value: Optional[Primitive] = None
    children: Optional[Union[list["Child"], ArrayLikeChildren]] = field(
        default_factory=list
    )
    """Children are stored as a list because of our use of `GetChildAtIndex()`. Providers can also
    dictate the order that children populate, so it's important to ensure that stays consistent too.
    """

    @staticmethod
    def children_from_dict(
        data: JsonType,
    ) -> Optional[Union[list["Child"], ArrayLikeChildren]]:
        if data is None:
            return None

        if isinstance(data, dict):
            return ArrayLikeChildren.from_dict(data)
        elif isinstance(data, list):
            return [Child.from_dict(d) for d in data]

    @staticmethod
    def from_dict(data: JsonType) -> "Child":
        assert isinstance(data, dict)

        return dataclass_from_dict(
            Child,
            data,
            children=Child.children_from_dict,
        )


def is_arraylike(children: list[Child]) -> bool:
    """Returns true if every child is the same type, and if all of the child names are, in order,
    `[0]`, `[1]`, `[2]`, ...
    """
    if len(children) <= 0:
        return False

    first_type = children[0].type

    return all(
        x.name.startswith("[")
        and x.name.endswith("]")
        and int(x.name[1:-1]) == i
        and x.type == first_type
        for i, x in enumerate(children)
    )


def make_arraylike(children: list[Child]) -> ArrayLikeChildren:
    return ArrayLikeChildren(
        children[0].type,
        [
            ArrayChild(c.value, c.children) if len(c.children) != 0 else c.value
            for c in children
        ],
    )


@dataclass
class Variable:
    type: str
    """The fully qualified name of the variable's type. Full type information should be looked up
    via `TargetData.types`"""

    pretty_type_name: Optional[str] = None
    """Type names can be overridden by `SyntehticProvider.get_type_name()` in LLDB and by
    `type_printer` in GDB"""

    pretty_print: Optional[str] = None
    """The string-result of pretty printing the value (`SBValue.GetSummary` for LLDB,
    `pretty_printer.to_string` for GDB). `None` for aggregates with no summary provider."""

    value: Optional[Primitive] = None
    """`None` if the object does not have a primitive representation."""

    synthetic: Optional[str] = None
    """The class/function name of the synthetic provider (lldb) or pretty printer (gdb).
    `None` if the object does not have a synthetic provider"""

    summary: Optional[str] = None
    """The function name of the summary provider. `None` if the object does not have a summary
    provider, or if the test data is for GDB"""

    format: Optional[int] = None
    """The `lldb.eFormat` enum variant associated with this type (if applicable)."""

    # Stored as a list instead of a dict because child order matters
    children: Optional[Union[list[Child], ArrayLikeChildren]] = field(
        default_factory=list
    )
    """A list of children provided by the object. If the object has a synthetic provider, the
    children are the result of the provider's `get_child_at_index` function"""

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "Variable":
        return dataclass_from_dict(
            Variable,
            data,
            children=Child.children_from_dict,
        )

    def has_visualizer(self) -> bool:
        return (
            self.synthetic is not None
            or self.summary is not None
            or self.format is not None
        )


@dataclass
class BlessMetadata:
    """
    Contains additional context about the tools at the time the test data was generated.
    """

    python_version: str = ""
    debugger_version: str = ""
    feature_flags: str = ""

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "BlessMetadata":
        return dataclass_from_dict(BlessMetadata, data)


@dataclass
class TargetData:
    """
    Top-level container for all test data.

    Due to the differences between PDB and DWARF debug info, we cannot guarantee their output
    will be identical. Since LLDB can handle both, we need to conditionally select the correct
    test data to use.

    Additionally, since there are differences in the internals of some structs based on OS (e.g.
    `PathBuf`/`OsString`), we need to be aware of whether we're on Windows or not.

    A global var `TARGET` is set to the current variant upon `debugger_tester`'s instantiation using
    an env var passed from `compiletest` and is not expected to change afterwards.
    """

    bless_metadata: BlessMetadata = field(default_factory=BlessMetadata)
    """Miscellaneous data included to make diagnosing issues easier. This data is not intended to be
    tested against."""

    # If we ever decide that it makes sense to check the same variable twice at the same breakpoint
    # this will need to be converted to a list
    breakpoints: list[dict[str, Variable]] = field(default_factory=list)
    """Each element corresponds to one stopping point in the test. The element itself is a
    dictionary mapping variable names to their respective test data."""

    types: dict[str, Type] = field(default_factory=dict)
    """
    A map of type names to types. Contains all types present in the test's variables, including the
    types of fields and child objects.
    """

    @staticmethod
    def from_dict(data: dict[str, JsonType]) -> "TargetData":
        return dataclass_from_dict(
            TargetData,
            data,
            bless_metadata=BlessMetadata.from_dict,
            breakpoints=lambda d: [
                {
                    name: Variable.from_dict(var_data)
                    for name, var_data in breakpoint.items()
                }
                for breakpoint in d
            ],
            types=lambda d: {
                name: Type.from_dict(type_data) for name, type_data in d.items()
            },
        )

    @staticmethod
    def initialize() -> "TargetData":
        result = TargetData()
        path = os.environ["DEBUGGER_TESTER_INPUT_DATA_PATH"]
        if not os.path.isfile(path):
            if BLESS:
                return result
            else:
                raise Exception(
                    f"Invalid input data path: '{path}'\nIf test data has not been \
generated for this test yet, consider using the `--bless` option."
                )

        if BLESS:
            return result

        with open(path, "r") as f:
            try:
                result = TargetData.from_dict(json.load(f))
            except json.decoder.JSONDecodeError:
                print("Warning: Malformed input data, reverting to default")

        return result

    def save_blessing(self, metadata: BlessMetadata):
        """Writes the entirety of `self` to the env var `DEBUGGER_TESTER_INPUT_DATA_PATH`, which is
        set by `compiletest` before running `debugger_tester`. Used to finalize changes made by one
        or more `from_lldb.bless_variable` calls.

        This function should be called exactly once, right before
        `debugger_tester.lldb.batchmode.main` exits if the following conditions are met:

        1. No other exceptions or error states occurred
        2. `BLESS == True`
        3. At least one `repr` pseudo-command was processed

        This prevents us from saving incomplete data or invalid data. It also prevents us from
        creating input data files for tests that do not need it.
        """

        self.bless_metadata = metadata
        path = os.environ["DEBUGGER_TESTER_INPUT_DATA_PATH"]

        # We first sort the types dictionary. This keeps the git diff more consistent, and doesn't
        # affect runtime behavior at all.
        import operator

        self.types = dict(sorted(self.types.items(), key=operator.itemgetter(0)))

        # dumping directly to a file is somewhat unsafe. If the `Variable`/`Type` data ends up in a
        # state that cannot be serialized correctly, the json ends up malformed, and we could end up
        # overwriting valid test data with a complete mess. Since the in-memory data is typically
        # completely valid, the testing logic will pass and make it seem like nothing is wrong.

        # While we could rely on git to help revert the test file, it's better to just not allow it
        # to save malformed json in the first place. Thus, we dump the JSON, re-read it to check
        # for `JSONDecodeError`, and write it to the target file if no error occurred.
        x = dump_json(self)
        _ = json.loads(x)

        # ensure the necessary directories exist first
        import pathlib

        os.makedirs(pathlib.Path(path).parent, exist_ok=True)

        with open(path, "w", newline="\n") as f:
            f.write(x)
            f.write("\n")

    def print_json(self, metadata: BlessMetadata):
        """Prints `self` to `stdout` in json format with no formatting. This output is identicall to
        what would be saved via `TargetData.save_blessing`"""
        self.bless_metadata = metadata
        print(json.dumps(clean_nones(asdict(self))))


def clean_nones(value):
    """
    Recursively remove all None values from dictionaries and lists, and returns
    the result as a new dictionary or list.
    """
    if isinstance(value, list):
        x = [clean_nones(x) for x in value if x is not None]
        return x if len(x) != 0 else None
    elif isinstance(value, dict):
        x = {
            key: clean_nones(val)
            for key, val in value.items()
            if clean_nones(val) is not None
        }
        return x if len(x) != 0 else None
    else:
        return value


INPUT_DATA: TargetData = TargetData.initialize()


TYPES_TESTED: dict[str, Result] = {}
"""Since types are unique and unchanging, we only need to test each type once. This also helps
ensure we have tested all types in `INPUT_DATA`
"""


VARS_TESTED: list[dict[str, Result]] = []
"""Used to help ensure all expected variables were tested. Each element of the list corresponds to a
breakpoint, and contains a set of all of the variable names tested for that breakpoint."""


def tested_all_types() -> bool:
    """Returns true if all types in INPUT_DATA were tested this run."""

    expected_types = set(INPUT_DATA.types)
    untested_types = expected_types.difference(TYPES_TESTED.keys())

    if len(untested_types) != 0:
        print(
            f"{ANSI_RED}[repr error]{ANSI_END} The following types were expected, but were not \
tested:\n  {untested_types}"
        )

    return len(untested_types) == 0


def tested_all_variables() -> bool:
    expected_vars = [set(vars) for vars in INPUT_DATA.breakpoints]

    untested_vars = [
        expected.difference(tested.keys())
        for expected, tested in zip(expected_vars, VARS_TESTED)
    ]

    tested_not_expected = [
        set(tested.keys()).difference(expected)
        for expected, tested in zip(expected_vars, VARS_TESTED)
    ]

    result = True

    # `zip()` stops producing values once the shorter of the 2 iterators are exhausted, so we need
    # to check if we found more breakpoints than expected.
    #
    # If `expected_vars` were shorter, it would have caused an indexing error during the `check`
    # logic (which also outputs an error message and returns `Result.Mismatch`), so that case does
    # not need to be checked here.
    if len(VARS_TESTED) > len(expected_vars):
        result = False
        print(
            f"{ANSI_RED}[repr error]{ANSI_END} Expected data for {len(expected_vars)} \
breakpoints, got data for {len(VARS_TESTED)} breakpoints.w"
        )

    for i, v in enumerate(untested_vars):
        if len(v) == 0:
            continue

        result = False
        print(
            f"{ANSI_RED}[repr error]{ANSI_END} The following variables were expected at \
breakpoint#{i}, but were not tested:\n  {v}"
        )

    for i, v in enumerate(tested_not_expected):
        if len(v) == 0:
            continue

        result = False
        print(
            f"{ANSI_RED}[repr error]{ANSI_END} The following variables were tested, but do not \
exist in the input data at breakpoint#{i}:\n  {v}"
        )

    return result


def dump_json(
    o: object, indent: int = 1, condense: bool = False, condense_elements: bool = False
) -> str:
    output = ""
    indent_str = "" if condense else " " * indent

    if isinstance(o, dict):
        header = "{" if condense else f"{{\n{indent_str}"
        sep = ", " if condense else f",\n{indent_str}"
        footer = "}" if condense else f"\n{indent_str[:-1]}}}"

        items = [
            f'"{k}": {dump_json(v, indent + 1, condense_elements)}'
            for k, v in o.items()
        ]

        return header + sep.join(items) + footer
    elif isinstance(o, list):
        header = "[" if condense else f"[\n{indent_str}"
        sep = ", " if condense else f",\n{indent_str}"
        footer = "]" if condense else f"\n{indent_str[:-1]}]"

        items = [dump_json(item, indent + 1, condense_elements) for item in o]
        return header + sep.join(items) + footer
    elif is_dataclass(o):
        items = []

        for f in fields(o):
            field_name = f.name
            field_val = getattr(o, f.name, None)
            is_list = isinstance(field_val, list)
            is_dict = isinstance(field_val, dict)

            if field_val is None or ((is_list or is_dict) and len(field_val) == 0):
                continue

            condense_field = False
            condense_field_elements = True

            # print generic params and lists of primitives on a single line
            if field_name in ("generic_params",) or (
                is_list and isinstance(field_val[0], (int, bool, str, float))
            ):
                condense_field = True

            # don't print variable data on a single line
            elif field_name in ("breakpoints",):
                condense_field = False
                condense_field_elements = False

            # If we have a list of children, and it's only a single child with no nested children,
            # print it on a single line
            elif (
                is_list
                and len(field_val) == 1
                and isinstance(field_val[0], Child)
                and len(getattr(field_val[0], "children", [])) == 0
            ):
                condense_field = True
                condense_elements = True
            elif is_dict and field_name == "types":
                condense_field_elements = False

            items.append(
                f'"{f.name}": \
{dump_json(field_val, indent + 1, condense_field, condense_field_elements)}'
            )

        header = "{" if condense else f"{{\n{indent_str}"
        sep = ", " if condense else f",\n{indent_str}"
        footer = "}" if condense else f"\n{indent_str[:-1]}}}"

        result = header

        if isinstance(o, Type):
            partition = 0
            for partition in range(len(items)):
                if not items[partition].startswith(
                    ('"size"', '"type_class"', '"basic_type"')
                ):
                    break
            else:
                partition = len(items)

            result += ", ".join(items[:partition])
            if partition < len(items):
                result += f",\n{indent_str}" + f",\n{indent_str}".join(
                    items[partition:]
                )
        else:
            result += sep.join(items)

        return result + footer
    else:
        output += json.dumps(
            o,
        )

    return output

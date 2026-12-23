# This script allows to use LLDB in a way similar to GDB's batch mode. That is, given a text file
# containing LLDB commands (one command per line), this script will execute the commands one after
# the other.
# LLDB also has the -s and -S commandline options which also execute a list of commands from a text
# file. However, this command are execute `immediately`: the command of a `run` or `continue`
# command will be executed immediately after the `run` or `continue`, without waiting for the next
# breakpoint to be hit. This a command sequence like the following will not yield reliable results:
#
#   break 11
#   run
#   print x
#
# Most of the time the `print` command will be executed while the program is still running will thus
# fail. Using this Python script, the above will work as expected.

import _thread as thread
import os
import re
import signal
import sys
import threading
import time
import traceback

import lldb

# Set this to True for additional output
DEBUG_OUTPUT = True


def print_debug(s):
    """Print something if DEBUG_OUTPUT is True"""
    global DEBUG_OUTPUT
    if DEBUG_OUTPUT:
        print("DEBUG: " + str(s))


def normalize_whitespace(s):
    """Replace newlines, tabs, multiple spaces, etc with exactly one space"""
    return re.sub(r"\s+", " ", s)


def breakpoint_callback(frame, bp_loc, dict):
    """This callback is registered with every breakpoint and makes sure that the
    frame containing the breakpoint location is selected"""

    # HACK(eddyb) print a newline to avoid continuing an unfinished line.
    print()
    print("Hit breakpoint " + str(bp_loc))

    # Select the frame and the thread containing it
    frame.thread.process.SetSelectedThread(frame.thread)
    frame.thread.SetSelectedFrame(frame.idx)

    # Returning True means that we actually want to stop at this breakpoint
    return True


# This is a list of breakpoints that are not registered with the breakpoint callback. The list is
# populated by the breakpoint listener and checked/emptied whenever a command has been executed
new_breakpoints = []

# This set contains all breakpoint ids that have already been registered with a callback, and is
# used to avoid hooking callbacks into breakpoints more than once
registered_breakpoints = set()


def execute_command(command_interpreter: lldb.SBCommandInterpreter, command: str):
    """Executes a single CLI command"""
    global new_breakpoints
    global registered_breakpoints

    res = lldb.SBCommandReturnObject()
    print(f"(lldb) {command}")
    command_interpreter.HandleCommand(command, res)

    if res.Succeeded():
        print(normalize_whitespace(res.GetOutput() or ""), end="\n")

        # If the command introduced any breakpoints, make sure to register
        # them with the breakpoint
        # callback
        while len(new_breakpoints) > 0:
            res.Clear()
            breakpoint_id = new_breakpoints.pop()

            if breakpoint_id in registered_breakpoints:
                print_debug(
                    f"breakpoint with id {breakpoint_id!s} is already registered. Ignoring."
                )
            else:
                print_debug(
                    "registering breakpoint callback, id = " + str(breakpoint_id)
                )
                callback_command = f"breakpoint command add -s python {breakpoint_id!s} -o \
'import debugger_tester; debugger_tester.lldb.batchmode.breakpoint_callback'"

                command_interpreter.HandleCommand(callback_command, res)
                if res.Succeeded():
                    print_debug(
                        "successfully registered breakpoint callback, id = "
                        + str(breakpoint_id)
                    )
                    registered_breakpoints.add(breakpoint_id)
                else:
                    print(
                        "Error while trying to register breakpoint callback, id = "
                        + str(breakpoint_id)
                        + ", message = "
                        + str(res.GetError())
                    )
    else:
        print(res.GetOutput())
        print(res.GetError())


def start_breakpoint_listener(target):
    """Listens for breakpoints being added and adds new ones to the callback
    registration list"""
    listener = lldb.SBListener("breakpoint listener")

    def listen():
        event = lldb.SBEvent()
        try:
            while True:
                if listener.WaitForEvent(120, event) and (
                    lldb.SBBreakpoint.EventIsBreakpointEvent(event)
                    and lldb.SBBreakpoint.GetBreakpointEventTypeFromEvent(event)
                    == lldb.eBreakpointEventTypeAdded
                ):
                    global new_breakpoints
                    breakpoint = lldb.SBBreakpoint.GetBreakpointFromEvent(event)
                    print_debug("breakpoint added, id = " + str(breakpoint.id))
                    new_breakpoints.append(breakpoint.id)
        except BaseException:  # explicitly catch ctrl+c/sysexit
            print_debug("breakpoint listener shutting down")

    # Start the listener and let it run as a daemon
    listener_thread = threading.Thread(target=listen)
    listener_thread.daemon = True
    listener_thread.start()

    # Register the listener with the target
    target.GetBroadcaster().AddListener(
        listener, lldb.SBTarget.eBroadcastBitBreakpointChanged
    )


def start_watchdog():
    """Starts a watchdog thread that will terminate the process after a certain
    period of time"""

    from time import perf_counter as clock

    watchdog_start_time = clock()
    watchdog_max_time = watchdog_start_time + 30

    def watchdog():
        while clock() < watchdog_max_time:
            time.sleep(1)
        print("TIMEOUT: lldb.batchmode has been running for too long. Aborting!")
        thread.interrupt_main()

    # Start the listener and let it run as a daemon
    watchdog_thread = threading.Thread(target=watchdog)
    watchdog_thread.daemon = True
    watchdog_thread.start()


def get_env_arg(name):
    value = os.environ.get(name)
    if value is None:
        print(f"must set {name}")
        sys.exit(1)
    return value


def dispatch_repr(var_name: str, breakpoint_index: int, frame: lldb.SBFrame) -> bool:
    # We save importing the check until we actually see a repr command. This prevents us from trying
    # to load input data from tests that don't use `repr` commands.
    from ..common import Result
    from .check_lldb import check

    return check(var_name, breakpoint_index, frame) == Result.Ok


def flush_all(debugger: lldb.SBDebugger):
    """
    Flushes the output and error files of the passed-in debugger, the python interpreter, and
    the parent LLDB debugger.
    """
    debugger.GetOutputFile().Flush()
    debugger.GetErrorFile().Flush()
    sys.stdout.flush()
    sys.stderr.flush()
    lldb.debugger.GetOutputFile().Flush()
    lldb.debugger.GetErrorFile().Flush()


def quit_with_error(debugger: lldb.SBDebugger):
    """Kills the parent LLDB process with a non-0 exit code"""

    # file handles aren't guaranteed to be flushed when python doesn't return control back to LLDB,
    # so we need to do it manually
    flush_all(debugger)

    # When using a debugger created from the python script (e.g. `lldb.SBDebugger.Create()`), this
    # doesn't actually work, but it doesn't hurt to try =)
    debugger.HandleCommand("quit 1")

    # Returning status codes using `sys.exit` doesn't work since we're in an LLDB managed python
    # instance. Instead, we kill the PID, which happens to be the parent LLDB process.
    # Note: We use SIGTERM because it works on linux and windows, unlike SIGKILL, and doesn't cause
    # LLDB to spit out a backtrace like SIGABRT.
    os.kill(os.getpid(), signal.SIGTERM)


####################################################################################################
# ~main
####################################################################################################


def main():
    # We need to make sure the debugger running this script doesn't run in async mode.
    # This helps prevent a number of issues (e.g. file handles not being flushed).
    lldb.debugger.SetAsync(False)
    target_path = get_env_arg("DEBUGGER_TESTER_TARGET_PATH")
    script_path = get_env_arg("DEBUGGER_TESTER_SCRIPT_PATH")

    print("LLDB batch-mode script")
    print("----------------------")
    print(f"Python version: {sys.version}")
    print(f"Debugger commands script is '{script_path}'.")
    print(f"Target executable is '{target_path}'.")
    print(f"Current working directory is '{os.getcwd()}'")

    # Start the timeout watchdog
    start_watchdog()

    # We use a new `SBDebugger` instance, since LLDB often doesn't update internal state/python
    # state while a command is being run. Since the entirety of `batchmode` is executed via a
    # `script` command, the parent LLDB never gets a chance to update.
    # In LLDB <23 this was less of an issue, but a change in LLDB 23 made it difficult to create
    # targets from the parent debugger instance.
    debugger = lldb.SBDebugger.Create()

    # When we step or continue, don't return from the function until the process
    # stops. We do this by setting the async mode to false.
    debugger.SetAsync(False)

    # Create a target from a file and arch
    print(f"Creating a target for '{target_path}'")

    target: lldb.SBTarget = debugger.CreateTargetWithFileAndTargetTriple(
        target_path, lldb.SBPlatform.GetHostPlatform().GetTriple()
    )

    if not target or not target.IsValid():
        print(
            "Could not create debugging target '" + target_path + ". Aborting.",
        )
        sys.exit(1)

    # Register the breakpoint callback for every breakpoint
    start_breakpoint_listener(target)

    command_interpreter = debugger.GetCommandInterpreter()

    repr_cmd_run = False
    breakpoint_index = 0
    all_ok = True


    try:
        with open(script_path, "r") as script_file:
            lines = script_file.readlines()

        for line in lines:
            command = line.strip()
            if (
                command == "run"
                or command == "r"
                or re.match(r"^process\s+launch.*", command)
            ):
                print(f"(lldb) {command}")
                process: lldb.SBProcess = target.LaunchSimple(None, None, None)
                if (
                    process.GetSelectedThread().GetStopReason()
                    == lldb.eStopReasonBreakpoint
                    and breakpoint_index is None
                ):
                    breakpoint_index = 0
                continue
            if command == "continue" or command == "c":
                print(f"(lldb) {command}")
                process.Continue()
                if (
                    process.GetSelectedThread().GetStopReason()
                    == lldb.eStopReasonBreakpoint
                ):
                    breakpoint_index += 1
                continue
            if command == "quit" or command == "exit":
                print(f"(lldb) {command}")
                break
            if command.startswith("repr "):
                repr_cmd_run = True
                var_name = command.split(" ", 1)[1]

                p = target.GetProcess()
                frame = p.GetSelectedThread().GetSelectedFrame()

                print(f"(lldb) {command}")
                all_ok &= dispatch_repr(var_name, breakpoint_index, frame)
            elif command != "":
                execute_command(command_interpreter, command)

    except IOError as e:
        print(f"Could not read debugging script '{script_path}'.")
        traceback.print_exception(type(e), e, e.__traceback__, file=sys.stdout)
        print("Aborting.")
        quit_with_error(debugger)
    except Exception as e:
        traceback.print_exception(type(e), e, e.__traceback__, file=sys.stdout)
        quit_with_error(debugger)
    else:  # Executes if the `try` block throws no exceptions.
        if repr_cmd_run:
            # We save importing these until we actually see a repr command. This prevents us
            # from trying to load input data from tests that don't use `repr` commands.
            from ..common import (
                BLESS,
                INPUT_DATA,
                BlessMetadata,
                tested_all_types,
                tested_all_variables,
            )

            # `bless` should resolve any errors from mismatched test data, so any errors that reach
            # this point are either from the `bless` not working properly, or some other issue with
            # the test itself. In either case, we probably don't want to update the test data until
            # those are resolved.

            # If we're running CI though, the runner may be on a target that the PR author doesn't
            # have access to. In such cases, we want to dump the json output so they can "manually
            # bless" when necessary.
            if (
                not all_ok
                and (is_ci := os.environ.get("CI")) is not None
                and is_ci == "true"
            ):
                from lldb_providers import FEATURE_FLAGS

                path = os.path.relpath(os.environ["DEBUGGER_TESTER_INPUT_DATA_PATH"])

                print(f"[repr] If you do not have access to this target, you can manually update \
the test data by overwriting the data in {path} with the following:")

                INPUT_DATA.print_json(
                    BlessMetadata(
                        sys.version, debugger.GetVersionString(), str(FEATURE_FLAGS)
                    )
                )

            if not tested_all_types() or not tested_all_variables():
                quit_with_error(debugger)
            elif BLESS:
                from lldb_providers import FEATURE_FLAGS

                # Only runs if the test contains a repr command, as we don't want to create an input
                # file for a test that won't ever use it.
                INPUT_DATA.save_blessing(
                    BlessMetadata(
                        sys.version, debugger.GetVersionString(), str(FEATURE_FLAGS)
                    )
                )

            flush_all(debugger)

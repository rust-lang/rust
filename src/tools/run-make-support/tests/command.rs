#![cfg(unix)]

use std::ops::ControlFlow;
use std::thread;
use std::time::Duration;

use run_make_support::{cmd, libc, tempfile};
use rustix::io::Errno;
use rustix::process::{Pid, test_kill_process_group};

#[test]
fn run_until_kills_the_processes_that_the_command_started() {
    let mut command = cmd("sh");
    command.args([
        "-c",
        "trap '' HUP; sleep 1000 > /dev/null 2>&1 & echo $$ >&2; echo ready > \"$0\"; wait",
    ]);
    let directory = tempfile::tempdir().unwrap();
    let ready = directory.path().join("ready");
    command.arg(&ready);
    let result = command.run_until(|| match std::fs::read_to_string(&ready) {
        Ok(text) if text == "ready\n" => ControlFlow::Break(()),
        Ok(_) | Err(_) => ControlFlow::Continue(()),
    });
    let ControlFlow::Break(process) = result else {
        panic!("the shell exited by itself");
    };
    let group = Pid::from_raw(process.stderr_utf8().trim().parse().unwrap()).unwrap();
    match test_kill_process_group(group) {
        Err(Errno::SRCH | Errno::PERM) => {}
        result => panic!("the processes are still running: {result:?}"),
    }
}

#[test]
fn run_until_returns_the_output_of_a_command_that_exits_first() {
    let mut command = cmd("sh");
    command.args(["-c", "echo failed >&2; exit 3"]);
    let ControlFlow::Continue(process) = command.run_until(|| ControlFlow::Continue(())) else {
        panic!("the shell was killed");
    };
    assert_eq!(process.stderr_utf8(), "failed\n");
    process.assert_exit_code(3);
}

#[test]
fn run_until_uses_the_configured_streams() {
    let directory = tempfile::tempdir().unwrap();
    let [input, output] = ["input", "output"].map(|name| directory.path().join(name));
    std::fs::write(&input, "text").unwrap();
    let mut command = cmd("sh");
    command.args(["-c", "cat; cat \"$0\" >&2"]).arg(&input);
    command.stdin(std::fs::File::open(&input).unwrap());
    command.stderr(std::fs::File::create(&output).unwrap());
    let ControlFlow::Continue(process) = command.run_until(|| ControlFlow::Continue(())) else {
        panic!("the shell was killed");
    };
    assert_eq!(process.stdout_utf8(), "text");
    assert_eq!(process.stderr_utf8(), "");
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "text");
}

#[test]
fn run_until_closes_a_piped_stdin() {
    let mut command = cmd("cat");
    command.stdin(std::process::Stdio::piped());
    let mut polls = 0;
    let result = command.run_until(|| {
        polls += 1;
        if polls < 1000 { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
    });
    let ControlFlow::Continue(process) = result else { panic!("`cat` waited for input") };
    process.assert_exit_code(0);
}

#[test]
fn run_until_pauses_the_command_while_it_polls() {
    let mut command = cmd("sh");
    command.args(["-c", "while :; do echo >> \"$0\"; done"]);
    let directory = tempfile::tempdir().unwrap();
    let growing = directory.path().join("growing");
    command.arg(&growing);
    let length = || std::fs::metadata(&growing).map_or(0, |metadata| metadata.len());
    let result = command.run_until(|| {
        let before = length();
        thread::sleep(Duration::from_millis(20));
        match before {
            0 => ControlFlow::Continue(()),
            _ => {
                assert!(length() <= before + 1);
                if before < 50 { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
            }
        }
    });
    let ControlFlow::Break(_) = result else { panic!("the shell exited by itself") };
}

#[test]
fn run_until_does_not_take_a_crash_for_its_own_kill() {
    let mut command = cmd("sh");
    command.args(["-c", "kill -SEGV $$"]);
    let result = command.run_until(|| {
        thread::sleep(Duration::from_millis(100));
        ControlFlow::Continue(())
    });
    let ControlFlow::Continue(process) = result else { panic!("the shell was killed") };
    let signal = std::os::unix::process::ExitStatusExt::signal(&process.status());
    assert_eq!(signal, Some(libc::SIGSEGV));
}

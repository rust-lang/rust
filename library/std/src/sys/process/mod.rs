cfg_select! {
    target_family = "unix" => {
        mod unix;
        use unix as imp;
    }
    target_os = "windows" => {
        mod windows;
        use windows as imp;
    }
    target_os = "uefi" => {
        mod uefi;
        use uefi as imp;
    }
    target_os = "motor" => {
        mod motor;
        use motor as imp;
    }
    target_os = "ps3" => {
        mod ps3;
        #[expect(dead_code)]
        mod unsupported;
        mod imp {
            pub use super::ps3::getpid;
            pub use super::unsupported::{
                ChildPipe, Command, CommandArgs, EnvKey, ExitCode, ExitStatus, ExitStatusError,
                Process, Stdio, output, read_output,
            };
        }
    }
    _ => {
        mod unsupported;
        use unsupported as imp;
    }
}

// This module is shared by all platforms, but nearly all platforms except for
// the "normal" UNIX ones leave some of this code unused.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod env;

pub use env::CommandEnvs;
#[unstable(feature = "command_resolved_envs", issue = "149070")]
pub use env::CommandResolvedEnvs;
#[cfg(target_os = "linux")]
pub use imp::PidFd;
pub use imp::{
    ChildPipe, Command, CommandArgs, EnvKey, ExitCode, ExitStatus, ExitStatusError, Process, Stdio,
    getpid, read_output,
};
#[cfg(target_family = "unix")]
pub use imp::{getegid, geteuid, getgid, getgroups, getppid, getuid};

#[cfg(any(
    all(
        target_family = "unix",
        not(any(
            target_os = "espidf",
            target_os = "horizon",
            target_os = "vita",
            target_os = "nuttx",
            target_os = "l4re"
        ))
    ),
    target_os = "windows"
))]
pub fn output(cmd: &mut Command) -> crate::io::Result<(ExitStatus, Vec<u8>, Vec<u8>)> {
    let (mut process, mut pipes) = cmd.spawn(Stdio::MakePipe, false)?;

    drop(pipes.stdin.take());
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    match (pipes.stdout.take(), pipes.stderr.take()) {
        (None, None) => {}
        (Some(out), None) => {
            let res = out.read_to_end(&mut stdout);
            res.unwrap();
        }
        (None, Some(err)) => {
            let res = err.read_to_end(&mut stderr);
            res.unwrap();
        }
        (Some(out), Some(err)) => {
            let res = read_output(out, &mut stdout, err, &mut stderr);
            res.unwrap();
        }
    }

    let status = process.wait()?;
    Ok((status, stdout, stderr))
}

#[cfg(not(any(
    all(
        target_family = "unix",
        not(any(
            target_os = "espidf",
            target_os = "horizon",
            target_os = "vita",
            target_os = "nuttx",
            target_os = "l4re"
        ))
    ),
    target_os = "windows"
)))]
pub use imp::output;

#[cfg(not(target_os = "uefi"))]
pub fn status(cmd: &mut Command) -> crate::io::Result<ExitStatus> {
    let (mut process, mut pipes) = cmd.spawn(Stdio::Inherit, true)?;
    drop(pipes.stdin.take());
    process.wait()
}

#[cfg(target_os = "uefi")]
pub use imp::status;

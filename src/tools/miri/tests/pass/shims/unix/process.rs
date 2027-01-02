//@ignore-target: windows android # No posix_spawnp
//@ignore-target: solaris # `std::process::Command::spawn` implemented without `posix_spawnp`, might have a reason
//@compile-flags: -Zmiri-disable-isolation
//@run-native

use std::process::Command;
use std::thread::sleep;
use std::time::Duration;

/// The simplest use of `std::process::Command`.
fn main() {
    let child = Command::new("echo").arg("test_std_command_spawn").spawn().expect("should work");
    assert!(child.id() > 0);
    // We don't support any form of waiting so let's hope this is enough...
    sleep(Duration::from_millis(100));
}

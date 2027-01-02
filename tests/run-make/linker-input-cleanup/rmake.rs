// An executable does not require a synthetic metadata object.
// Linking must not remove a pre-existing file at that path.

use run_make_support::{rfs, rustc};

fn main() {
    let metadata = "main.rustc_link_metadata.rcgu.o";
    let sentinel = b"unrelated file";

    rfs::write(metadata, sentinel);

    rustc().input("main.rs").run();

    assert_eq!(rfs::read(metadata), sentinel);
}

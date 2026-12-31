//@ build-pass
//@ edition: 2024
//@ compile-flags: -Zmir-opt-level=1

async fn worker() {
    let _unused: [u8; usize::MAX];
}

fn main() {
    drop(worker());
}

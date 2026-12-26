//@ edition: 2021

#![allow(unused)]
#![crate_type = "lib"]

use std::future::Future;

async fn async_fn<'a>(mut a: &'a i32, b: i32) {
    a = &b;
    std::future::pending::<()>().await;
    let _ = a;
}

fn async_move_block<'a>(mut a: &'a i32, b: i32) -> impl Future<Output = ()> + 'a {
    async move {
        a = &b;
        std::future::pending::<()>().await;
        let _ = a;
    }
}

fn async_move_block_two_mutable_captures<'a>(
    mut a: &'a i32,
    mut b: &'a i32,
    x: i32,
    y: i32,
) -> impl Future<Output = ()> + 'a {
    async move {
        a = &x;
        b = &y;
        std::future::pending::<()>().await;
        let _ = (a, b);
    }
}

fn async_move_block_two_lifetimes<'a, 'b>(mut a: &'a i32, b: &'b i32) {
    let _future = async move {
        a = b;
        std::future::pending::<()>().await;
        let _ = a;
    };
}

// Ensure erased regions nested inside ADT fields are handled.
struct Wrap<'a> {
    r: &'a i32,
}

fn async_move_struct_capture<'a>(
    mut s: Wrap<'a>,
    b: i32,
) -> impl Future<Output = ()> + 'a {
    async move {
        s = Wrap { r: &b };
        std::future::pending::<()>().await;
        let _ = s;
    }
}

// Reassigning a captured mutable reference must remain valid.
fn async_move_mut_ref_capture<'a>(
    mut a: &'a mut i32,
    b: &'a mut i32,
) -> impl Future<Output = ()> + 'a {
    async move {
        a = b;
        std::future::pending::<()>().await;
        let _ = a;
    }
}

fn by_ref_mut_capture<'a>(mut a: &'a i32) -> impl Future<Output = ()> + 'a {
    async { //~ ERROR async block may outlive the current function
        a = &1;
    }
}

fn normal_fn<'a>(mut a: &'a i32, b: i32) {
    a = &b; //~ ERROR `b` does not live long enough
}

fn async_move_block_leaks<'a>(mut a: &'a i32, b: i32) -> impl Future<Output = &'a i32> + 'a {
    async move {
        a = &b;
        a //~ ERROR cannot return value referencing local data `b`
    }
}

use std::sync::OnceLock;
use std::sync::mpmc::{Receiver, Sender, channel};
use std::thread::{self, Scope};

pub static JEMALLOC_THREAD_HOOK: OnceLock<fn()> = OnceLock::new();

pub(super) struct CodegenThreadPool<'scope, 'env, F: FnOnce() + Send + 'scope> {
    sender: Sender<F>,
    receiver: Receiver<F>,
    threads_spawned: usize,
    thread_name: String,
    stack_size: usize,
    scope: &'scope Scope<'scope, 'env>,
}

impl<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope> core::fmt::Debug
    for CodegenThreadPool<'scope, 'env, F>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodegenThreadPool")
            .field("sender", &self.sender)
            .field("receiver", &self.receiver)
            .field("threads_spawned", &self.threads_spawned)
            .field("thread_name", &self.thread_name)
            .field("stack_size", &self.stack_size)
            .field("scope", &self.scope)
            .finish()
    }
}

impl<'scope, 'env: 'scope, F: FnOnce() + Send + 'scope> CodegenThreadPool<'scope, 'env, F> {
    pub(super) fn new(
        stack_size: usize,
        thread_name: String,
        scope: &'scope Scope<'scope, 'env>,
    ) -> Self {
        let (sender, receiver) = channel();
        Self { sender, receiver, threads_spawned: 0, thread_name, stack_size, scope }
    }

    pub(super) fn spawn(&mut self, f: F, running_with_any_token: usize) {
        if running_with_any_token < self.threads_spawned {
            self.sender
                .send(f)
                .expect("unbounded channel that cannot be closed, as this pool owns a receiver")
        } else {
            let receiver = self.receiver.clone();
            thread::Builder::new()
                .name(self.thread_name.clone())
                .stack_size(self.stack_size)
                .spawn_scoped(self.scope, move || {
                    f();
                    loop {
                        JEMALLOC_THREAD_HOOK.get().inspect(|hook| hook());
                        let Ok(f) = receiver.recv() else {
                            break;
                        };
                        f();
                    }
                })
                .expect("failed to spawn work thread");
            self.threads_spawned += 1;
        }
    }
}

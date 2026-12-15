# `daemon`

The tracking issue for this feature is: FIXME FILL IN WHEN TRACKING ISSUE IS MADE

------------------------

When rustc is passed the `-Z daemon`, it will try to connect via unix socket to an existing rustc daemon process,
and forward its compilation config to the daemon. If no such socket exists, rustc will fork itself and keep running as a daemon.

To kill the currently running daemon, `-Z daemon=kill` can be used. This option will kill the running daemon if there
is one, and perform no compilation regardless.

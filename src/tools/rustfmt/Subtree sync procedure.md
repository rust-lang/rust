# `rustfmt` subtree sync procedure

`rustfmt` is using [Josh] to perform subtree synces with the `rust-lang/rust` repository.

[Josh]: https://josh-project.dev/docs/intro.html

## Tooling

The [`josh-sync`][josh-sync] tool is used as a wrapper on top of Josh to help automate the subtree
sync process (both pulls and pushes). You can install it with `cargo install --git https://github.com/rust-lang/josh-sync`.

[josh-sync]: https://github.com/rust-lang/josh-sync

## Subtree pull direction: syncing changes from `rust-lang/rust` to `rustfmt`

1. Be in a `rustfmt` checkout
2. Checkout the latest `main` branch from upstream
3. Create a new branch that will be used for the sync
4. Run `rustc-josh-sync pull`
5. Confirm the creation of a PR directly by `rustc-josh-sync`, or create a PR to `rust-lang/rustfmt` repository

> [!CAUTION]
>
> For now, do not use the `--allow-noop` option of `rustc-josh-sync`. See
> <https://rust-lang.zulipchat.com/#narrow/channel/242791-t-infra/topic/Nightly.20sync.20mode.20of.20josh-sync.20issue/with/633238190>.

The `rustfmt` maintainers will run Diff Check against the PR to catch any unexpected formatting changes.

- Maintainers should trigger Diff-Check for the combinations of Edition {2021, 2024} x Style
  Edition {2021, 2024}.

Once Diff Check failures are investigated and are resolved, the PR can then be merged.

### (Where applicable) Update changelog and bump rustfmt version number

Where applicable, we may need to update the CHANGELOG entries with merged PRs (both in `rustfmt`
repository and also in the `rust-lang/rust` `rustfmt` subtree that was included in the subtree-push
merge), and then bump rustfmt version number.

The commit that bumps the `rustfmt` version should be tagged with the same version. The tag should
be *signed* and *verified in GitHub*. You will need to [tell `git` about your signing
key](https://docs.github.com/en/authentication/managing-commit-signature-verification/telling-git-about-your-signing-key)
then use it to [sign the
tag](https://git-scm.com/book/en/v2/Git-Tools-Signing-Your-Work#_signing_tags). To ensure you don't
forget to sign any tag you should set the [`tag.gpgSign` config
value](https://git-scm.com/docs/git-config#Documentation/git-config.txt-taggpgSign):

```
$ git config set --local tag.gpgSign true
```

To *verify* the commit in Github you will need to ensure the email address [associated with the
key](https://docs.github.com/en/authentication/managing-commit-signature-verification/associating-an-email-with-your-gpg-key)
matches your committer email address.

As an example, commit `c27c61ad51fc4d312155b9848dad8e6410321e86` bumped the version to `v1.12.0`, so
to tag it:

```
# create the signed tag
$ git tag --message 'v1.12.0' v1.12.0 c27c61ad51fc4d312155b9848dad8e6410321e86
# sanity check: verify the tag's signature
$ git tag --verify v1.12.0
# push the tag
$ git push origin 'refs/tags/v1.12.0:refs/tags/v1.12.0'
```

## Subtree push direction: syncing changes from `rustfmt` to `rust-lang/rust`

1. Be in a `rustfmt` checkout
2. Checkout the latest `main` branch from upstream
3. Run `rustc-josh-sync push <branch-name> <github-username>`
   - Josh will push the changes to a branch with the given name in your `<github-username>/rust` fork of `rust-lang/rust`.
4. Follow the prompt of `rustc-josh-sync` to open a PR to `rust-lang/rust`, or create the PR manually.

**Make sure to minimize the time between a pull and a subsequent push to avoid unnecessary complications.**

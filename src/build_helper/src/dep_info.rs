use std::str::FromStr;

use camino::Utf8PathBuf;
use indexmap::IndexSet;
use rustc_hash::FxBuildHasher;

#[derive(Debug, Eq, PartialEq)]
pub struct MakeDepInfo(pub FxIndexSet<Utf8PathBuf>);

type FxIndexSet<T> = IndexSet<T, FxBuildHasher>;

impl FromStr for MakeDepInfo {
    type Err = String;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let mut prerequisites = FxIndexSet::default();
        let mut files = FxIndexSet::default();
        for line in input.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let (target, rule) = split_target(line)
                .ok_or_else(|| format!("Make dep-info rule has no target separator: `{line}`"))?;
            if rule.trim().is_empty() {
                files.insert(Utf8PathBuf::from(target));
                continue;
            }

            let mut path = String::new();
            let mut characters = rule.chars().peekable();
            while let Some(character) = characters.next() {
                match (character, characters.peek().copied()) {
                    ('\\', Some(' ')) => {
                        characters.next();
                        path.push(' ');
                    }
                    (character, _) if character.is_ascii_whitespace() => {
                        if !path.is_empty() {
                            prerequisites.insert(Utf8PathBuf::from(std::mem::take(&mut path)));
                        }
                    }
                    (character, _) => path.push(character),
                }
            }
            if !path.is_empty() {
                prerequisites.insert(Utf8PathBuf::from(path));
            }
        }

        if files.is_empty() { Ok(Self(prerequisites)) } else { Ok(Self(files)) }
    }
}

fn split_target(line: &str) -> Option<(String, &str)> {
    let mut target = String::new();
    let mut rest = line;
    loop {
        let unescaped = rest.trim_start_matches('\\');
        let backslashes = rest.len() - unescaped.len();
        let mut characters = unescaped.chars();
        let next = characters.next()?;
        let (literal, escaped) = match next {
            ' ' | '\t' | '#' | ':' => (backslashes / 2, backslashes % 2 == 1),
            _ => (backslashes, false),
        };
        target.extend(std::iter::repeat_n('\\', literal));
        rest = characters.as_str();
        match next {
            ':' if !escaped && (rest.is_empty() || rest.starts_with([' ', '\t'])) => {
                return Some((target, rest));
            }
            '$' => rest = rest.strip_prefix('$').unwrap_or(rest),
            _ => {}
        }
        target.push(next);
    }
}

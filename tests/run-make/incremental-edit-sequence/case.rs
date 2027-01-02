use std::fmt;
use std::str::FromStr;

use crate::edits::EditKind;
use crate::model::{Edit, Inapplicable, Model, Outcome};
use crate::parse::{Parse, ParseError, Text, choices, parsed_enums};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Case {
    pub(crate) start: Start,
    pub(crate) edits: Vec<Edit>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Start {
    pub(crate) mir: MirEmission,
    pub(crate) base: Base,
    pub(crate) setup: Vec<Edit>,
}

choices! {
    MirEmission { Emitted, Omitted }
}

parsed_enums! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    Base { Bare, Connected }
}

impl Start {
    pub(crate) fn model(&self) -> Result<Model, Inapplicable> {
        let mut model = match self.base {
            Base::Bare => Model::initial(),
            Base::Connected => Model::connected(),
        };
        for edit in &self.setup {
            model.apply(edit)?;
        }
        match model.outcome(self.mir) {
            Outcome::Runs { probe: _ } | Outcome::Checks => Ok(model),
            Outcome::Rejected { krate: _ } => Err(Inapplicable),
        }
    }
}

impl Case {
    pub(crate) fn check(&self) -> Result<(), Inapplicable> {
        let mut model = self.start.model()?;
        for edit in &self.edits {
            model.apply(edit)?;
        }
        Ok(())
    }

    pub(crate) fn all_edits(&self) -> impl Iterator<Item = &Edit> {
        self.start.setup.iter().chain(&self.edits)
    }

    pub(crate) fn only(&self, wanted: &[EditKind]) -> Result<Case, Inapplicable> {
        let keep = |edits: &[Edit]| -> Vec<Edit> {
            let last = self.edits.last();
            let is_wanted = |edit: &Edit| {
                last == Some(edit)
                    || edit.parts().into_iter().any(|edit| wanted.contains(&EditKind::of(edit)))
            };
            edits.iter().filter(|edit| is_wanted(edit)).cloned().collect()
        };
        let start = Start { setup: keep(&self.start.setup), ..self.start.clone() };
        let case = Case { start, edits: keep(&self.edits) };
        case.check()?;
        Ok(case)
    }

    pub(crate) fn smaller(&self) -> Vec<Case> {
        let Case { start, edits } = self;
        let edits = shorter(edits).into_iter().map(|edits| Case { start: start.clone(), edits });
        let mut cases: Vec<Case> = edits.collect();
        let setups = shorter(&start.setup).into_iter();
        let mut starts: Vec<Start> = setups.map(|setup| Start { setup, ..start.clone() }).collect();
        match start.base {
            Base::Bare => {}
            Base::Connected => starts.push(Start { base: Base::Bare, ..start.clone() }),
        }
        match start.mir {
            MirEmission::Omitted => {}
            MirEmission::Emitted => {
                starts.push(Start { mir: MirEmission::Omitted, ..start.clone() });
            }
        }
        cases.extend(starts.into_iter().map(|start| Case { start, edits: self.edits.clone() }));
        cases.retain(|case| match case.check() {
            Ok(()) => true,
            Err(Inapplicable) => false,
        });
        cases
    }
}

fn shorter(edits: &[Edit]) -> Vec<Vec<Edit>> {
    let mut histories = Vec::new();
    let mut size = edits.len();
    while size > 0 {
        for first in (0..edits.len()).step_by(size) {
            let end = (first + size).min(edits.len());
            histories.push([&edits[..first], &edits[end..]].concat());
        }
        size /= 2;
    }
    for (index, edit) in edits.iter().enumerate() {
        for smaller in smaller_batches(edit) {
            let mut edits = edits.to_vec();
            edits[index] = smaller;
            histories.push(edits);
        }
    }
    histories
}

fn smaller_batches(edit: &Edit) -> Vec<Edit> {
    let Edit::Batch(edits) = edit else { return Vec::new() };
    (0..edits.len())
        .map(|index| {
            let mut rest = edits.clone();
            rest.remove(index);
            match <[Edit; 1]>::try_from(rest) {
                Ok([edit]) => edit,
                Err(rest) => Edit::Batch(rest),
            }
        })
        .collect()
}

impl fmt::Display for Case {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Case { start: Start { mir, base, setup }, edits } = self;
        write!(f, "{mir:?} {base:?} {setup:?} {edits:?}")
    }
}

impl FromStr for Case {
    type Err = ParseError;

    fn from_str(text: &str) -> Result<Case, ParseError> {
        let mut text = Text { rest: text.trim() };
        let mir = MirEmission::parse(&mut text)?;
        let base = Base::parse(&mut text)?;
        let setup = Vec::parse(&mut text)?;
        let edits = Vec::parse(&mut text)?;
        match text.rest {
            "" => Ok(Case { start: Start { mir, base, setup }, edits }),
            _ => Err(text.error()),
        }
    }
}

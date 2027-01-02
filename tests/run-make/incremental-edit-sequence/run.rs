use std::cell::RefCell;
use std::panic::{self, AssertUnwindSafe};

use crate::case::Case;
use crate::history::History;
use crate::ledger::{Failure, Witness, without_numbers};
use crate::model::{Damage, KillPoint};
use crate::self_test::Fault;

#[derive(Debug)]
pub(crate) struct Ended;

pub(crate) struct RunLog {
    pub(crate) phase: Phase,
    pub(crate) case: Case,
    pub(crate) failures: Vec<LoggedFailure>,
    pub(crate) kills: Vec<(KillPoint, Kill)>,
    pub(crate) damages: Vec<(Damage, Hit)>,
}

pub(crate) struct LoggedFailure {
    pub(crate) failure: Failure,
    pub(crate) case: Case,
    pub(crate) phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Applying,
    Undoing,
}

pub(crate) enum Until<'a> {
    Undone,
    Failed(&'a dyn Fn(&Failure) -> bool, Phase),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kill {
    Landed,
    Strayed,
    Missed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hit {
    Damaged,
    NothingToDamage,
}

impl RunLog {
    pub(crate) fn push(&mut self, failure: Failure) {
        let (case, phase) = (self.case.clone(), self.phase);
        self.failures.push(LoggedFailure { failure, case, phase });
    }
}

pub(crate) fn run_case(fault: Option<Fault>, case: &Case, until: Until<'_>) -> RunLog {
    let log = RefCell::new(RunLog {
        phase: Phase::Applying,
        case: Case { start: case.start.clone(), edits: Vec::new() },
        failures: Vec::new(),
        kills: Vec::new(),
        damages: Vec::new(),
    });
    let check = || match until {
        Until::Failed(is_wanted, _) => {
            let log = log.borrow();
            match log.failures.iter().find(|logged| is_wanted(&logged.failure)) {
                Some(_) => Err(Ended),
                None => Ok(()),
            }
        }
        Until::Undone => Ok(()),
    };
    let run = || {
        let (mut history, baseline) = History::start(fault, &case.start, &log)?;
        check()?;
        for edit in &case.edits {
            history.apply(edit.clone())?;
            check()?;
        }
        match until {
            Until::Failed(_, Phase::Applying) => return Err(Ended),
            Until::Failed(_, Phase::Undoing) | Until::Undone => {}
        }
        history.restore(baseline)
    };
    match panic::catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(()) | Err(Ended)) => {}
        Err(payload) => {
            let message = match (payload.downcast_ref::<String>(), payload.downcast_ref::<&str>()) {
                (Some(message), _) => message.as_str(),
                (None, Some(message)) => *message,
                (None, None) => "the payload is not a string",
            };
            log.borrow_mut().push(Failure {
                witness: Witness::HarnessIntegrity,
                subject: without_numbers(message.lines().next().unwrap_or_default()),
                details: message.to_owned(),
                context: String::new(),
            });
        }
    }
    log.into_inner()
}

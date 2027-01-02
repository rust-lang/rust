use run_make_support::regex::Regex;

use crate::model::FxIndexSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Witness {
    MutationInversePairing,
    EdgeLocalScheduling,
    ObservationRecorded,
    IncrementalCompilation,
    OutputsWritten,
    ModelProbeAgreement,
    CleanIncrementalProbeEquivalence,
    ArtifactRestoration,
    CleanBuildAgreement,
    CleanIncrementalMirEquivalence,
    CleanIncrementalMirOrder,
    ModelOutcomeAgreement,
    CleanIncrementalAcceptanceEquivalence,
    CleanIncrementalMetadataEquality,
    CleanIncrementalCodegenEquality,
    CleanIncrementalDiagnosticsEquality,
    ExpectedIncrementalState,
    CodegenUnitReuse,
    DamageReported,
    PlainBuildAgreement,
    HarnessIntegrity,
}

#[derive(Clone, Debug)]
pub(crate) struct Failure {
    pub(crate) witness: Witness,
    pub(crate) subject: String,
    pub(crate) details: String,
    pub(crate) context: String,
}

impl Failure {
    pub(crate) fn signature(&self) -> String {
        format!("{:?}: {}", self.witness, self.subject)
    }

    pub(crate) fn fingerprint(&self) -> String {
        // With several threads, one crash can have different backtraces.
        let backtrace = Regex::new(r"(?m)^stack backtrace:\n( .*\n)*").unwrap();
        let details = backtrace.replace_all(&self.details, "");
        let mut lines: FxIndexSet<String> = details.lines().map(without_numbers).collect();
        lines.sort_unstable();
        let lines: Vec<String> = [self.signature()].into_iter().chain(lines).collect();
        lines.join("\n")
    }
}

pub(crate) fn without_numbers(text: &str) -> String {
    let session = Regex::new(r"\bs-[0-9a-z]+-[0-9a-z]+-(final|working)\b").unwrap();
    let text = session.replace_all(text, "SESSION");
    let text = Regex::new(r"\b[0-9]+\b").unwrap().replace_all(&text, "N");
    let text = Regex::new(r"\b[0-9a-z]{20,}\b").unwrap().replace_all(&text, "HASH");
    Regex::new("[0-9]+").unwrap().replace_all(&text, "N").into_owned()
}

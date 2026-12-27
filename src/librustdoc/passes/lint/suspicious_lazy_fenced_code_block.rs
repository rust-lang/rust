use std::ops::Range;

use rustc_errors::DiagDecorator;
use rustc_hir::HirId;
use rustc_resolve::rustdoc::pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use rustc_resolve::rustdoc::source_span_for_markdown_range;

use crate::clean::Item;
use crate::core::DocContext;

pub(crate) fn visit_item(cx: &DocContext<'_>, item: &Item, hir_id: HirId, dox: &str) {
    let options = Options::ENABLE_FOOTNOTES;
    let mut parser = Parser::new_ext(dox, options).into_offset_iter().peekable();
    if dox.contains("\t") {
        // not supported
        return;
    }
    enum Container {
        List { indent: usize },
        BlockQuote,
        FencedCodeBlock { fence_char: char, fence_count: usize, first_line_end: usize },
        IndentedCodeBlock,
        Unknown,
    }
    let mut containers = vec![];
    'outer: while let Some((event, range)) = parser.next() {
        match event {
            Event::Start(Tag::List(..)) => {}
            Event::Start(Tag::BlockQuote(..)) => {
                containers.push(Container::BlockQuote);
            }
            Event::Start(Tag::Item) => {
                let indent = if let Some((next_event, next_range)) = parser.peek() {
                    let next_start = match next_event {
                        Event::End(TagEnd::Item) => next_range.end,
                        _ => next_range.start,
                    };
                    if let Some(refdefrange) = looks_like_refdef(dox, range.start..next_start) {
                        refdefrange.start - range.start
                    } else {
                        let mut start = next_range.start;
                        if start > 0 && dox.as_bytes().get(start - 1) == Some(&b'\\') {
                            // backslashes aren't in the event stream...
                            start -= 1;
                        }

                        start.saturating_sub(range.start)
                    }
                } else {
                    0
                };
                containers.push(Container::List { indent });
            }
            Event::Start(Tag::CodeBlock(ref kind)) => {
                if let CodeBlockKind::Fenced(..) = kind {
                    let fence_char = dox[range.start..].chars().next().unwrap();
                    let fence_count =
                        dox[range.start..].chars().take_while(|c| *c == fence_char).count();
                    let first_line_end = dox[range.start..]
                        .bytes()
                        .take_while(|c| *c != b'\r' && *c != b'\n')
                        .count()
                        + range.start;
                    containers.push(Container::FencedCodeBlock {
                        fence_char,
                        fence_count,
                        first_line_end,
                    });
                } else {
                    containers.push(Container::IndentedCodeBlock);
                }
            }
            Event::End(TagEnd::CodeBlock) => match containers.pop() {
                Some(Container::FencedCodeBlock { fence_char, fence_count, first_line_end }) => {
                    let mut last_line_start = range.end;
                    while last_line_start != 0
                        && dox.as_bytes()[last_line_start - 1] != b'\r'
                        && dox.as_bytes()[last_line_start - 1] != b'\n'
                    {
                        last_line_start -= 1;
                    }
                    let mut undelimited_container = false;
                    for container in &containers {
                        match container {
                            Container::List { indent } => {
                                let indentation: String =
                                    std::iter::repeat_n(' ', *indent).collect();
                                if !dox[last_line_start..range.end].starts_with(&indentation) {
                                    undelimited_container = true;
                                    break;
                                }
                                last_line_start += indent;
                            }
                            Container::BlockQuote => {
                                let mut indent = 0;
                                while indent < 4 && dox[last_line_start..range.end].starts_with(' ')
                                {
                                    indent += 1;
                                    last_line_start += 1;
                                }
                                if !dox[last_line_start..range.end].starts_with('>') {
                                    undelimited_container = true;
                                    break;
                                }
                                last_line_start += 1;
                                if !dox[last_line_start..range.end].starts_with(' ') {
                                    last_line_start += 1;
                                }
                            }
                            // not supported
                            _ => break 'outer,
                        }
                    }
                    let fence: String = std::iter::repeat_n(fence_char, fence_count).collect();
                    if undelimited_container
                        || first_line_end == range.end
                        || dox[last_line_start..range.end].trim() != fence
                    {
                        let Some((span, _)) = source_span_for_markdown_range(
                            cx.tcx,
                            dox,
                            &range,
                            &item.attrs.doc_strings,
                        ) else {
                            break 'outer;
                        };
                        cx.tcx.emit_node_span_lint(
                            crate::lint::SUSPICIOUS_LAZY_FENCED_CODE_BLOCK,
                            hir_id,
                            span,
                            DiagDecorator(|lint| {
                                lint.primary_message("unclosed fenced code block");
                            }),
                        );
                        break 'outer;
                    }
                }
                Some(Container::IndentedCodeBlock) => {}
                _ => unreachable!(),
            },
            Event::Start(..) => {
                containers.push(Container::Unknown);
            }
            Event::End(..) => {
                containers.pop();
            }
            _ => {}
        }
    }
}

fn looks_like_refdef(doc: &str, range: Range<usize>) -> Option<Range<usize>> {
    if range.end < range.start {
        return None;
    }

    let offset = range.start;
    let mut iterator = doc.as_bytes()[range].iter().copied().enumerate();
    let mut start = None;
    while let Some((i, byte)) = iterator.next() {
        match byte {
            b'\\' => {
                iterator.next();
            }
            b'[' => {
                start = Some(i + offset);
            }
            b']' if let Some(start) = start
                && doc.as_bytes().get(i + offset + 1) == Some(&b':') =>
            {
                return Some(start..i + offset + 1);
            }
            _ => {}
        }
    }
    None
}

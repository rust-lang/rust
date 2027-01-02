use std::cmp::Ordering;

use askama::Template;

use super::Context;
use crate::clean;
use crate::html::markdown::{IdMap, MarkdownWithToc};
use crate::html::render::print_item::compare_names;

#[derive(Template)]
#[template(path = "sidebar.html")]
pub(super) struct Sidebar<'a> {
    pub(super) title_prefix: &'static str,
    pub(super) title: &'a str,
    pub(super) is_crate: bool,
    pub(super) parent_is_crate: bool,
    pub(super) is_mod: bool,
    pub(super) blocks: &'a [LinkBlock],
    pub(super) path: String,
}

impl Sidebar<'_> {
    /// Only create a `<section>` if there are any blocks
    /// which should actually be rendered.
    pub fn should_render_blocks(&self) -> bool {
        self.blocks.iter().any(LinkBlock::should_render)
    }
}

#[derive(Debug, PartialEq, Eq)]
#[repr(usize)]
// IMPORTANT: The order of the variants is VERY important as it determines the order in which they
// are displayed in the sidebar. Be careful if you change it!
pub(crate) enum SidebarHeading {
    Sections,
    CrateItems,
    ModuleItems,
    AliasedType,
    Fields,
    TupleFields,
    Variants,
    RequiredAssociatedConstants,
    ProvidedAssociatedConstants,
    RequiredAssociatedTypes,
    ProvidedAssociatedTypes,
    RequiredMethods,
    ProvidedMethods,
    AssociatedConstants,
    AssociatedTypes,
    AssociatedFunctions,
    Methods,
    /// The `String` is the name of the type we're dereferencing to.
    Deref(String),
    TraitImplementations,
    AutoTraitImplementations,
    BlanketImplementations,
    DynCompatibility,
    ForeignTypesImplementations,
    Implementors,
    AutoImplementors,
}

impl SidebarHeading {
    pub(crate) fn as_usize(&self) -> usize {
        // SAFETY: `#[repr(usize)]` guarantees that it works.
        unsafe { *(self as *const Self).cast::<usize>() }
    }

    pub(crate) fn as_str(&self) -> String {
        match self {
            Self::CrateItems => "Crate Items".to_string(),
            Self::ModuleItems => "Module Items".to_string(),
            Self::Sections => "Sections".to_string(),
            Self::AliasedType => "Aliased Type".to_string(),
            Self::Fields => "Fields".to_string(),
            Self::TupleFields => "Tuple Fields".to_string(),
            Self::Variants => "Variants".to_string(),
            Self::RequiredAssociatedConstants => "Required Associated Constants".to_string(),
            Self::ProvidedAssociatedConstants => "Provided Associated Constants".to_string(),
            Self::RequiredAssociatedTypes => "Required Associated Types".to_string(),
            Self::ProvidedAssociatedTypes => "Provided Associated Types".to_string(),
            Self::RequiredMethods => "Required Methods".to_string(),
            Self::ProvidedMethods => "Provided Methods".to_string(),
            Self::AssociatedConstants => "Associated Constants".to_string(),
            Self::AssociatedTypes => "Associated Types".to_string(),
            Self::AssociatedFunctions => "Associated Functions".to_string(),
            Self::Methods => "Methods".to_string(),
            Self::Deref(into) => format!("Methods from {into}"),
            Self::TraitImplementations => "Trait Implementations".to_string(),
            Self::AutoTraitImplementations => "Auto Trait Implementations".to_string(),
            Self::BlanketImplementations => "Blanket Implementations".to_string(),
            Self::DynCompatibility => "Dyn Compatibility".to_string(),
            Self::ForeignTypesImplementations => "Implementations on Foreign Types".to_string(),
            Self::Implementors => "Implementors".to_string(),
            Self::AutoImplementors => "Auto Implementors".to_string(),
        }
    }
}

impl PartialOrd for SidebarHeading {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.as_usize().cmp(&other.as_usize()))
    }
}

impl Ord for SidebarHeading {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_usize().cmp(&other.as_usize())
    }
}

/// A sidebar section such as 'Methods'.
#[derive(Debug, PartialEq, Eq, Ord)]
pub(crate) struct LinkBlock {
    /// The name of this section, e.g. 'Methods'
    /// as well as the link to it, e.g. `#implementations`.
    /// Will be rendered inside an `<h3>` tag
    pub heading_kind: SidebarHeading,
    pub heading_id: String,
    pub class: &'static str,
    pub links: Vec<Link>,
    /// Render the heading even if there are no links
    pub force_render: bool,
}

impl PartialOrd for LinkBlock {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.heading_kind.partial_cmp(&other.heading_kind)
    }
}

impl LinkBlock {
    pub fn new(
        heading_kind: SidebarHeading,
        heading_id: String,
        class: &'static str,
        links: Vec<Link>,
    ) -> Self {
        Self { heading_kind, heading_id, links, class, force_render: false }
    }

    pub fn forced(heading_kind: SidebarHeading, heading_id: String, class: &'static str) -> Self {
        Self { heading_kind, heading_id, links: vec![], class, force_render: true }
    }

    pub fn should_render(&self) -> bool {
        self.force_render || !self.links.is_empty()
    }

    pub fn add_link(&mut self, link: Link) {
        self.links.push(link);
    }
}

/// A link to an item. Content should not be escaped.
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub(crate) struct Link {
    /// The content for the anchor tag and title attr
    pub name: String,
    /// The content for the anchor tag (if different from name)
    pub name_html: Option<String>,
    /// The id of an anchor within the page (without a `#` prefix)
    pub href: String,
    /// Nested list of links (used only in top-toc)
    pub children: Vec<Link>,
}

impl Link {
    pub fn new(href: impl Into<String>, name: impl Into<String>) -> Self {
        Self { href: href.into(), name: name.into(), children: vec![], name_html: None }
    }
}

impl Ord for Link {
    fn cmp(&self, other: &Self) -> Ordering {
        match compare_names(self.name.as_str(), other.name.as_str()) {
            Ordering::Equal => {}
            result => return result,
        }
        (&self.name_html, &self.href, &self.children).cmp(&(
            &other.name_html,
            &other.href,
            &other.children,
        ))
    }
}

impl PartialOrd for Link {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(crate) mod filters {
    use std::fmt::{self, Display};

    use askama::filters::Safe;

    use crate::html::escape::EscapeBodyTextWithWbr;

    #[askama::filter_fn]
    pub(crate) fn wrapped(
        v: impl Display,
        _: &dyn askama::Values,
    ) -> askama::Result<Safe<impl Display>> {
        let string = v.to_string();
        Ok(Safe(fmt::from_fn(move |f| EscapeBodyTextWithWbr(&string).fmt(f))))
    }
}

pub(super) fn docblock_toc(cx: &Context<'_>, it: &clean::Item) -> Option<LinkBlock> {
    let (toc, _) = MarkdownWithToc {
        content: &it.doc_value(),
        links: &it.links(cx),
        ids: &mut IdMap::new(),
        error_codes: cx.codes,
        edition: cx.edition(),
        playground: &cx.playground,
    }
    .into_parts();
    let links: Vec<Link> = toc
        .entries
        .into_iter()
        .map(|entry| Link {
            name_html: if entry.html == entry.name { None } else { Some(entry.html) },
            name: entry.name,
            href: entry.id,
            children: entry
                .children
                .entries
                .into_iter()
                .map(|entry| Link {
                    name_html: if entry.html == entry.name { None } else { Some(entry.html) },
                    name: entry.name,
                    href: entry.id,
                    // Only a single level of nesting is shown here.
                    // Going the full six could break the layout,
                    // so we have to cut it off somewhere.
                    children: vec![],
                })
                .collect(),
        })
        .collect();
    if links.is_empty() {
        None
    } else {
        Some(LinkBlock::new(SidebarHeading::Sections, String::new(), "top-toc", links))
    }
}

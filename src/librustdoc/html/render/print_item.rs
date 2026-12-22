use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt::{self, Display, Write as _};
use std::iter;
use std::rc::Rc;

use askama::Template;
use rustc_abi::VariantIdx;
use rustc_ast::join_path_syms;
use rustc_attr_ir::NotableTraitColor;
use rustc_data_structures::fx::{FxHashMap, FxIndexMap, FxIndexSet};
use rustc_hir as hir;
use rustc_hir::def::{CtorKind, MacroKinds};
use rustc_hir::def_id::DefId;
use rustc_index::IndexVec;
use rustc_middle::ty::{self, TyCtxt};
use rustc_span::hygiene::MacroKind;
use rustc_span::symbol::Symbol;
use tracing::{debug, info};

use super::type_layout::document_type_layout;
use super::{
    AssocItemLink, AssocItemRender, Context, ImplLinks, ImplRenderingParameters, ImplsLinks,
    RenderMode, collect_paths_for_type, document, ensure_trailing_slash,
    get_filtered_impls_for_reference, item_ty_to_section, notable_traits_button,
    notable_traits_json, render_all_impls, render_assoc_item, render_assoc_items,
    render_assoc_items_with_aliased_type, render_attributes_in_code, render_impl,
    render_repr_attribute_in_code, render_rightside, render_stability_since_raw,
    render_stability_since_raw_with_extra, write_section_heading,
};
use crate::clean::{self, ItemKind};
use crate::config::ModuleSorting;
use crate::display::{Joined as _, MaybeDisplay as _};
use crate::formats::Impl;
use crate::formats::item_type::ItemType;
use crate::html::escape::{Escape, EscapeBodyTextWithWbr};
use crate::html::format::{
    Ending, PrintWithSpace, full_print_fn_decl, print_abi_with_space, print_constness_with_space,
    print_generic_bound, print_generics, print_impl, print_import, print_path, print_type,
    print_where_clause, visibility_print_with_space,
};
use crate::html::markdown::{HeadingOffset, MarkdownSummaryLine};
use crate::html::render::sidebar::filters;
use crate::html::render::{document_full, document_item_info, notable_trait_badges};
use crate::html::url_parts_builder::UrlPartsBuilder;

const ITEM_TABLE_OPEN: &str = "<dl class=\"item-table\">";
const REEXPORTS_TABLE_OPEN: &str = "<dl class=\"item-table reexports\">";
const ITEM_TABLE_CLOSE: &str = "</dl>";

// A component in a `use` path, like `string` in std::string::ToString
struct PathComponent {
    path: String,
    name: Symbol,
}

struct NotableTraitBadgeVars {
    name: String,
    full_path: String,
    /// Relative URL to the trait page, or `None` when not linkable.
    href: Option<String>,
    /// Name of the `.notable-trait-badge-{color}` color class.
    color: NotableTraitColor,
}

#[derive(Template)]
#[template(path = "print_item.html")]
struct ItemVars<'a> {
    typ: &'a str,
    name: &'a str,
    item_type: &'a str,
    path_components: Vec<PathComponent>,
    stability_since_raw: &'a str,
    notable_trait_badges: Vec<NotableTraitBadgeVars>,
    src_href: Option<&'a str>,
}

#[derive(Debug, PartialEq, Eq, Ord)]
#[repr(usize)]
#[allow(dead_code)] // FIXME
// IMPORTANT: The order of the variants is VERY important as it determines the order in which they
// are displayed in the sidebar. Be careful if you change it!
pub(crate) enum SidebarHeading {
    CrateItems,
    ModuleItems,
    Sections,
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn empty() -> Self {
        Link::new(String::new(), String::new())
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

pub(super) fn print_item(
    cx: &Context<'_>,
    item: &clean::Item,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    debug_assert!(!item.is_stripped());

    let sidebar_links = Rc::clone(&sidebar_links);
    fmt::from_fn(move |buf| {
        let typ = match item.kind {
            ItemKind::Module(_) if item.is_crate() => "Crate ",
            ItemKind::Module(_) => "Module ",
            ItemKind::Function(..) | ItemKind::ForeignFunction(..) => "Function ",
            ItemKind::Trait(..) => "Trait ",
            ItemKind::Struct(..) => "Struct ",
            ItemKind::Union(..) => "Union ",
            ItemKind::Enum(..) => "Enum ",
            ItemKind::TypeAlias(..) => "Type Alias ",
            ItemKind::DeclMacro(..) => "Macro ",
            ItemKind::ProcMacro(ref mac) => match mac.kind {
                MacroKind::Bang => "Macro ",
                MacroKind::Attr => "Attribute Macro ",
                MacroKind::Derive => "Derive Macro ",
            },
            ItemKind::PrimitiveType(..) => "Primitive Type ",
            ItemKind::Static(..) | ItemKind::ForeignStatic(..) => "Static ",
            ItemKind::Constant(..) => "Constant ",
            ItemKind::ForeignType => "Foreign Type ",
            ItemKind::Keyword => "Keyword ",
            ItemKind::Attribute => "Attribute ",
            ItemKind::TraitAlias(..) => "Trait Alias ",
            _ => {
                // We don't generate pages for any other type.
                unreachable!();
            }
        };
        let stability_since_raw =
            render_stability_since_raw(item.stable_since(cx.tcx), item.const_stability(cx.tcx))
                .maybe_display()
                .to_string();

        // Write source tag
        //
        // When this item is part of a `crate use` in a downstream crate, the
        // source link in the downstream documentation will actually come back to
        // this page, and this link will be auto-clicked. The `id` attribute is
        // used to find the link to auto-click.
        let src_href =
            if cx.info.include_sources && !item.is_primitive() { cx.src_href(item) } else { None };

        let notable_trait_badges: Vec<NotableTraitBadgeVars> = notable_trait_badges(item, cx)
            .into_iter()
            .map(|info| NotableTraitBadgeVars {
                name: info.name,
                full_path: info.full_path,
                href: info.href,
                color: info.color,
            })
            .collect();
        let has_notable_trait_badges = !notable_trait_badges.is_empty();

        let path_components = if item.is_fake_item() {
            vec![]
        } else {
            let cur = &cx.current;
            let amt = if item.is_mod() { cur.len() - 1 } else { cur.len() };
            cur.iter()
                .enumerate()
                .take(amt)
                .map(|(i, component)| PathComponent {
                    path: "../".repeat(cur.len() - i - 1),
                    name: *component,
                })
                .collect()
        };

        let item_vars = ItemVars {
            typ,
            name: item.name.as_ref().unwrap().as_str(),
            // It's fine to use `type_` here because, even if it's a decl macro with multiple kinds,
            // since we're generating its documentation page, we can default to the macro type.
            item_type: &item.type_().to_string(),
            path_components,
            stability_since_raw: &stability_since_raw,
            notable_trait_badges,
            src_href: src_href.as_deref(),
        };

        item_vars.render_into(buf).unwrap();

        match &item.kind {
            ItemKind::Module(m) => {
                write!(buf, "{}", item_module(cx, item, &m.items, Rc::clone(&sidebar_links)))
            }
            ItemKind::Function(f) | ItemKind::ForeignFunction(f, _) => {
                write!(buf, "{}", item_function(cx, item, f))
            }
            ItemKind::Trait(t) => write!(buf, "{}", item_trait(cx, item, t, &sidebar_links)),
            ItemKind::Struct(s) => {
                write!(buf, "{}", item_struct(cx, item, s, &sidebar_links))
            }
            ItemKind::Union(s) => write!(buf, "{}", item_union(cx, item, s, &sidebar_links)),
            ItemKind::Enum(e) => write!(buf, "{}", item_enum(cx, item, e, &sidebar_links)),
            ItemKind::TypeAlias(t) => {
                write!(buf, "{}", item_type_alias(cx, item, t, Rc::clone(&sidebar_links)))
            }
            ItemKind::DeclMacro(m, kinds) => write!(buf, "{}", item_macro(cx, item, m, *kinds)),
            ItemKind::ProcMacro(m) => {
                write!(buf, "{}", item_proc_macro(cx, item, m))
            }
            ItemKind::PrimitiveType(_) => {
                write!(buf, "{}", item_primitive(cx, item, Rc::clone(&sidebar_links)))
            }
            ItemKind::Static(i) => {
                write!(buf, "{}", item_static(cx, item, i, None))
            }
            ItemKind::ForeignStatic(i, safety) => {
                write!(buf, "{}", item_static(cx, item, i, Some(*safety)))
            }
            ItemKind::Constant(ci) => {
                write!(buf, "{}", item_constant(cx, item, &ci.generics, &ci.type_, &ci.body))
            }
            ItemKind::ForeignType => {
                write!(buf, "{}", item_foreign_type(cx, item, Rc::clone(&sidebar_links)))
            }
            ItemKind::Keyword | ItemKind::Attribute => {
                write!(buf, "{}", item_keyword_or_attribute(cx, item))
            }
            ItemKind::TraitAlias(ta) => {
                write!(buf, "{}", item_trait_alias(cx, item, ta, Rc::clone(&sidebar_links)))
            }
            // We don't generate pages for any other type.
            _ => unreachable!(),
        }?;

        // Render notable-traits.js used for all methods in this module.
        let mut types_with_notable_traits = cx.types_with_notable_traits.borrow_mut();
        if !types_with_notable_traits.is_empty() || has_notable_trait_badges {
            write!(
                buf,
                r#"<script type="text/json" id="notable-traits-data">{}</script>"#,
                notable_traits_json(types_with_notable_traits.iter(), item, cx),
            )?;
            types_with_notable_traits.clear();
        }
        Ok(())
    })
}

/// For large structs, enums, unions, etc, determine whether to hide their fields
fn should_hide_fields(n_fields: usize) -> bool {
    n_fields > 12
}

fn toggle_open(mut w: impl fmt::Write, text: impl Display) {
    write!(
        w,
        "<details class=\"toggle type-contents-toggle\">\
            <summary class=\"hideme\">\
                <span>Show {text}</span>\
            </summary>",
    )
    .unwrap();
}

fn toggle_close(mut w: impl fmt::Write) {
    w.write_str("</details>").unwrap();
}

fn item_module(
    cx: &Context<'_>,
    item: &clean::Item,
    items: &[clean::Item],
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fn deprecation_class_attr(is_deprecated: bool) -> &'static str {
        if is_deprecated { " class=\"deprecated\"" } else { "" }
    }

    fmt::from_fn(move |w| {
        write!(w, "{}", document(cx, item, None, HeadingOffset::H2))?;

        let mut not_stripped_items: FxIndexMap<ItemType, Vec<(usize, &clean::Item)>> =
            FxIndexMap::default();

        for (index, item) in items.iter().filter(|i| !i.is_stripped()).enumerate() {
            // To prevent having new "decl macro attribute/derive" sections in the module,
            // we cheat by turning them into their "proc-macro equivalent".
            for type_ in item.types() {
                let type_ = match type_ {
                    ItemType::DeclMacroAttribute => ItemType::ProcAttribute,
                    ItemType::DeclMacroDerive => ItemType::ProcDerive,
                    type_ => type_,
                };
                not_stripped_items.entry(type_).or_default().push((index, item));
            }
        }

        // the order of item types in the listing
        fn reorder(ty: ItemType) -> u8 {
            match ty {
                ItemType::ExternCrate => 0,
                ItemType::Import => 1,
                ItemType::Primitive => 2,
                ItemType::Module => 3,
                ItemType::Macro => 4,
                ItemType::Struct => 5,
                ItemType::Enum => 6,
                ItemType::Constant => 7,
                ItemType::Static => 8,
                ItemType::Trait => 9,
                ItemType::Function => 10,
                ItemType::TypeAlias => 12,
                ItemType::Union => 13,
                _ => 14 + ty as u8,
            }
        }

        fn cmp(i1: &clean::Item, i2: &clean::Item, tcx: TyCtxt<'_>) -> Ordering {
            let is_stable1 =
                i1.stability(tcx).as_ref().map(|s| s.level.is_stable()).unwrap_or(true);
            let is_stable2 =
                i2.stability(tcx).as_ref().map(|s| s.level.is_stable()).unwrap_or(true);
            if is_stable1 != is_stable2 {
                // true is bigger than false in the standard bool ordering,
                // but we actually want stable items to come first
                return is_stable2.cmp(&is_stable1);
            }
            match (i1.name, i2.name) {
                (Some(name1), Some(name2)) => compare_names(name1.as_str(), name2.as_str()),
                (Some(_), None) => Ordering::Greater,
                (None, Some(_)) => Ordering::Less,
                (None, None) => Ordering::Equal,
            }
        }

        let tcx = cx.tcx;

        match cx.module_sorting {
            ModuleSorting::Alphabetical => {
                for items in not_stripped_items.values_mut() {
                    items.sort_by(|(_, i1), (_, i2)| cmp(i1, i2, tcx));
                }
            }
            ModuleSorting::DeclarationOrder => {}
        }
        // This call is to remove re-export duplicates in cases such as:
        //
        // ```
        // pub(crate) mod foo {
        //     pub(crate) mod bar {
        //         pub(crate) trait Double { fn foo(); }
        //     }
        // }
        //
        // pub(crate) use foo::bar::*;
        // pub(crate) use foo::*;
        // ```
        //
        // `Double` will appear twice in the generated docs.
        //
        // FIXME: This code is quite ugly and could be improved. Small issue: DefId
        // can be identical even if the elements are different (mostly in imports).
        // So in case this is an import, we keep everything by adding a "unique id"
        // (which is the position in the vector).
        for items in not_stripped_items.values_mut() {
            items.dedup_by_key(|(idx, i)| {
                (
                    i.item_id,
                    if i.name.is_some() { Some(full_path(cx, i)) } else { None },
                    i.type_(),
                    if i.is_import() { *idx } else { 0 },
                )
            });
        }

        debug!("{not_stripped_items:?}");

        let mut types = not_stripped_items.keys().copied().collect::<Vec<_>>();
        types.sort_unstable_by(|a, b| reorder(*a).cmp(&reorder(*b)));

        let mut links = Vec::new();

        for type_ in types {
            let my_section = item_ty_to_section(type_);
            let tag = if my_section == super::ItemSection::Reexports {
                REEXPORTS_TABLE_OPEN
            } else {
                ITEM_TABLE_OPEN
            };
            links.push(Link::new(my_section.id(), my_section.name()));
            write!(
                w,
                "{}",
                write_section_heading(my_section.name(), &cx.derive_id(my_section.id()), None, tag)
            )?;

            for (_, myitem) in &not_stripped_items[&type_] {
                let visibility_and_hidden = |item: &clean::Item| match item.visibility(tcx) {
                    Some(ty::Visibility::Restricted(_)) => {
                        if item.is_doc_hidden() {
                            // Don't separate with a space when there are two of them
                            "<span title=\"Restricted Visibility\">&nbsp;🔒</span><span title=\"Hidden item\">👻</span> "
                        } else {
                            "<span title=\"Restricted Visibility\">&nbsp;🔒</span> "
                        }
                    }
                    _ if item.is_doc_hidden() => "<span title=\"Hidden item\">&nbsp;👻</span> ",
                    _ => "",
                };

                match myitem.kind {
                    ItemKind::ExternCrate { ref src } => {
                        use crate::html::format::print_anchor;

                        let visibility_and_hidden = visibility_and_hidden(myitem);
                        // Module listings use the hidden marker, so skip doc(hidden) here.
                        super::render_attributes_in_code_with_options(
                            w,
                            myitem,
                            "",
                            cx,
                            false,
                            "<dt><code>",
                        )?;
                        match *src {
                            Some(src) => {
                                write!(
                                    w,
                                    "{}extern crate {} as {};",
                                    visibility_print_with_space(myitem, cx),
                                    print_anchor(myitem.item_id.expect_def_id(), src, cx),
                                    EscapeBodyTextWithWbr(myitem.name.unwrap().as_str())
                                )?;
                            }
                            None => {
                                write!(
                                    w,
                                    "{}extern crate {};",
                                    visibility_print_with_space(myitem, cx),
                                    print_anchor(
                                        myitem.item_id.expect_def_id(),
                                        myitem.name.unwrap(),
                                        cx
                                    )
                                )?;
                            }
                        }
                        write!(w, "</code>{visibility_and_hidden}</dt>")?
                    }
                    ItemKind::Import(ref import) => {
                        let (stab_tags, deprecation) = match import.source.did {
                            Some(import_def_id) => {
                                let stab_tags =
                                    print_extra_info_tags(tcx, myitem, item, Some(import_def_id));
                                let deprecation = tcx
                                    .lookup_deprecation(import_def_id)
                                    .is_some_and(|deprecation| deprecation.is_in_effect());
                                (Some(stab_tags), deprecation)
                            }
                            None => (None, item.is_deprecated(tcx)),
                        };
                        let visibility_and_hidden = visibility_and_hidden(myitem);
                        let id = match import.kind {
                            clean::ImportKind::Simple(s) => Some(format_args!(
                                " id=\"{}\"",
                                cx.derive_id(format!("reexport.{s}"))
                            )),
                            clean::ImportKind::Glob => None,
                        };
                        write!(
                            w,
                            "<dt{id}{deprecation_attr}><code>",
                            id = id.maybe_display(),
                            deprecation_attr = deprecation_class_attr(deprecation)
                        )?;
                        write!(
                            w,
                            "{vis}{imp}</code>{visibility_and_hidden}{stab_tags}\
                            </dt>",
                            vis = visibility_print_with_space(myitem, cx),
                            imp = print_import(import, cx),
                            visibility_and_hidden = visibility_and_hidden,
                            stab_tags = stab_tags.maybe_display(),
                        )?;
                    }
                    _ => {
                        let Some(item_name) = myitem.name else { continue };

                        let unsafety_flag = match myitem.kind {
                            ItemKind::Function(_) | ItemKind::ForeignFunction(..)
                                if myitem.fn_header(tcx).unwrap().safety
                                    == hir::HeaderSafety::Normal(hir::Safety::Unsafe) =>
                            {
                                "<sup title=\"unsafe function\">⚠</sup>"
                            }
                            ItemKind::ForeignStatic(_, hir::Safety::Unsafe) => {
                                "<sup title=\"unsafe static\">⚠</sup>"
                            }
                            _ => "",
                        };
                        let visibility_and_hidden = visibility_and_hidden(myitem);

                        let docs = MarkdownSummaryLine(&myitem.doc_value(), &myitem.links(cx))
                            .into_string();
                        let (docs_before, docs_after) =
                            if docs.is_empty() { ("", "") } else { ("<dd>", "</dd>") };
                        let deprecation_attr = deprecation_class_attr(myitem.is_deprecated(tcx));
                        write!(
                            w,
                            "<dt{deprecation_attr}>\
                                <a class=\"{class}\" href=\"{href}\" title=\"{title1} {title2}\">\
                                {name}\
                                </a>\
                                {visibility_and_hidden}\
                                {unsafety_flag}\
                                {stab_tags}\
                            </dt>\
                            {docs_before}{docs}{docs_after}",
                            name = EscapeBodyTextWithWbr(item_name.as_str()),
                            visibility_and_hidden = visibility_and_hidden,
                            stab_tags = print_extra_info_tags(tcx, myitem, item, None),
                            class = type_,
                            unsafety_flag = unsafety_flag,
                            href = print_item_path(myitem),
                            title1 = myitem.type_(),
                            title2 = full_path(cx, myitem),
                        )?;
                    }
                }
            }
            w.write_str(ITEM_TABLE_CLOSE)?;
        }

        if !links.is_empty() {
            sidebar_links.borrow_mut().push(LinkBlock::new(
                if item.is_crate() {
                    SidebarHeading::CrateItems
                } else {
                    SidebarHeading::ModuleItems
                },
                String::new(),
                "",
                links,
            ));
        }
        Ok(())
    })
}

/// Render the stability, deprecation and portability tags that are displayed in the item's summary
/// at the module level.
fn print_extra_info_tags(
    tcx: TyCtxt<'_>,
    item: &clean::Item,
    parent: &clean::Item,
    import_def_id: Option<DefId>,
) -> impl Display {
    fmt::from_fn(move |f| {
        fn tag_html(class: &str, title: &str, contents: &str) -> impl Display {
            fmt::from_fn(move |f| {
                write!(
                    f,
                    r#"<wbr><span class="stab {class}" title="{title}">{contents}</span>"#,
                    title = Escape(title),
                )
            })
        }

        // The trailing space after each tag is to space it properly against the rest of the docs.
        let deprecation = import_def_id
            .map_or_else(|| item.deprecation(tcx), |import_did| tcx.lookup_deprecation(import_did));
        if let Some(depr) = deprecation {
            let message = if depr.is_in_effect() { "Deprecated" } else { "Deprecation planned" };
            write!(f, "{}", tag_html("deprecated", "", message))?;
        }

        // The "rustc_private" crates are permanently unstable so it makes no sense
        // to render "unstable" everywhere.
        let stability = import_def_id
            .map_or_else(|| item.stability(tcx), |import_did| tcx.lookup_stability(import_did));
        if crate::clean::utils::stability_is_unstable(stability) {
            if stability.is_some_and(|s| s.is_internal()) {
                write!(f, "{}", tag_html("internal", "", "Internal"))?;
            } else {
                write!(f, "{}", tag_html("unstable", "", "Experimental"))?;
            }
        }

        debug!(name = ?item.name, cfg = ?item.cfg, parent_cfg = ?parent.cfg, "Portability");

        let cfg = match (&item.cfg, parent.cfg.as_ref()) {
            (Some(cfg), Some(parent_cfg)) => cfg.simplify_with(parent_cfg).map(Cow::Owned),
            (cfg, _) => cfg.as_deref().map(Cow::Borrowed),
        };

        if let Some(cfg) = cfg {
            write!(
                f,
                "{}",
                tag_html("portability", &cfg.render_long_plain(), &cfg.render_short_html())
            )
        } else {
            Ok(())
        }
    })
}

fn item_function(cx: &Context<'_>, it: &clean::Item, f: &clean::Function) -> impl fmt::Display {
    fmt::from_fn(|w| {
        let tcx = cx.tcx;
        let header = it.fn_header(tcx).expect("printing a function which isn't a function");
        debug!(
            "item_function/const: {:?} {:?} {:?} {:?}",
            it.name,
            &header.constness,
            it.stable_since(tcx),
            it.const_stability(tcx),
        );
        let constness = print_constness_with_space(
            &header.constness,
            it.stable_since(tcx),
            it.const_stability(tcx),
        );
        let safety = header.safety.print_with_space();
        let abi = print_abi_with_space(header.abi).to_string();
        let asyncness = header.asyncness.print_with_space();
        let visibility = visibility_print_with_space(it, cx).to_string();
        let name = it.name.unwrap();

        let generics_len = format!("{:#}", print_generics(&f.generics, cx)).len();
        let header_len = "fn ".len()
            + visibility.len()
            + constness.len()
            + asyncness.len()
            + safety.len()
            + abi.len()
            + name.as_str().len()
            + generics_len;

        let notable_traits = notable_traits_button(&f.decl.output, cx).maybe_display();

        wrap_item(w, |w| {
            render_attributes_in_code(w, it, "", cx)?;
            write!(
                w,
                "{vis}{constness}{asyncness}{safety}{abi}fn \
                {name}{generics}{decl}{notable_traits}{where_clause}",
                vis = visibility,
                constness = constness,
                asyncness = asyncness,
                safety = safety,
                abi = abi,
                name = name,
                generics = print_generics(&f.generics, cx),
                where_clause =
                    print_where_clause(&f.generics, cx, 0, Ending::Newline).maybe_display(),
                decl = full_print_fn_decl(&f.decl, header_len, 0, cx),
            )
        })?;
        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))
    })
}

/// Struct used to handle insertion of "negative impl" marker in the generated DOM.
///
/// This marker appears once in all trait impl lists to divide negative impls from positive impls.
struct NegativeMarker {
    inserted: bool,
}

impl NegativeMarker {
    fn new() -> Self {
        Self { inserted: false }
    }

    fn insert_if_needed(&mut self, w: &mut fmt::Formatter<'_>, implementor: &Impl) -> fmt::Result {
        if !self.inserted && !implementor.is_negative_trait_impl() {
            w.write_str("<div class=\"negative-marker\"></div>")?;
            self.inserted = true;
        }
        Ok(())
    }
}

fn item_trait(
    cx: &Context<'_>,
    it: &clean::Item,
    t: &clean::Trait,
    sidebar_links: &Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let sidebar_links = Rc::clone(sidebar_links);
        let tcx = cx.tcx;
        let bounds = print_bounds(&t.bounds, false, cx);

        let required_types =
            t.items.iter().filter(|m| m.is_assoc_ty_without_body()).collect::<Vec<_>>();
        let provided_types =
            t.items.iter().filter(|m| m.is_assoc_ty_with_body()).collect::<Vec<_>>();
        let required_consts =
            t.items.iter().filter(|m| m.is_assoc_const_without_body()).collect::<Vec<_>>();
        let provided_consts =
            t.items.iter().filter(|m| m.is_assoc_const_with_body()).collect::<Vec<_>>();
        let required_fns =
            t.items.iter().filter(|m| m.is_assoc_fn_without_body()).collect::<Vec<_>>();
        let provided_fns = t.items.iter().filter(|m| m.is_assoc_fn_with_body()).collect::<Vec<_>>();

        let count_types = required_types.len() + provided_types.len();
        let count_consts = required_consts.len() + provided_consts.len();
        let count_fns = required_fns.len() + provided_fns.len();
        let &rustc_middle::ty::TraitDef {
            must_implement_one_of: ref must_implement_one_of_functions,
            impl_restriction,
            ..
        } = tcx.trait_def(t.def_id);

        // Output the trait definition
        wrap_item(w, |mut w| {
            render_attributes_in_code(&mut w, it, "", cx)?;
            write!(
                w,
                "{vis}{safety}{is_auto}trait {name}{generics}{bounds}",
                vis = visibility_print_with_space(it, cx),
                safety = t.safety(tcx).print_with_space(),
                is_auto = if t.is_auto(tcx) { "auto " } else { "" },
                name = it.name.unwrap(),
                generics = print_generics(&t.generics, cx),
            )?;

            if !t.generics.where_predicates.is_empty() {
                write!(
                    w,
                    "{}",
                    print_where_clause(&t.generics, cx, 0, Ending::Newline).maybe_display()
                )?;
            } else {
                w.write_char(' ')?;
            }

            if t.items.is_empty() {
                w.write_str("{ }")
            } else {
                // FIXME: we should be using a derived_id for the Anchors here
                w.write_str("{\n")?;
                let mut toggle = false;

                // If there are too many associated types, hide _everything_
                if should_hide_fields(count_types) {
                    toggle = true;
                    toggle_open(
                        &mut w,
                        format_args!("{} associated items", count_types + count_consts + count_fns),
                    );
                }
                for types in [&required_types, &provided_types] {
                    for t in types {
                        render_assoc_item(
                            t,
                            AssocItemLink::Anchor(None),
                            ItemType::Trait,
                            4,
                            Ending::NoNewline,
                            RenderMode::Normal,
                            cx,
                        )
                        .fmt(w)?;
                        w.write_str(";\n")?;
                    }
                }
                // If there are too many associated constants, hide everything after them
                // We also do this if the types + consts is large because otherwise we could
                // render a bunch of types and _then_ a bunch of consts just because both were
                // _just_ under the limit
                if !toggle && should_hide_fields(count_types + count_consts) {
                    toggle = true;
                    toggle_open(
                        &mut w,
                        format_args!(
                            "{count_consts} associated constant{plural_const} and \
                             {count_fns} method{plural_method}",
                            plural_const = pluralize(count_consts),
                            plural_method = pluralize(count_fns),
                        ),
                    );
                }
                if count_types != 0 && (count_consts != 0 || count_fns != 0) {
                    w.write_str("\n")?;
                }
                for consts in [&required_consts, &provided_consts] {
                    for c in consts {
                        render_assoc_item(
                            c,
                            AssocItemLink::Anchor(None),
                            ItemType::Trait,
                            4,
                            Ending::NoNewline,
                            RenderMode::Normal,
                            cx,
                        )
                        .fmt(w)?;
                        w.write_str(";\n")?;
                    }
                }
                if !toggle && should_hide_fields(count_fns) {
                    toggle = true;
                    toggle_open(&mut w, format_args!("{count_fns} methods"));
                }
                if count_consts != 0 && count_fns != 0 {
                    w.write_str("\n")?;
                }

                if !required_fns.is_empty() {
                    writeln!(w, "    // Required method{}", pluralize(required_fns.len()))?;
                    for (pos, m) in required_fns.iter().enumerate() {
                        render_assoc_item(
                            m,
                            AssocItemLink::Anchor(None),
                            ItemType::Trait,
                            4,
                            Ending::NoNewline,
                            RenderMode::Normal,
                            cx,
                        )
                        .fmt(w)?;
                        w.write_str(";\n")?;

                        if pos < required_fns.len() - 1 {
                            w.write_str("<span class=\"item-spacer\"></span>")?;
                        }
                    }
                }

                if !provided_fns.is_empty() {
                    if !required_fns.is_empty() {
                        w.write_str("\n")?;
                    }
                    writeln!(w, "    // Provided method{}", pluralize(provided_fns.len()))?;
                    for (pos, m) in provided_fns.iter().enumerate() {
                        writeln!(
                            w,
                            "{} {{ ... }}",
                            render_assoc_item(
                                m,
                                AssocItemLink::Anchor(None),
                                ItemType::Trait,
                                4,
                                Ending::NoNewline,
                                RenderMode::Normal,
                                cx,
                            )
                        )?;

                        if pos < provided_fns.len() - 1 {
                            w.write_str("<span class=\"item-spacer\"></span>")?;
                        }
                    }
                }
                if toggle {
                    toggle_close(&mut w);
                }
                w.write_str("}")
            }
        })?;

        if let rustc_middle::ty::RestrictionKind::Restricted(def_id, _) = impl_restriction {
            let v1;
            let v2;
            write!(
                w,
                "<div class=\"impl-restriction\">\
                     ⓘ <i>This trait cannot be implemented outside <code>{}</code>.</i>\
                 </div>",
                if cx.cache.document_private {
                    v1 =
                        rustc_middle::ty::print::with_resolve_crate_name!(tcx.def_path_str(def_id));
                    v1.as_str()
                } else {
                    v2 = tcx.crate_name(def_id.krate);
                    v2.as_str()
                },
            )?;
        }

        // Trait documentation
        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;

        fn trait_item(
            cx: &Context<'_>,
            m: &clean::Item,
            t: &clean::Item,
            links: &mut Vec<Link>,
        ) -> impl fmt::Display {
            let name = m.name.unwrap();
            let item_type = m.type_();
            // The id is derived eagerly so the sidebar link points to the exact same anchor.
            let id = cx.derive_id(format!("{item_type}.{name}"));
            links.push(Link::new(id.clone(), name.as_str()));
            fmt::from_fn(move |w| {
                info!("Documenting {name} on {ty_name:?}", ty_name = t.name);

                let content = document_full(m, cx, HeadingOffset::H5).to_string();

                let mut deprecation_class =
                    if m.is_deprecated(cx.tcx) { " deprecated" } else { "" };

                let toggled = !content.is_empty();
                if toggled {
                    let method_toggle_class =
                        if item_type.is_assoc_fn() { " method-toggle" } else { "" };
                    write!(
                        w,
                        "<details \
                            class=\"toggle{method_toggle_class}{deprecation_class}\" \
                            open><summary>"
                    )?;
                    deprecation_class = "";
                }
                write!(
                    w,
                    "<section id=\"{id}\" class=\"method{deprecation_class}\">\
                    {}\
                    <h4 class=\"code-header\">{}</h4></section>",
                    render_rightside(cx, m, RenderMode::Normal),
                    render_assoc_item(
                        m,
                        AssocItemLink::Anchor(Some(&id)),
                        ItemType::Trait,
                        0,
                        Ending::Newline,
                        RenderMode::Normal,
                        cx,
                    )
                )?;
                document_item_info(cx, m, Some(t)).render_into(w).unwrap();
                if toggled {
                    write!(w, "</summary>{content}</details>")?;
                }
                Ok(())
            })
        }

        fn trait_implementors(
            cx: &Context<'_>,
            w: &mut fmt::Formatter<'_>,
            it: &clean::Item,
            t: &clean::Trait,
            synthetic: &[&&Impl],
            concrete: &[&&Impl],
            foreign: &[&Impl],
            implementor_dups: FxHashMap<Symbol, (DefId, bool)>,
            sidebar_links: &Rc<RefCell<Vec<LinkBlock>>>,
        ) -> fmt::Result {
            let tcx = cx.tcx;
            if !foreign.is_empty() {
                write!(
                    w,
                    "{}",
                    write_section_heading(
                        "Implementations on Foreign Types",
                        "foreign-impls",
                        None,
                        ""
                    )
                )?;

                let foreign_sidebar_links = Rc::new(RefCell::default());
                let impls_links =
                    Rc::new(RefCell::new(ImplsLinks::new(Rc::clone(&foreign_sidebar_links))));
                for implementor in foreign {
                    let provided_methods = implementor.inner_impl().provided_trait_methods(tcx);
                    let assoc_link =
                        AssocItemLink::GotoSource(implementor.impl_item.item_id, &provided_methods);
                    write!(
                        w,
                        "{}",
                        render_impl(
                            cx,
                            implementor,
                            it,
                            assoc_link,
                            RenderMode::Normal,
                            None,
                            &[],
                            ImplRenderingParameters {
                                show_def_docs: false,
                                show_default_items: false,
                                show_non_assoc_items: true,
                                toggle_open_by_default: false,
                                add_associated_items: false,
                            },
                            Rc::new(RefCell::new(ImplLinks::new_impl(Rc::clone(&impls_links)))),
                        )
                    )?;
                }
                let foreign_impls = std::mem::take(&mut impls_links.borrow_mut().trait_impls);
                sidebar_links.borrow_mut().push(LinkBlock::new(
                    SidebarHeading::ForeignTypesImplementations,
                    "foreign-impls".into(),
                    "",
                    foreign_impls,
                ));
            }

            // even without any implementations to write in, we still want the heading and list, so the
            // implementors javascript file pulled in below has somewhere to write the impls into
            write!(
                w,
                "{}",
                write_section_heading(
                    "Implementors",
                    "implementors",
                    None,
                    "<div id=\"implementors-list\">",
                )
            )?;
            let mut negative_marker = NegativeMarker::new();
            for implementor in concrete {
                negative_marker.insert_if_needed(w, implementor)?;
                write!(w, "{}", render_implementor(cx, implementor, it, &implementor_dups, &[]))?;
            }
            w.write_str("</div>")?;

            if t.is_auto(tcx) {
                write!(
                    w,
                    "{}",
                    write_section_heading(
                        "Auto implementors",
                        "synthetic-implementors",
                        None,
                        "<div id=\"synthetic-implementors-list\">",
                    )
                )?;
                let mut negative_marker = NegativeMarker::new();
                for implementor in synthetic {
                    negative_marker.insert_if_needed(w, implementor)?;
                    write!(
                        w,
                        "{}",
                        render_implementor(
                            cx,
                            implementor,
                            it,
                            &implementor_dups,
                            &collect_paths_for_type(&implementor.inner_impl().for_, &cx.cache,),
                        )
                    )?;
                }
                w.write_str("</div>")?;
            }
            Ok(())
        }

        let push_block = |heading_kind, heading_id: &str, mut links: Vec<Link>, force: bool| {
            links.sort();
            let mut block = LinkBlock::new(heading_kind, heading_id.into(), "", links);
            block.force_render = force;
            sidebar_links.borrow_mut().push(block);
        };

        if !required_consts.is_empty() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Required Associated Constants",
                    "required-associated-consts",
                    None,
                    "<div class=\"methods\">",
                )
            )?;
            let mut links = Vec::with_capacity(required_consts.len());
            for t in required_consts {
                write!(w, "{}", trait_item(cx, t, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(
                SidebarHeading::RequiredAssociatedConstants,
                "required-associated-consts",
                links,
                false,
            );
        }
        if !provided_consts.is_empty() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Provided Associated Constants",
                    "provided-associated-consts",
                    None,
                    "<div class=\"methods\">",
                )
            )?;
            let mut links = Vec::with_capacity(provided_consts.len());
            for t in provided_consts {
                write!(w, "{}", trait_item(cx, t, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(
                SidebarHeading::ProvidedAssociatedConstants,
                "provided-associated-consts",
                links,
                false,
            );
        }

        if !required_types.is_empty() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Required Associated Types",
                    "required-associated-types",
                    None,
                    "<div class=\"methods\">",
                )
            )?;
            let mut links = Vec::with_capacity(required_types.len());
            for t in required_types {
                write!(w, "{}", trait_item(cx, t, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(
                SidebarHeading::RequiredAssociatedTypes,
                "required-associated-types",
                links,
                false,
            );
        }
        if !provided_types.is_empty() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Provided Associated Types",
                    "provided-associated-types",
                    None,
                    "<div class=\"methods\">",
                )
            )?;
            let mut links = Vec::with_capacity(provided_types.len());
            for t in provided_types {
                write!(w, "{}", trait_item(cx, t, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(
                SidebarHeading::ProvidedAssociatedTypes,
                "provided-associated-types",
                links,
                false,
            );
        }

        // Output the documentation for each function individually
        if !required_fns.is_empty() || must_implement_one_of_functions.is_some() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Required Methods",
                    "required-methods",
                    None,
                    "<div class=\"methods\">",
                )
            )?;

            if let Some(list) = must_implement_one_of_functions.as_deref() {
                w.write_str(
                    "<span class=\"item-info\">\
                         <div class=\"stab must_implement\">At least one of the ",
                )?;
                for (pos, method) in list.iter().enumerate() {
                    if pos > 0 {
                        w.write_str(", ")?;
                    }
                    write!(w, "<a href=\"#method.{method}\"><code>{method}</code></a>")?;
                }
                w.write_str(" methods is required.</div></span>")?;
            }

            let mut links = Vec::with_capacity(required_fns.len());
            for m in required_fns {
                write!(w, "{}", trait_item(cx, m, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(
                SidebarHeading::RequiredMethods,
                "required-methods",
                links,
                must_implement_one_of_functions.is_some(),
            );
        }
        if !provided_fns.is_empty() {
            write!(
                w,
                "{}",
                write_section_heading(
                    "Provided Methods",
                    "provided-methods",
                    None,
                    "<div class=\"methods\">",
                )
            )?;
            let mut links = Vec::with_capacity(provided_fns.len());
            for m in provided_fns {
                write!(w, "{}", trait_item(cx, m, it, &mut links))?;
            }
            w.write_str("</div>")?;
            push_block(SidebarHeading::ProvidedMethods, "provided-methods", links, false);
        }

        // If there are methods directly on this trait object, render them here.
        write!(
            w,
            "{}",
            render_assoc_items(
                cx,
                it,
                it.item_id.expect_def_id(),
                AssocItemRender::All,
                // We don't render assoc items on trait pages.
                Rc::new(RefCell::new(Default::default())),
            )
        )?;

        let mut extern_crates = FxIndexSet::default();

        write!(
            w,
            "{}",
            write_section_heading(
                "Dyn Compatibility",
                "dyn-compatibility",
                None,
                format_args!(
                    "<div class=\"dyn-compatibility-info\"><p>This trait {} \
                    <a href=\"{base}/reference/items/traits.html#dyn-compatibility\">dyn compatible</a>.</p>\
                    <p><i>In older versions of Rust, dyn compatibility was called \"object safety\".</i></p></div>",
                    if t.is_dyn_compatible(cx.tcx) { "<b>is</b>" } else { "is <b>not</b>" },
                    base = crate::clean::utils::DOC_RUST_LANG_ORG_VERSION
                ),
            ),
        )?;

        // The DefId is for the first Type found with that name. The bool is
        // if any Types with the same name but different DefId have been found.
        let mut implementor_dups: FxHashMap<Symbol, (DefId, bool)> = FxHashMap::default();
        if let Some(implementors) = cx.cache.implementors.get(&it.item_id.expect_def_id()) {
            for implementor in implementors {
                if let Some(did) =
                    implementor.inner_impl().for_.without_borrowed_ref().def_id(&cx.cache)
                    && !did.is_local()
                {
                    extern_crates.insert(did.krate);
                }
                match implementor.inner_impl().for_.without_borrowed_ref() {
                    clean::Type::Path { path } if !path.is_assoc_ty() => {
                        let did = path.def_id();
                        let &mut (prev_did, ref mut has_duplicates) =
                            implementor_dups.entry(path.last()).or_insert((did, false));
                        if prev_did != did {
                            *has_duplicates = true;
                        }
                    }
                    _ => {}
                }
            }

            let (local, mut foreign) =
                implementors.iter().partition::<Vec<_>, _>(|i| i.is_on_local_type(cx));

            let (mut synthetic, mut concrete): (Vec<&&Impl>, Vec<&&Impl>) =
                local.iter().partition(|i| i.inner_impl().kind.is_auto());

            synthetic.sort_by_cached_key(|i| ImplString::new_impl(i, cx));
            concrete.sort_by_cached_key(|i| ImplString::new_impl(i, cx));
            foreign.sort_by_cached_key(|i| ImplString::new_impl(i, cx));

            trait_implementors(
                cx,
                w,
                it,
                t,
                &synthetic,
                &concrete,
                &foreign,
                implementor_dups,
                &sidebar_links,
            )?;
        } else {
            trait_implementors(cx, w, it, t, &[], &[], &[], implementor_dups, &sidebar_links)?;
        }

        sidebar_links.borrow_mut().push(LinkBlock::forced(
            SidebarHeading::DynCompatibility,
            "dyn-compatibility".into(),
            "dyn-compatibility-note",
        ));
        sidebar_links.borrow_mut().push(LinkBlock::forced(
            SidebarHeading::Implementors,
            "implementors".into(),
            "impl",
        ));
        if t.is_auto(tcx) {
            sidebar_links.borrow_mut().push(LinkBlock::forced(
                SidebarHeading::AutoImplementors,
                "synthetic-implementors".into(),
                "impl-auto",
            ));
        }

        // [RUSTDOCIMPL] trait.impl
        //
        // Include implementors in crates that depend on the current crate.
        //
        // This is complicated by the way rustdoc is invoked, which is basically
        // the same way rustc is invoked: it gets called, one at a time, for each
        // crate. When building the rustdocs for the current crate, rustdoc can
        // see crate metadata for its dependencies, but cannot see metadata for its
        // dependents.
        //
        // To make this work, we generate a "hook" at this stage, and our
        // dependents can "plug in" to it when they build. For simplicity's sake,
        // it's [JSONP]: a JavaScript file with the data we need (and can parse),
        // surrounded by a tiny wrapper that the Rust side ignores, but allows the
        // JavaScript side to include without having to worry about Same Origin
        // Policy. The code for *that* is in `write_shared.rs`.
        //
        // This is further complicated by `#[doc(inline)]`. We want all copies
        // of an inlined trait to reference the same JS file, to address complex
        // dependency graphs like this one (lower crates depend on higher crates):
        //
        // ```text
        //  --------------------------------------------
        //  |            crate A: trait Foo            |
        //  --------------------------------------------
        //      |                               |
        //  --------------------------------    |
        //  | crate B: impl A::Foo for Bar |    |
        //  --------------------------------    |
        //      |                               |
        //  ---------------------------------------------
        //  | crate C: #[doc(inline)] use A::Foo as Baz |
        //  |          impl Baz for Quux                |
        //  ---------------------------------------------
        // ```
        //
        // Basically, we want `C::Baz` and `A::Foo` to show the same set of
        // impls, which is easier if they both treat `/trait.impl/A/trait.Foo.js`
        // as the Single Source of Truth.
        //
        // We also want the `impl Baz for Quux` to be written to
        // `trait.Foo.js`. However, when we generate plain HTML for `C::Baz`,
        // we're going to want to generate plain HTML for `impl Baz for Quux` too,
        // because that'll load faster, and it's better for SEO. And we don't want
        // the same impl to show up twice on the same page.
        //
        // To make this work, the trait.impl/A/trait.Foo.js JS file has a structure kinda
        // like this:
        //
        // ```js
        // JSONP({
        // "B": {"impl A::Foo for Bar"},
        // "C": {"impl Baz for Quux"},
        // });
        // ```
        //
        // First of all, this means we can rebuild a crate, and it'll replace its own
        // data if something changes. That is, `rustdoc` is idempotent. The other
        // advantage is that we can list the crates that get included in the HTML,
        // and ignore them when doing the JavaScript-based part of rendering.
        // So C's HTML will have something like this:
        //
        // ```html
        // <script src="/trait.impl/A/trait.Foo.js"
        //     data-ignore-extern-crates="A,B" async></script>
        // ```
        //
        // And, when the JS runs, anything in data-ignore-extern-crates is known
        // to already be in the HTML, and will be ignored.
        //
        // [JSONP]: https://en.wikipedia.org/wiki/JSONP
        let mut js_src_path: UrlPartsBuilder =
            iter::repeat_n("..", cx.current.len()).chain(iter::once("trait.impl")).collect();
        if let Some(did) = it.item_id.as_def_id()
            && let get_extern = { || cx.cache.external_paths.get(&did).map(|s| &s.0) }
            && let Some(fqp) = cx.cache.exact_paths.get(&did).or_else(get_extern)
        {
            js_src_path.extend(fqp[..fqp.len() - 1].iter().copied());
            js_src_path.push_fmt(format_args!("{}.{}.js", it.type_(), fqp.last().unwrap()));
        } else {
            js_src_path.extend(cx.current.iter().copied());
            js_src_path.push_fmt(format_args!("{}.{}.js", it.type_(), it.name.unwrap()));
        }
        let extern_crates = fmt::from_fn(|f| {
            if !extern_crates.is_empty() {
                f.write_str(" data-ignore-extern-crates=\"")?;
                extern_crates.iter().map(|&cnum| tcx.crate_name(cnum)).joined(",", f)?;
                f.write_str("\"")?;
            }
            Ok(())
        });
        write!(
            w,
            "<script src=\"{src}\"{extern_crates} async></script>",
            src = js_src_path.finish()
        )
    })
}

fn item_trait_alias(
    cx: &Context<'_>,
    it: &clean::Item,
    t: &clean::TraitAlias,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        wrap_item(w, |w| {
            render_attributes_in_code(w, it, "", cx)?;
            write!(
                w,
                "trait {name}{generics} = {bounds}{where_clause};",
                name = it.name.unwrap(),
                generics = print_generics(&t.generics, cx),
                bounds = print_bounds(&t.bounds, true, cx),
                where_clause =
                    print_where_clause(&t.generics, cx, 0, Ending::NoNewline).maybe_display(),
            )
        })?;

        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;
        // Render any items associated directly to this alias, as otherwise they
        // won't be visible anywhere in the docs. It would be nice to also show
        // associated items from the aliased type (see discussion in #32077), but
        // we need #14072 to make sense of the generics.
        write!(
            w,
            "{}",
            render_assoc_items(
                cx,
                it,
                it.item_id.expect_def_id(),
                AssocItemRender::All,
                Rc::new(RefCell::new(ImplsLinks::new(Rc::clone(&sidebar_links)))),
            ),
        )
    })
}

fn item_type_alias(
    cx: &Context<'_>,
    it: &clean::Item,
    t: &clean::TypeAlias,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let def_id = it.def_id().unwrap();

        wrap_item(w, |w| {
            render_attributes_in_code(w, it, "", cx)?;
            write!(
                w,
                "{vis}type {name}{generics}",
                vis = visibility_print_with_space(it, cx),
                name = it.name.unwrap(),
                generics = print_generics(&t.generics, cx),
            )?;

            let type_ = print_type(&t.type_, cx);
            let where_clause =
                print_where_clause(&t.generics, cx, 0, Ending::NoNewline).maybe_display();

            if cx.tcx.type_alias_is_checked(def_id) {
                write!(w, " = {type_}{where_clause}")
            } else {
                write!(w, "{where_clause} = {type_}")
            }?;

            w.write_str(";")
        })?;

        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;

        if let Some(inner_type) = &t.inner_type {
            write!(w, "{}", write_section_heading("Aliased Type", "aliased-type", None, ""))?;
            // FIXME: Is it really necessary to add this into the sidebar?
            sidebar_links.borrow_mut().push(LinkBlock::forced(
                SidebarHeading::AliasedType,
                "aliased-type".to_string(),
                "",
            ));

            let ty = cx.tcx.type_of(def_id).instantiate_identity().skip_norm_wip();
            let adt_def_id = ty.ty_adt_def().unwrap().did();

            match inner_type {
                clean::TypeAliasInnerType::Enum { variants, is_non_exhaustive } => {
                    DisplayEnum {
                        variants,
                        generics: &t.generics,
                        is_non_exhaustive: *is_non_exhaustive,
                        def_id: adt_def_id,
                    }
                    .render_into(cx, it, true, w, Rc::clone(&sidebar_links))?;
                }
                clean::TypeAliasInnerType::Union { fields } => {
                    ItemUnion {
                        cx,
                        it,
                        fields,
                        generics: &t.generics,
                        is_type_alias: true,
                        def_id: adt_def_id,
                        fields_links: FieldsLinks::for_struct_like(Rc::clone(&sidebar_links)),
                    }
                    .render_into(w)?;
                }
                clean::TypeAliasInnerType::Struct { ctor_kind, fields } => {
                    DisplayStruct {
                        ctor_kind: *ctor_kind,
                        generics: &t.generics,
                        fields,
                        def_id: adt_def_id,
                    }
                    .render_into(cx, it, true, w, Rc::clone(&sidebar_links))?;
                }
            }
        } else {
            // Render any items associated directly to this alias, as otherwise they
            // won't be visible anywhere in the docs. It would be nice to also show
            // associated items from the aliased type (see discussion in #32077), but
            // we need #14072 to make sense of the generics.
            write!(
                w,
                "{}{}",
                render_assoc_items(
                    cx,
                    it,
                    def_id,
                    AssocItemRender::All,
                    Rc::new(RefCell::new(ImplsLinks::new(Rc::clone(&sidebar_links)))),
                ),
                document_type_layout(cx, def_id),
            )?;
        }

        // [RUSTDOCIMPL] type.impl
        //
        // Include type definitions from the alias target type.
        //
        // Earlier versions of this code worked by having `render_assoc_items`
        // include this data directly. That generates *O*`(types*impls)` of HTML
        // text, and some real crates have a lot of types and impls.
        //
        // To create the same UX without generating half a gigabyte of HTML for a
        // crate that only contains 20 megabytes of actual documentation[^115718],
        // rustdoc stashes these type-alias-inlined docs in a [JSONP]
        // "database-lite". The file itself is generated in `write_shared.rs`,
        // and hooks into functions provided by `main.js`.
        //
        // The format of `trait.impl` and `type.impl` JS files are superficially
        // similar. Each line, except the JSONP wrapper itself, belongs to a crate,
        // and they are otherwise separate (rustdoc should be idempotent). The
        // "meat" of the file is HTML strings, so the frontend code is very simple.
        // Links are relative to the doc root, though, so the frontend needs to fix
        // that up, and inlined docs can reuse these files.
        //
        // However, there are a few differences, caused by the sophisticated
        // features that type aliases have. Consider this crate graph:
        //
        // ```text
        //  ---------------------------------
        //  | crate A: struct Foo<T>        |
        //  |          type Bar = Foo<i32>  |
        //  |          impl X for Foo<i8>   |
        //  |          impl Y for Foo<i32>  |
        //  ---------------------------------
        //      |
        //  ----------------------------------
        //  | crate B: type Baz = A::Foo<i8> |
        //  |          type Xyy = A::Foo<i8> |
        //  |          impl Z for Xyy        |
        //  ----------------------------------
        // ```
        //
        // The type.impl/A/struct.Foo.js JS file has a structure kinda like this:
        //
        // ```js
        // JSONP({
        // "A": [["impl Y for Foo<i32>", "Y", "A::Bar"]],
        // "B": [["impl X for Foo<i8>", "X", "B::Baz", "B::Xyy"], ["impl Z for Xyy", "Z", "B::Baz"]],
        // });
        // ```
        //
        // When the type.impl file is loaded, only the current crate's docs are
        // actually used. The main reason to bundle them together is that there's
        // enough duplication in them for DEFLATE to remove the redundancy.
        //
        // The contents of a crate are a list of impl blocks, themselves
        // represented as lists. The first item in the sublist is the HTML block,
        // the second item is the name of the trait (which goes in the sidebar),
        // and all others are the names of type aliases that successfully match.
        //
        // This way:
        //
        // - There's no need to generate these files for types that have no aliases
        //   in the current crate. If a dependent crate makes a type alias, it'll
        //   take care of generating its own docs.
        // - There's no need to reimplement parts of the type checker in
        //   JavaScript. The Rust backend does the checking, and includes its
        //   results in the file.
        // - Docs defined directly on the type alias are dropped directly in the
        //   HTML by `render_assoc_items`, and are accessible without JavaScript.
        //   The JSONP file will not list impl items that are known to be part
        //   of the main HTML file already.
        //
        // [JSONP]: https://en.wikipedia.org/wiki/JSONP
        // [^115718]: https://github.com/rust-lang/rust/issues/115718
        let cache = &cx.cache;
        if let Some(target_did) = t.type_.def_id(cache)
            && let get_extern = { || cache.external_paths.get(&target_did).map(|(fqp, shortty)| (fqp, *shortty)) }
            && let Some((target_fqp, target_type)) =
                cache.paths.get(&target_did).map(|info| (&info.parts, info.ty)).or_else(get_extern)
            && target_type.is_adt() // primitives cannot be inlined
            && let Some(self_did) = it.item_id.as_def_id()
            && let get_local = { || cache.paths.get(&self_did).map(|info| &info.parts) }
            && let Some(self_fqp) = cache.exact_paths.get(&self_did).or_else(get_local)
        {
            let mut js_src_path: UrlPartsBuilder =
                iter::repeat_n("..", cx.current.len()).chain(iter::once("type.impl")).collect();
            js_src_path.extend(target_fqp[..target_fqp.len() - 1].iter().copied());
            js_src_path.push_fmt(format_args!("{target_type}.{}.js", target_fqp.last().unwrap()));
            let self_path = join_path_syms(self_fqp);
            write!(
                w,
                "<script src=\"{src}\" data-self-path=\"{self_path}\" async></script>",
                src = js_src_path.finish(),
            )?;
        }
        Ok(())
    })
}

struct FieldsLinks {
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
    fields: RefCell<Vec<Link>>,
    is_struct_like: bool,
}

impl FieldsLinks {
    fn for_struct_like(sidebar_links: Rc<RefCell<Vec<LinkBlock>>>) -> Self {
        Self { sidebar_links, fields: RefCell::default(), is_struct_like: true }
    }

    fn for_enum(sidebar_links: Rc<RefCell<Vec<LinkBlock>>>) -> Self {
        Self { sidebar_links, fields: RefCell::default(), is_struct_like: false }
    }

    fn push(&self, link: Link) {
        self.fields.borrow_mut().push(link);
    }
}

impl Drop for FieldsLinks {
    fn drop(&mut self) {
        let fields = self.fields.take();
        if !fields.is_empty() {
            // `SidebarHeadings` is not `Copy` so easier to keep a boolean and generate the
            // correct one here...
            let (kind, id, sub_id) = if self.is_struct_like {
                (SidebarHeading::Fields, "fields", "structfield")
            } else {
                (SidebarHeading::Variants, "variants", "variant")
            };
            self.sidebar_links.borrow_mut().push(LinkBlock::new(
                kind,
                id.to_string(),
                sub_id,
                fields,
            ));
        }
    }
}

#[derive(Template)]
#[template(path = "item_union.html")]
struct ItemUnion<'a, 'cx> {
    cx: &'a Context<'cx>,
    it: &'a clean::Item,
    fields: &'a [clean::Item],
    generics: &'a clean::Generics,
    is_type_alias: bool,
    def_id: DefId,
    fields_links: FieldsLinks,
}

impl<'a, 'cx: 'a> ItemUnion<'a, 'cx> {
    fn document(&self) -> impl fmt::Display {
        document(self.cx, self.it, None, HeadingOffset::H2)
    }

    fn document_type_layout(&self) -> impl fmt::Display {
        let def_id = self.it.item_id.expect_def_id();
        document_type_layout(self.cx, def_id)
    }

    fn render_assoc_items(&self) -> impl fmt::Display {
        let def_id = self.it.item_id.expect_def_id();
        render_assoc_items_with_aliased_type(
            self.cx,
            self.it,
            def_id,
            AssocItemRender::All,
            if self.is_type_alias { Some(self.def_id) } else { None },
            Rc::new(RefCell::new(ImplsLinks::new(Rc::clone(&self.fields_links.sidebar_links)))),
        )
    }

    fn render_union(&self) -> impl Display {
        render_union(
            self.it,
            Some(self.generics),
            self.fields,
            self.def_id,
            self.is_type_alias,
            self.cx,
        )
    }

    fn print_field_attrs(&self, field: &'a clean::Item) -> impl Display {
        fmt::from_fn(move |w| {
            render_attributes_in_code(w, field, "", self.cx)?;
            Ok(())
        })
    }

    fn document_field(&self, field: &'a clean::Item) -> impl Display {
        document(self.cx, field, Some(self.it), HeadingOffset::H3)
    }

    fn stability_field(&self, field: &clean::Item) -> Option<String> {
        field.stability_class(self.cx.tcx)
    }

    fn print_field_type(&self, sf: &'a clean::StructField) -> impl Display {
        print_type(&sf.type_, self.cx)
    }

    fn print_field_safety(&self, sf: &'a clean::StructField) -> impl Display {
        print_field_safety(sf.safety)
    }

    // FIXME (GuillaumeGomez): When <https://github.com/askama-rs/askama/issues/452> is implemented,
    // we can replace the returned value with:
    //
    // `iter::Peekable<impl Iterator<Item = (&'a clean::Item, &'a clean::StructField)>>`
    //
    // And update `item_union.html`.
    fn fields_iter(
        &self,
    ) -> impl Iterator<Item = (&'a clean::Item, &'a clean::StructField, Symbol)> {
        self.fields.iter().filter_map(|f| match f.kind {
            ItemKind::StructField(ref sf) => {
                let field_name = f.name.expect("union field name");
                self.fields_links
                    .push(Link::new(format!("structfield.{field_name}"), field_name.as_str()));
                Some((f, sf, field_name))
            }
            _ => None,
        })
    }
}

fn item_union(
    cx: &Context<'_>,
    it: &clean::Item,
    s: &clean::Union,
    sidebar_links: &Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(|w| {
        ItemUnion {
            cx,
            it,
            fields: &s.fields,
            generics: &s.generics,
            is_type_alias: false,
            def_id: it.def_id().unwrap(),
            fields_links: FieldsLinks::for_struct_like(Rc::clone(sidebar_links)),
        }
        .render_into(w)?;
        Ok(())
    })
}

fn print_field_safety(safety: hir::Safety) -> impl Display {
    match safety {
        hir::Safety::Unsafe => "<b>unsafe</b> ",
        hir::Safety::Safe => "",
    }
}

fn print_tuple_struct_fields(cx: &Context<'_>, s: &[clean::Item]) -> impl Display {
    fmt::from_fn(|f| {
        if !s.is_empty()
            && s.iter()
                .all(|field| matches!(field.kind, ItemKind::Stripped(ItemKind::StructField(..))))
        {
            return f.write_str("<span class=\"comment\">/* private fields */</span>");
        }

        s.iter()
            .map(|ty| {
                fmt::from_fn(|f| match ty.kind {
                    ItemKind::Stripped(ItemKind::StructField(_)) => f.write_str("_"),
                    ItemKind::StructField(ref sf) => write!(f, "{}", print_type(&sf.type_, cx)),
                    _ => unreachable!(),
                })
            })
            .joined(", ", f)
    })
}

struct DisplayEnum<'clean> {
    variants: &'clean IndexVec<VariantIdx, clean::Item>,
    generics: &'clean clean::Generics,
    is_non_exhaustive: bool,
    def_id: DefId,
}

impl<'clean> DisplayEnum<'clean> {
    fn render_into<W: fmt::Write>(
        self,
        cx: &Context<'_>,
        it: &clean::Item,
        is_type_alias: bool,
        w: &mut W,
        sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
    ) -> fmt::Result {
        let non_stripped_variant_count = self.variants.iter().filter(|i| !i.is_stripped()).count();
        let variants_len = self.variants.len();
        let has_stripped_entries = variants_len != non_stripped_variant_count;

        wrap_item(w, |w| {
            if is_type_alias {
                // For now the only attributes we render for type aliases are `repr` attributes.
                render_repr_attribute_in_code(w, cx, self.def_id)?;
            } else {
                render_attributes_in_code(w, it, "", cx)?;
            }
            write!(
                w,
                "{}enum {}{}{}",
                visibility_print_with_space(it, cx),
                it.name.unwrap(),
                print_generics(&self.generics, cx),
                render_enum_fields(
                    cx,
                    Some(self.generics),
                    self.variants,
                    non_stripped_variant_count,
                    has_stripped_entries,
                    self.is_non_exhaustive,
                    self.def_id,
                ),
            )
        })?;

        let def_id = it.item_id.expect_def_id();
        let layout_def_id = if is_type_alias {
            self.def_id
        } else {
            write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;
            // We don't return the same `DefId` since the layout size of the type alias might be
            // different since we might have more information on the generics.
            def_id
        };

        if non_stripped_variant_count != 0 {
            write!(
                w,
                "{}",
                item_variants(
                    cx,
                    it,
                    self.variants,
                    self.def_id,
                    FieldsLinks::for_enum(Rc::clone(&sidebar_links)),
                )
            )?;
        }
        write!(
            w,
            "{}{}",
            render_assoc_items_with_aliased_type(
                cx,
                it,
                def_id,
                AssocItemRender::All,
                if is_type_alias { Some(self.def_id) } else { None },
                Rc::new(RefCell::new(ImplsLinks::new(sidebar_links))),
            ),
            document_type_layout(cx, layout_def_id)
        )
    }
}

fn item_enum(
    cx: &Context<'_>,
    it: &clean::Item,
    e: &clean::Enum,
    sidebar_links: &Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(|w| {
        DisplayEnum {
            variants: &e.variants,
            generics: &e.generics,
            is_non_exhaustive: it.is_non_exhaustive(),
            def_id: it.def_id().unwrap(),
        }
        .render_into(cx, it, false, w, Rc::clone(sidebar_links))
    })
}

/// It'll return false if any variant is not a C-like variant. Otherwise it'll return true if at
/// least one of them has an explicit discriminant or if the enum has `#[repr(C)]` or an integer
/// `repr`.
fn should_show_enum_discriminant(
    cx: &Context<'_>,
    enum_def_id: DefId,
    variants: &IndexVec<VariantIdx, clean::Item>,
) -> bool {
    let mut has_variants_with_value = false;
    for variant in variants {
        if let ItemKind::Variant(ref var) = variant.kind
            && matches!(var.kind, clean::VariantKind::CLike)
        {
            has_variants_with_value |= var.discriminant.is_some();
        } else {
            return false;
        }
    }
    if has_variants_with_value {
        return true;
    }
    let repr = cx.tcx.adt_def(enum_def_id).repr();
    repr.c() || repr.int.is_some()
}

fn display_c_like_variant(
    cx: &Context<'_>,
    item: &clean::Item,
    variant: &clean::Variant,
    index: VariantIdx,
    should_show_enum_discriminant: bool,
    enum_def_id: DefId,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let name = item.name.unwrap();
        if let Some(ref value) = variant.discriminant {
            write!(w, "{} = {}", name.as_str(), value.value(cx.tcx, true))?;
        } else if should_show_enum_discriminant {
            let adt_def = cx.tcx.adt_def(enum_def_id);
            let discr = adt_def.discriminant_for_variant(cx.tcx, index);
            // Use `discr`'s `Display` impl to render the value with the correct
            // signedness, including proper sign-extension for signed types.
            write!(w, "{} = {}", name.as_str(), discr)?;
        } else {
            write!(w, "{name}")?;
        }
        Ok(())
    })
}

fn render_enum_fields(
    cx: &Context<'_>,
    g: Option<&clean::Generics>,
    variants: &IndexVec<VariantIdx, clean::Item>,
    count_variants: usize,
    has_stripped_entries: bool,
    is_non_exhaustive: bool,
    enum_def_id: DefId,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let should_show_enum_discriminant =
            should_show_enum_discriminant(cx, enum_def_id, variants);
        if let Some(generics) = g
            && let Some(where_clause) = print_where_clause(generics, cx, 0, Ending::Newline)
        {
            write!(w, "{where_clause}")?;
        } else {
            // If there wasn't a `where` clause, we add a whitespace.
            w.write_char(' ')?;
        }

        let variants_stripped = has_stripped_entries;
        if count_variants == 0 && !variants_stripped {
            w.write_str("{}")
        } else {
            w.write_str("{\n")?;
            let toggle = should_hide_fields(count_variants);
            if toggle {
                toggle_open(&mut *w, format_args!("{count_variants} variants"));
            }
            const TAB: &str = "    ";
            for (index, v) in variants.iter_enumerated() {
                if v.is_stripped() {
                    continue;
                }
                render_attributes_in_code(w, v, TAB, cx)?;
                w.write_str(TAB)?;
                match v.kind {
                    ItemKind::Variant(ref var) => match var.kind {
                        clean::VariantKind::CLike => {
                            write!(
                                w,
                                "{}",
                                display_c_like_variant(
                                    cx,
                                    v,
                                    var,
                                    index,
                                    should_show_enum_discriminant,
                                    enum_def_id,
                                )
                            )?;
                        }
                        clean::VariantKind::Tuple(ref s) => {
                            write!(w, "{}({})", v.name.unwrap(), print_tuple_struct_fields(cx, s))?;
                        }
                        clean::VariantKind::Struct(ref s) => {
                            write!(
                                w,
                                "{}",
                                render_struct(v, None, None, &s.fields, TAB, false, cx)
                            )?;
                        }
                    },
                    _ => unreachable!(),
                }
                w.write_str(",\n")?;
            }

            if variants_stripped && !is_non_exhaustive {
                w.write_str("    <span class=\"comment\">// some variants omitted</span>\n")?;
            }
            if toggle {
                toggle_close(&mut *w);
            }
            w.write_str("}")
        }
    })
}

fn item_variants(
    cx: &Context<'_>,
    it: &clean::Item,
    variants: &IndexVec<VariantIdx, clean::Item>,
    enum_def_id: DefId,
    fields_links: FieldsLinks,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let tcx = cx.tcx;
        write!(
            w,
            "{}",
            write_section_heading(
                format_args!("Variants{}", document_non_exhaustive_header(it)),
                "variants",
                Some("variants"),
                format_args!("{}<div class=\"variants\">", document_non_exhaustive(it)),
            ),
        )?;

        let should_show_enum_discriminant =
            should_show_enum_discriminant(cx, enum_def_id, variants);
        for (index, variant) in variants.iter_enumerated() {
            if variant.is_stripped() {
                continue;
            }
            let variant_name = variant.name.unwrap();
            let id = cx.derive_id(format!("{}.{}", ItemType::Variant, variant_name));
            write!(
                w,
                "<section id=\"{id}\" class=\"variant\">\
                    <a href=\"#{id}\" class=\"anchor\">§</a>\
                    {}\
                    <h3 class=\"code-header\">",
                render_stability_since_raw_with_extra(
                    variant.stable_since(tcx),
                    variant.const_stability(tcx),
                    " rightside",
                )
                .maybe_display()
            )?;
            // Only "top-level" variants are listed in the sidebar.
            fields_links.push(Link::new(id, variant_name.as_str()));
            render_attributes_in_code(w, variant, "", cx)?;
            let ItemKind::Variant(variant_data) = &variant.kind else { unreachable!() };
            if let clean::VariantKind::CLike = variant_data.kind {
                write!(
                    w,
                    "{}",
                    display_c_like_variant(
                        cx,
                        variant,
                        variant_data,
                        index,
                        should_show_enum_discriminant,
                        enum_def_id,
                    )
                )?;
            } else {
                w.write_str(variant.name.unwrap().as_str())?;
            }

            if let clean::VariantKind::Tuple(ref s) = variant_data.kind {
                write!(w, "({})", print_tuple_struct_fields(cx, s))?;
            }
            w.write_str("</h3></section>")?;

            write!(w, "{}", document(cx, variant, Some(it), HeadingOffset::H4))?;

            let heading_and_fields = match &variant_data.kind {
                clean::VariantKind::Struct(s) => {
                    // If there is no field to display, no need to add the heading.
                    if s.fields.iter().any(|f| !f.is_doc_hidden()) {
                        Some(("Fields", &s.fields))
                    } else {
                        None
                    }
                }
                clean::VariantKind::Tuple(fields) => {
                    // Documentation on tuple variant fields is rare, so to reduce noise we only emit
                    // the section if at least one field is documented.
                    if fields.iter().any(|f| !f.doc_value().is_empty()) {
                        Some(("Tuple Fields", fields))
                    } else {
                        None
                    }
                }
                clean::VariantKind::CLike => None,
            };

            if let Some((heading, fields)) = heading_and_fields {
                let variant_id =
                    cx.derive_id(format!("{}.{}.fields", ItemType::Variant, variant.name.unwrap()));
                write!(
                    w,
                    "<div class=\"sub-variant\" id=\"{variant_id}\">\
                        <h4>{heading}</h4>\
                        {}",
                    document_non_exhaustive(variant)
                )?;
                for field in fields {
                    match field.kind {
                        ItemKind::Stripped(ItemKind::StructField(_)) => {}
                        ItemKind::StructField(ref sf) => {
                            let id = cx.derive_id(format!(
                                "variant.{}.field.{}",
                                variant.name.unwrap(),
                                field.name.unwrap()
                            ));
                            write!(
                                w,
                                "<div class=\"sub-variant-field\">\
                                    <span id=\"{id}\" class=\"section-header\">\
                                        <a href=\"#{id}\" class=\"anchor field\">§</a>\
                                        <code>"
                            )?;
                            render_attributes_in_code(w, field, "", cx)?;
                            write!(
                                w,
                                "{safety}{name}: {ty}</code>\
                                    </span>\
                                    {doc}\
                                </div>",
                                safety = print_field_safety(sf.safety),
                                name = field.name.unwrap(),
                                ty = print_type(&sf.type_, cx),
                                doc = document(cx, field, Some(variant), HeadingOffset::H5),
                            )?;
                        }
                        _ => unreachable!(),
                    }
                }
                w.write_str("</div>")?;
            }
        }
        w.write_str("</div>")
    })
}

fn item_macro(
    cx: &Context<'_>,
    it: &clean::Item,
    t: &clean::DeclMacro,
    kinds: MacroKinds,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        wrap_item(w, |w| {
            render_attributes_in_code(w, it, "", cx)?;
            if !t.macro_rules {
                write!(w, "{}", visibility_print_with_space(it, cx))?;
            }
            write!(w, "{}", Escape(&t.source))
        })?;
        if kinds != MacroKinds::BANG {
            write!(
                w,
                "<h3 class='macro-info'>ⓘ This is {} {}</h3>",
                kinds.article(),
                kinds.descr(),
            )?;
        }
        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))
    })
}

fn item_proc_macro(cx: &Context<'_>, it: &clean::Item, m: &clean::ProcMacro) -> impl fmt::Display {
    fmt::from_fn(|w| {
        wrap_item(w, |w| {
            let name = it.name.expect("proc-macros always have names");
            match m.kind {
                MacroKind::Bang => {
                    write!(w, "{name}!() {{ <span class=\"comment\">/* proc-macro */</span> }}")?;
                }
                MacroKind::Attr => {
                    write!(w, "#[{name}]")?;
                }
                MacroKind::Derive => {
                    write!(w, "#[derive({name})]")?;
                    if !m.helpers.is_empty() {
                        w.write_str(
                            "\n{\n    \
                            <span class=\"comment\">// Attributes available to this derive:</span>\n",
                        )?;
                        for attr in &m.helpers {
                            writeln!(w, "    #[{attr}]")?;
                        }
                        w.write_str("}\n")?;
                    }
                }
            }
            fmt::Result::Ok(())
        })?;
        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))
    })
}

fn item_primitive(
    cx: &Context<'_>,
    it: &clean::Item,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let def_id = it.item_id.expect_def_id();
        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;
        let sidebar_links = Rc::clone(&sidebar_links);
        let sidebar_links = Rc::new(RefCell::new(ImplsLinks::new(sidebar_links)));
        if it.name.map(|n| n.as_str() != "reference").unwrap_or(false) {
            write!(
                w,
                "{}",
                render_assoc_items(cx, it, def_id, AssocItemRender::All, sidebar_links,)
            )
        } else {
            // We handle the "reference" primitive type on its own because we only want to list
            // implementations on generic types.
            let (concrete, synthetic, blanket_impl) = get_filtered_impls_for_reference(cx, it);

            render_all_impls(w, cx, it, concrete, synthetic, blanket_impl, &sidebar_links)
        }
    })
}

fn item_constant(
    cx: &Context<'_>,
    it: &clean::Item,
    generics: &clean::Generics,
    ty: &clean::Type,
    c: &clean::ConstantExpr,
) -> impl fmt::Display {
    fmt::from_fn(|w| {
        wrap_item(w, |w| {
            let tcx = cx.tcx;
            render_attributes_in_code(w, it, "", cx)?;

            write!(
                w,
                "{vis}const {name}{generics}: {typ}",
                vis = visibility_print_with_space(it, cx),
                name = it.name.unwrap(),
                generics = print_generics(generics, cx),
                typ = print_type(ty, cx),
            )?;

            // FIXME: The code below now prints
            //            ` = _; // 100i32`
            //        if the expression is
            //            `50 + 50`
            //        which looks just wrong.
            //        Should we print
            //            ` = 100i32;`
            //        instead?

            let value = c.evaluated_rendered(tcx);
            let is_literal = c.is_literal(tcx);
            let expr = c.rendered(tcx);
            if value.is_some() || is_literal {
                write!(w, " = {expr}", expr = Escape(&expr))?;
            }

            if !is_literal && let Some(value) = &value {
                let value_lowercase = value.to_lowercase();
                let expr_lowercase = expr.to_lowercase();

                if value_lowercase != expr_lowercase
                    && value_lowercase.trim_end_matches("i32") != expr_lowercase
                {
                    write!(w, " /* {value} */", value = Escape(value))?;
                }
            }

            print_where_clause(generics, cx, 0, Ending::NoNewline).maybe_display().fmt(w)?;

            w.write_str(";")?;

            Ok::<(), fmt::Error>(())
        })?;

        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))
    })
}

struct DisplayStruct<'a> {
    ctor_kind: Option<CtorKind>,
    generics: &'a clean::Generics,
    fields: &'a [clean::Item],
    def_id: DefId,
}

impl<'a> DisplayStruct<'a> {
    fn render_into<W: fmt::Write>(
        self,
        cx: &Context<'_>,
        it: &clean::Item,
        is_type_alias: bool,
        w: &mut W,
        sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
    ) -> fmt::Result {
        wrap_item(w, |w| {
            if is_type_alias {
                // For now the only attributes we render for type aliases are `repr` attributes.
                render_repr_attribute_in_code(w, cx, self.def_id)?;
            } else {
                render_attributes_in_code(w, it, "", cx)?;
            }
            write!(
                w,
                "{}",
                render_struct(it, Some(self.generics), self.ctor_kind, self.fields, "", true, cx)
            )
        })?;

        if !is_type_alias {
            write!(w, "{}", document(cx, it, None, HeadingOffset::H2))?;
        }

        let def_id = it.item_id.expect_def_id();
        write!(
            w,
            "{}{}{}",
            item_fields(cx, it, self.fields, self.ctor_kind, Rc::clone(&sidebar_links)),
            render_assoc_items_with_aliased_type(
                cx,
                it,
                def_id,
                AssocItemRender::All,
                if is_type_alias { Some(self.def_id) } else { None },
                Rc::new(RefCell::new(ImplsLinks::new(sidebar_links))),
            ),
            document_type_layout(cx, def_id),
        )
    }
}

fn item_struct(
    cx: &Context<'_>,
    it: &clean::Item,
    s: &clean::Struct,
    sidebar_links: &Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        DisplayStruct {
            ctor_kind: s.ctor_kind,
            generics: &s.generics,
            fields: s.fields.as_slice(),
            def_id: it.def_id().unwrap(),
        }
        .render_into(cx, it, false, w, Rc::clone(sidebar_links))
    })
}

fn item_fields(
    cx: &Context<'_>,
    it: &clean::Item,
    fields: &[clean::Item],
    ctor_kind: Option<CtorKind>,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        let mut fields = fields
            .iter()
            .filter_map(|f| match f.kind {
                ItemKind::StructField(ref sf) => Some((f, sf)),
                _ => None,
            })
            .peekable();
        let sidebar_entry = match ctor_kind {
            Some(CtorKind::Fn) => Some(SidebarHeading::TupleFields),
            None => Some(SidebarHeading::Fields),
            _ => None,
        };
        if let Some(sidebar_entry) = sidebar_entry
            && fields.peek().is_some()
        {
            let title =
                format_args!("{}{}", sidebar_entry.as_str(), document_non_exhaustive_header(it));
            write!(
                w,
                "{}",
                write_section_heading(title, "fields", Some("fields"), document_non_exhaustive(it))
            )?;
            let mut links = Vec::new();
            for (index, (field, struct_field)) in fields.enumerate() {
                let field_name =
                    field.name.map_or_else(|| index.to_string(), |sym| sym.as_str().to_string());
                links.push(Link::new(format!("structfield.{field_name}"), &field_name));
                write!(
                    w,
                    "<span id=\"structfield.{field_name}\" class=\"{item_type} section-header\">\
                        <a href=\"#structfield.{field_name}\" class=\"anchor field\">§</a>\
                        <code>",
                    item_type = ItemType::StructField,
                )?;
                render_attributes_in_code(w, field, "", cx)?;
                write!(
                    w,
                    "{safety}{field_name}: {ty}</code>\
                    </span>\
                    {doc}",
                    safety = print_field_safety(struct_field.safety),
                    ty = print_type(&struct_field.type_, cx),
                    doc = document(cx, field, Some(it), HeadingOffset::H3),
                )?;
            }
            sidebar_links.borrow_mut().push(LinkBlock::new(
                sidebar_entry,
                "fields".into(),
                "structfield",
                links,
            ));
        }
        Ok(())
    })
}

fn item_static(
    cx: &Context<'_>,
    it: &clean::Item,
    s: &clean::Static,
    safety: Option<hir::Safety>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        wrap_item(w, |w| {
            render_attributes_in_code(w, it, "", cx)?;
            write!(
                w,
                "{vis}{safe}static {mutability}{name}: {typ}",
                vis = visibility_print_with_space(it, cx),
                safe = safety.map(|safe| safe.prefix_str()).unwrap_or(""),
                mutability = s.mutability.print_with_space(),
                name = it.name.unwrap(),
                typ = print_type(&s.type_, cx)
            )
        })?;

        write!(w, "{}", document(cx, it, None, HeadingOffset::H2))
    })
}

fn item_foreign_type(
    cx: &Context<'_>,
    it: &clean::Item,
    sidebar_links: Rc<RefCell<Vec<LinkBlock>>>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        wrap_item(w, |w| {
            w.write_str("extern {\n")?;
            render_attributes_in_code(w, it, "", cx)?;
            write!(w, "    {}type {};\n}}", visibility_print_with_space(it, cx), it.name.unwrap())
        })?;

        write!(
            w,
            "{}{}",
            document(cx, it, None, HeadingOffset::H2),
            render_assoc_items(
                cx,
                it,
                it.item_id.expect_def_id(),
                AssocItemRender::All,
                Rc::new(RefCell::new(ImplsLinks::new(Rc::clone(&sidebar_links)))),
            )
        )
    })
}

fn item_keyword_or_attribute(cx: &Context<'_>, it: &clean::Item) -> impl fmt::Display {
    document(cx, it, None, HeadingOffset::H2)
}

/// Compare two strings treating multi-digit numbers as single units (i.e. natural sort order).
///
/// This code is copied from [`rustfmt`], and should probably be released as a crate at some point.
///
/// [`rustfmt`]:https://github.com/rust-lang/rustfmt/blob/rustfmt-2.0.0-rc.2/src/formatting/reorder.rs#L32
pub(crate) fn compare_names(left: &str, right: &str) -> Ordering {
    let mut left = left.chars().peekable();
    let mut right = right.chars().peekable();

    loop {
        // The strings are equal so far and not inside a number in both sides
        let (l, r) = match (left.next(), right.next()) {
            // Is this the end of both strings?
            (None, None) => return Ordering::Equal,
            // If for one, the shorter one is considered smaller
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(l), Some(r)) => (l, r),
        };
        let next_ordering = match (l.to_digit(10), r.to_digit(10)) {
            // If neither is a digit, just compare them
            (None, None) => Ord::cmp(&l, &r),
            // The one with shorter non-digit run is smaller
            // For `strverscmp` it's smaller iff next char in longer is greater than digits
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            // If both start numbers, we have to compare the numbers
            (Some(l), Some(r)) => {
                if l == 0 || r == 0 {
                    // Fraction mode: compare as if there was leading `0.`
                    let ordering = Ord::cmp(&l, &r);
                    if ordering != Ordering::Equal {
                        return ordering;
                    }
                    loop {
                        // Get next pair
                        let (l, r) = match (left.peek(), right.peek()) {
                            // Is this the end of both strings?
                            (None, None) => return Ordering::Equal,
                            // If for one, the shorter one is considered smaller
                            (None, Some(_)) => return Ordering::Less,
                            (Some(_), None) => return Ordering::Greater,
                            (Some(l), Some(r)) => (l, r),
                        };
                        // Are they digits?
                        match (l.to_digit(10), r.to_digit(10)) {
                            // If out of digits, use the stored ordering due to equal length
                            (None, None) => break Ordering::Equal,
                            // If one is shorter, it's smaller
                            (None, Some(_)) => return Ordering::Less,
                            (Some(_), None) => return Ordering::Greater,
                            // If both are digits, consume them and take into account
                            (Some(l), Some(r)) => {
                                left.next();
                                right.next();
                                let ordering = Ord::cmp(&l, &r);
                                if ordering != Ordering::Equal {
                                    return ordering;
                                }
                            }
                        }
                    }
                } else {
                    // Integer mode
                    let mut same_length_ordering = Ord::cmp(&l, &r);
                    loop {
                        // Get next pair
                        let (l, r) = match (left.peek(), right.peek()) {
                            // Is this the end of both strings?
                            (None, None) => return same_length_ordering,
                            // If for one, the shorter one is considered smaller
                            (None, Some(_)) => return Ordering::Less,
                            (Some(_), None) => return Ordering::Greater,
                            (Some(l), Some(r)) => (l, r),
                        };
                        // Are they digits?
                        match (l.to_digit(10), r.to_digit(10)) {
                            // If out of digits, use the stored ordering due to equal length
                            (None, None) => break same_length_ordering,
                            // If one is shorter, it's smaller
                            (None, Some(_)) => return Ordering::Less,
                            (Some(_), None) => return Ordering::Greater,
                            // If both are digits, consume them and take into account
                            (Some(l), Some(r)) => {
                                left.next();
                                right.next();
                                same_length_ordering = same_length_ordering.then(Ord::cmp(&l, &r));
                            }
                        }
                    }
                }
            }
        };
        if next_ordering != Ordering::Equal {
            return next_ordering;
        }
    }
}

pub(super) fn full_path(cx: &Context<'_>, item: &clean::Item) -> String {
    let mut s = join_path_syms(&cx.current);
    s.push_str("::");
    s.push_str(item.name.unwrap().as_str());
    s
}

pub(super) fn print_item_path(item: &clean::Item) -> impl Display {
    fmt::from_fn(move |f| match item.kind {
        ItemKind::Module(..) => {
            write!(f, "{}index.html", ensure_trailing_slash(item.name.unwrap().as_str()))
        }
        _ => f.write_str(&item.html_filename()),
    })
}

pub(super) fn print_ty_path(ty: ItemType, name: &str) -> impl Display {
    fmt::from_fn(move |f| match ty {
        ItemType::Module => write!(f, "{}index.html", ensure_trailing_slash(name)),
        _ => write!(f, "{ty}.{name}.html"),
    })
}

fn print_bounds(
    bounds: &[clean::GenericBound],
    trait_alias: bool,
    cx: &Context<'_>,
) -> impl Display {
    (!bounds.is_empty())
        .then_some(fmt::from_fn(move |f| {
            let has_lots_of_bounds = bounds.len() > 2;
            let inter_str = if has_lots_of_bounds { "\n    + " } else { " + " };
            if !trait_alias {
                if has_lots_of_bounds {
                    f.write_str(":\n    ")?;
                } else {
                    f.write_str(": ")?;
                }
            }

            bounds.iter().map(|p| print_generic_bound(p, cx)).joined(inter_str, f)
        }))
        .maybe_display()
}

fn wrap_item<W, F>(w: &mut W, f: F) -> fmt::Result
where
    W: fmt::Write,
    F: FnOnce(&mut W) -> fmt::Result,
{
    w.write_str(r#"<pre class="rust item-decl"><code>"#)?;
    f(w)?;
    w.write_str("</code></pre>")
}

#[derive(PartialEq, Eq)]
pub(super) struct ImplString {
    // Plain text (not HTML text) because this is only used for sorting purposes, and the plain
    // text is much shorter and thus faster to compare.
    cmp_text: String,
}

impl ImplString {
    fn new_impl(i: &Impl, cx: &Context<'_>) -> Self {
        let impl_ = i.inner_impl();
        Self { cmp_text: format!("{:#}", print_impl(impl_, false, cx)) }
    }

    pub(super) fn new_path(i: &Impl, cx: &Context<'_>) -> Option<Self> {
        let path = i.inner_impl().trait_.as_ref()?;
        Some(Self { cmp_text: format!("{:#}", print_path(path, cx)) })
    }
}

impl PartialOrd for ImplString {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(Ord::cmp(self, other))
    }
}

impl Ord for ImplString {
    fn cmp(&self, other: &Self) -> Ordering {
        // Negative impls are naturally sorted first, because `impl !A` is less than `impl B` for
        // any value of `B`, because `!` is less than any identifier-starting char.
        compare_names(&self.cmp_text, &other.cmp_text)
    }
}

fn render_implementor(
    cx: &Context<'_>,
    implementor: &Impl,
    trait_: &clean::Item,
    implementor_dups: &FxHashMap<Symbol, (DefId, bool)>,
    aliases: &[String],
) -> impl fmt::Display {
    // If there's already another implementor that has the same abridged name, use the
    // full path, for example in `std::iter::ExactSizeIterator`
    let use_absolute = match implementor.inner_impl().for_ {
        clean::Type::Path { ref path, .. }
        | clean::BorrowedRef { type_: clean::Type::Path { ref path, .. }, .. }
            if !path.is_assoc_ty() =>
        {
            implementor_dups[&path.last()].1
        }
        _ => false,
    };
    render_impl(
        cx,
        implementor,
        trait_,
        AssocItemLink::Anchor(None),
        RenderMode::Normal,
        Some(use_absolute),
        aliases,
        ImplRenderingParameters {
            show_def_docs: false,
            show_default_items: false,
            show_non_assoc_items: false,
            toggle_open_by_default: false,
            add_associated_items: false,
        },
        // We don't add sidebar links for implementors items.
        Rc::new(RefCell::new(ImplLinks::new_impl(Default::default()))),
    )
}

fn render_union(
    it: &clean::Item,
    g: Option<&clean::Generics>,
    fields: &[clean::Item],
    def_id: DefId,
    is_type_alias: bool,
    cx: &Context<'_>,
) -> impl Display {
    fmt::from_fn(move |mut f| {
        if is_type_alias {
            // For now the only attributes we render for type aliases are `repr` attributes.
            render_repr_attribute_in_code(f, cx, def_id)?;
        } else {
            render_attributes_in_code(f, it, "", cx)?;
        }
        write!(f, "{}union {}", visibility_print_with_space(it, cx), it.name.unwrap(),)?;

        let where_displayed = if let Some(generics) = g {
            write!(f, "{}", print_generics(generics, cx))?;
            if let Some(where_clause) = print_where_clause(generics, cx, 0, Ending::Newline) {
                write!(f, "{where_clause}")?;
                true
            } else {
                false
            }
        } else {
            false
        };

        // If there wasn't a `where` clause, we add a whitespace.
        if !where_displayed {
            f.write_str(" ")?;
        }

        writeln!(f, "{{")?;
        let count_fields =
            fields.iter().filter(|field| matches!(field.kind, ItemKind::StructField(..))).count();
        let toggle = should_hide_fields(count_fields);
        if toggle {
            toggle_open(&mut f, format_args!("{count_fields} fields"));
        }

        for field in fields {
            if let ItemKind::StructField(ref sf) = field.kind {
                render_attributes_in_code(&mut f, field, "    ", cx)?;
                writeln!(
                    f,
                    "    {vis}{safety}{name}: {ty},",
                    vis = visibility_print_with_space(field, cx),
                    safety = sf.safety.print_with_space(),
                    name = field.name.unwrap(),
                    ty = print_type(&sf.type_, cx)
                )?;
            }
        }

        if it.has_stripped_entries().unwrap() {
            writeln!(f, "    <span class=\"comment\">/* private fields */</span>")?;
        }
        if toggle {
            toggle_close(&mut f);
        }
        f.write_str("}").unwrap();
        Ok(())
    })
}

fn render_struct(
    it: &clean::Item,
    g: Option<&clean::Generics>,
    ty: Option<CtorKind>,
    fields: &[clean::Item],
    tab: &str,
    structhead: bool,
    cx: &Context<'_>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        write!(
            w,
            "{}{}{}",
            visibility_print_with_space(it, cx),
            if structhead { "struct " } else { "" },
            it.name.unwrap()
        )?;
        if let Some(g) = g {
            write!(w, "{}", print_generics(g, cx))?;
        }
        write!(
            w,
            "{}",
            render_struct_fields(
                g,
                ty,
                fields,
                tab,
                structhead,
                it.has_stripped_entries().unwrap_or(false),
                cx,
            )
        )
    })
}

fn render_struct_fields(
    g: Option<&clean::Generics>,
    ty: Option<CtorKind>,
    fields: &[clean::Item],
    tab: &str,
    structhead: bool,
    has_stripped_entries: bool,
    cx: &Context<'_>,
) -> impl fmt::Display {
    fmt::from_fn(move |w| {
        match ty {
            None => {
                let where_displayed = if let Some(generics) = g
                    && let Some(where_clause) = print_where_clause(generics, cx, 0, Ending::Newline)
                {
                    write!(w, "{where_clause}")?;
                    true
                } else {
                    false
                };

                // If there wasn't a `where` clause, we add a whitespace.
                if !where_displayed {
                    w.write_str(" {")?;
                } else {
                    w.write_str("{")?;
                }
                let count_fields =
                    fields.iter().filter(|f| matches!(f.kind, ItemKind::StructField(..))).count();
                let has_visible_fields = count_fields > 0;
                let toggle = should_hide_fields(count_fields);
                if toggle {
                    toggle_open(&mut *w, format_args!("{count_fields} fields"));
                }
                if has_visible_fields {
                    writeln!(w)?;
                }
                for field in fields {
                    if let ItemKind::StructField(ref sf) = field.kind {
                        render_attributes_in_code(w, field, format_args!("{tab}    "), cx)?;
                        writeln!(
                            w,
                            "{tab}    {vis}{safety}{name}: {ty},",
                            vis = visibility_print_with_space(field, cx),
                            safety = sf.safety.print_with_space(),
                            name = field.name.unwrap(),
                            ty = print_type(&sf.type_, cx)
                        )?;
                    }
                }

                if has_visible_fields {
                    if has_stripped_entries {
                        writeln!(
                            w,
                            "{tab}    <span class=\"comment\">/* private fields */</span>"
                        )?;
                    }
                    write!(w, "{tab}")?;
                } else if has_stripped_entries {
                    write!(w, " <span class=\"comment\">/* private fields */</span> ")?;
                }
                if toggle {
                    toggle_close(&mut *w);
                }
                w.write_str("}")?;
            }
            Some(CtorKind::Fn) => {
                w.write_str("(")?;
                if !fields.is_empty()
                    && fields.iter().all(|field| {
                        matches!(field.kind, ItemKind::Stripped(ItemKind::StructField(..)))
                    })
                {
                    write!(w, "<span class=\"comment\">/* private fields */</span>")?;
                } else {
                    for (i, field) in fields.iter().enumerate() {
                        if i > 0 {
                            w.write_str(", ")?;
                        }
                        match field.kind {
                            ItemKind::Stripped(ItemKind::StructField(..)) => {
                                write!(w, "_")?;
                            }
                            ItemKind::StructField(ref sf) => {
                                write!(
                                    w,
                                    "{vis}{safety}{ty}",
                                    vis = visibility_print_with_space(field, cx),
                                    safety = sf.safety.print_with_space(),
                                    ty = print_type(&sf.type_, cx),
                                )?;
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                w.write_str(")")?;
                if let Some(g) = g {
                    write!(
                        w,
                        "{}",
                        print_where_clause(g, cx, 0, Ending::NoNewline).maybe_display()
                    )?;
                }
                // We only want a ";" when we are displaying a tuple struct, not a variant tuple struct.
                if structhead {
                    w.write_str(";")?;
                }
            }
            Some(CtorKind::Const) => {
                // Needed for PhantomData.
                if let Some(g) = g {
                    write!(
                        w,
                        "{}",
                        print_where_clause(g, cx, 0, Ending::NoNewline).maybe_display()
                    )?;
                }
                w.write_str(";")?;
            }
        }
        Ok(())
    })
}

fn document_non_exhaustive_header(item: &clean::Item) -> &str {
    if item.is_non_exhaustive() { " (Non-exhaustive)" } else { "" }
}

fn document_non_exhaustive(item: &clean::Item) -> impl Display {
    fmt::from_fn(|f| {
        if item.is_non_exhaustive() {
            write!(
                f,
                "<details class=\"toggle non-exhaustive\">\
                    <summary class=\"hideme\"><span>{}</span></summary>\
                    <div class=\"docblock\">",
                {
                    if item.is_struct() {
                        "This struct is marked as non-exhaustive"
                    } else if item.is_enum() {
                        "This enum is marked as non-exhaustive"
                    } else if item.is_variant() {
                        "This variant is marked as non-exhaustive"
                    } else {
                        "This type is marked as non-exhaustive"
                    }
                }
            )?;

            if item.is_struct() {
                f.write_str(
                    "Non-exhaustive structs could have additional fields added in future. \
                    Therefore, non-exhaustive structs cannot be constructed in external crates \
                    using the traditional <code>Struct { .. }</code> syntax; cannot be \
                    matched against without a wildcard <code>..</code>; and \
                    struct update syntax will not work.",
                )?;
            } else if item.is_enum() {
                f.write_str(
                    "Non-exhaustive enums could have additional variants added in future. \
                    Therefore, when matching against variants of non-exhaustive enums, an \
                    extra wildcard arm must be added to account for any future variants.",
                )?;
            } else if item.is_variant() {
                f.write_str(
                    "Non-exhaustive enum variants could have additional fields added in future. \
                    Therefore, non-exhaustive enum variants cannot be constructed in external \
                    crates and cannot be matched against.",
                )?;
            } else {
                f.write_str(
                    "This type will require a wildcard arm in any match statements or constructors.",
                )?;
            }

            f.write_str("</div></details>")?;
        }
        Ok(())
    })
}

fn pluralize(count: usize) -> &'static str {
    if count > 1 { "s" } else { "" }
}

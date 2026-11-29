//! Regression tests for `VALTREE_MAX_NODES` enforcement in `eval_to_valtree`.

#[derive(PartialEq, Eq, Copy, Clone)]
enum UnitEnum {
    A,
    B,
}

#[derive(PartialEq, Eq, Copy, Clone)]
struct Wrap<T>(T);

#[derive(PartialEq, Eq)]
enum Dag {
    Leaf(u8),
    Branch(&'static Dag, &'static Dag),
}

static N0: Dag = Dag::Leaf(0);
static N1: Dag = Dag::Branch(&N0, &N0);
static N2: Dag = Dag::Branch(&N1, &N1);
static N3: Dag = Dag::Branch(&N2, &N2);
static N4: Dag = Dag::Branch(&N3, &N3);
static N5: Dag = Dag::Branch(&N4, &N4);
static N6: Dag = Dag::Branch(&N5, &N5);
static N7: Dag = Dag::Branch(&N6, &N6);
static N8: Dag = Dag::Branch(&N7, &N7);
static N9: Dag = Dag::Branch(&N8, &N8);
static N10: Dag = Dag::Branch(&N9, &N9);
static N11: Dag = Dag::Branch(&N10, &N10);
static N12: Dag = Dag::Branch(&N11, &N11);
static N13: Dag = Dag::Branch(&N12, &N12);
static N14: Dag = Dag::Branch(&N13, &N13);
static N15: Dag = Dag::Branch(&N14, &N14);
static N16: Dag = Dag::Branch(&N15, &N15);
static N17: Dag = Dag::Branch(&N16, &N16);
static N18: Dag = Dag::Branch(&N17, &N17);

const HUGE_ZST_ARRAY: [(); usize::MAX] = [(); usize::MAX];
const HUGE_ZST_SLICE: &[()] =
    unsafe { core::slice::from_raw_parts(core::ptr::NonNull::dangling().as_ptr(), usize::MAX) };
const OVER_ZST_ARRAY: [(); 100_001] = [(); 100_001];
const ONE: u8 = 1;
const OVER_REF_ARRAY: [&u8; 100_001] = [&ONE; 100_001];
const OVER_EMPTY_ARRAY: [[u8; 0]; 100_001] = [[]; 100_001];
const OVER_RAW_PTR_ARRAY: [*const u8; 100_001] = [core::ptr::null(); 100_001];
const OVER_UNIT_ENUM_ARRAY: [UnitEnum; 100_001] = [UnitEnum::A; 100_001];
const OVER_DAG: &Dag = &N18;

// Check that non-overflowing shared subtrees inside an array still get counted accurately,
// exercising settled-cache accounting and leaf counting for empty arrays, raw ptrs, and unit enums.
const ZST_FIVE: [(); 5] = [(); 5];
const OVER_NESTED_ZST_REF: [&[(); 5]; 20_001] = [&ZST_FIVE; 20_001];
const EMPTY_FIVE: [[u8; 0]; 5] = [[]; 5];
const OVER_NESTED_EMPTY_REF: [&[[u8; 0]; 5]; 20_001] = [&EMPTY_FIVE; 20_001];
const RAW_PTR_FIVE: [*const u8; 5] = [core::ptr::null(); 5];
const OVER_NESTED_RAW_PTR_REF: [&[*const u8; 5]; 20_001] = [&RAW_PTR_FIVE; 20_001];
const UNIT_ENUM_FIVE: [UnitEnum; 5] = [UnitEnum::A; 5];
const OVER_NESTED_UNIT_ENUM_REF: [&[UnitEnum; 5]; 20_001] = [&UNIT_ENUM_FIVE; 20_001];
const OVER_NESTED_WRAPPER: [Wrap<Wrap<Wrap<u8>>>; 30_000] = [Wrap(Wrap(Wrap(0))); 30_000];

// Smaller shared DAGs and nested ZST arrays must still succeed without error.
const UNDER_DAG: &Dag = &N10;
const UNDER_NESTED_ZST_REF: [&[(); 5]; 100] = [&ZST_FIVE; 100];

fn test_huge_zst_array(x: [(); usize::MAX]) {
    if let HUGE_ZST_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant HUGE_ZST_ARRAY
}

fn test_huge_zst_slice(x: &[()]) {
    if let HUGE_ZST_SLICE = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant HUGE_ZST_SLICE
}

fn test_over_zst_array(x: [(); 100_001]) {
    if let OVER_ZST_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_ZST_ARRAY
}

fn test_over_ref_array(x: [&u8; 100_001]) {
    if let OVER_REF_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_REF_ARRAY
}

fn test_over_empty_array(x: [[u8; 0]; 100_001]) {
    if let OVER_EMPTY_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_EMPTY_ARRAY
}

fn test_over_raw_ptr_array(x: [*const u8; 100_001]) {
    if let OVER_RAW_PTR_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_RAW_PTR_ARRAY
}

fn test_over_unit_enum_array(x: [UnitEnum; 100_001]) {
    if let OVER_UNIT_ENUM_ARRAY = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_UNIT_ENUM_ARRAY
}

fn test_over_dag(x: &Dag) {
    if let OVER_DAG = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_DAG
}

fn test_over_nested_zst_ref(x: [&[(); 5]; 20_001]) {
    if let OVER_NESTED_ZST_REF = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_NESTED_ZST_REF
}

fn test_over_nested_empty_ref(x: [&[[u8; 0]; 5]; 20_001]) {
    if let OVER_NESTED_EMPTY_REF = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_NESTED_EMPTY_REF
}

fn test_over_nested_raw_ptr_ref(x: [&[*const u8; 5]; 20_001]) {
    if let OVER_NESTED_RAW_PTR_REF = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_NESTED_RAW_PTR_REF
}

fn test_over_nested_unit_enum_ref(x: [&[UnitEnum; 5]; 20_001]) {
    if let OVER_NESTED_UNIT_ENUM_REF = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_NESTED_UNIT_ENUM_REF
}

fn test_over_nested_wrapper(x: [Wrap<Wrap<Wrap<u8>>>; 30_000]) {
    if let OVER_NESTED_WRAPPER = x {}
    //~^ ERROR: maximum number of nodes exceeded in constant OVER_NESTED_WRAPPER
}

fn test_under_limit(dag: &Dag, arr: [&[(); 5]; 100]) {
    if let UNDER_DAG = dag {}
    match arr {
        UNDER_NESTED_ZST_REF => {}
    }
}

fn main() {}

pub fn dyn_trait_with_auto_trait(f: &(dyn Fn(u8) -> u8 + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

pub fn auto_traits_only(f: &(dyn Send + Sync)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

pub fn mutable_reference(f: &mut (dyn FnMut() + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

pub fn single_bound(f: &dyn Send) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

pub fn raw_pointer(f: *const (dyn Fn(u8) -> u8 + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

fn main() {}

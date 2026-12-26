// The operands of `==` can be swapped when only the reversed `PartialEq` impl exists. Check
// that this is still noticed when unsuffixed literals leave `{integer}` in the operand types,
// and that a comparison inside of an external macro gets the note without a suggestion.

struct T(i32);

impl PartialEq<i32> for T {
    fn eq(&self, other: &i32) -> bool {
        &self.0 == other
    }
}

struct W<A>(A);

impl<A: PartialEq<B>, B> PartialEq<Option<B>> for W<A> {
    fn eq(&self, other: &Option<B>) -> bool {
        other.as_ref().is_some_and(|other| &self.0 == other)
    }
}

struct U(u8);

impl PartialEq<u8> for U {
    fn eq(&self, other: &u8) -> bool {
        &self.0 == other
    }
}

struct Fl(f32);

impl PartialEq<f32> for Fl {
    fn eq(&self, other: &f32) -> bool {
        &self.0 == other
    }
}

fn main() {
    let v = vec![1, 2, 3];




    let a = [1, 2, 3];




    let _ = a == v; //~ ERROR can't compare `[{integer}; 3]` with `Vec<{integer}>` [E0277]
    let _ = a != v; //~ ERROR can't compare `[{integer}; 3]` with `Vec<{integer}>` [E0277]
    assert_eq!(a, v); //~ ERROR can't compare `[{integer}; 3]` with `Vec<{integer}>` [E0277]
    let _ = 4 == T(4); //~ ERROR can't compare `{integer}` with `T` [E0277]
    let _ = Some(1) == W(1); //~ ERROR mismatched types [E0308]
    // The literal falls back to a non-default numeric type (`u8`/`f32`), so the swap is only
    // noticed if the impl is checked with the inference variable left intact.
    let _ = 4 == U(4); //~ ERROR can't compare `{integer}` with `U` [E0277]
    let _ = 1.5 == Fl(1.5); //~ ERROR can't compare `{float}` with `Fl` [E0277]
    // `T` can't be compared with a float, so there is nothing to swap.
    let _ = 1.5 == T(4); //~ ERROR can't compare `{float}` with `T` [E0277]
}

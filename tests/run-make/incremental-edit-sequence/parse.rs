use crate::features::FeatureId;
use crate::model::Item;

#[derive(Debug)]
pub(crate) struct ParseError {
    #[allow(dead_code)]
    rest: String,
}

pub(crate) struct Text<'a> {
    pub(crate) rest: &'a str,
}

impl<'a> Text<'a> {
    pub(crate) fn error(&self) -> ParseError {
        ParseError { rest: self.rest.to_owned() }
    }

    pub(crate) fn expect(&mut self, symbol: &str) -> Result<(), ParseError> {
        let rest = self.rest.strip_prefix(symbol).ok_or_else(|| self.error())?;
        self.rest = rest.trim_start();
        Ok(())
    }

    pub(crate) fn word(&mut self) -> &'a str {
        let end =
            self.rest.find(|character: char| !character.is_alphanumeric() && character != '_');
        let (word, rest) = self.rest.split_at(end.unwrap_or(self.rest.len()));
        self.rest = rest.trim_start();
        word
    }
}

pub(crate) trait Parse: Sized {
    fn parse(text: &mut Text<'_>) -> Result<Self, ParseError>;
}

macro_rules! parse_numbers {
    ($($number:ty),*) => {$(
        impl Parse for $number {
            fn parse(text: &mut Text<'_>) -> Result<Self, ParseError> {
                let error = text.error();
                text.word().parse().map_err(|_| error)
            }
        }
    )*};
}

parse_numbers!(u8, u32, usize);

impl<T: Parse> Parse for Vec<T> {
    fn parse(text: &mut Text<'_>) -> Result<Self, ParseError> {
        let mut values = Vec::new();
        text.expect("[")?;
        let mut separator = "";
        while let Err(_) = text.expect("]") {
            text.expect(separator)?;
            values.push(T::parse(text)?);
            separator = ",";
        }
        Ok(values)
    }
}

impl Parse for FeatureId {
    fn parse(text: &mut Text<'_>) -> Result<Self, ParseError> {
        let error = text.error();
        let name = text.word();
        FeatureId::named(name).ok_or(error)
    }
}

impl Parse for Item {
    fn parse(text: &mut Text<'_>) -> Result<Self, ParseError> {
        text.expect("Item")?;
        text.expect("{")?;
        text.expect("visibility:")?;
        let visibility = Parse::parse(text)?;
        text.expect(",")?;
        text.expect("module:")?;
        let module = Parse::parse(text)?;
        text.expect("}")?;
        Ok(Item { visibility, module })
    }
}

macro_rules! parsed_enums {
    ($(
        $(#[$meta:meta])*
        $name:ident {
            $($variant:ident $((
                $first:ident: $first_type:ty $(, $field:ident: $type:ty)*
            ))?),+ $(,)?
        }
    )*) => {$(
        $(#[$meta])*
        pub(crate) enum $name {
            $($variant $(($first_type $(, $type)*))?),+
        }

        impl $crate::parse::Parse for $name {
            fn parse(
                text: &mut $crate::parse::Text<'_>,
            ) -> Result<Self, $crate::parse::ParseError> {
                let error = text.error();
                match text.word() {
                    $(stringify!($variant) => {
                        $(
                            text.expect("(")?;
                            let $first = <$first_type as $crate::parse::Parse>::parse(text)?;
                            $(
                                text.expect(",")?;
                                let $field = <$type as $crate::parse::Parse>::parse(text)?;
                            )*
                            text.expect(")")?;
                        )?
                        Ok($name::$variant $(($first $(, $field)*))?)
                    })+
                    _ => Err(error),
                }
            }
        }
    )*};
}

macro_rules! choices {
    ($($name:ident { $($variant:ident),+ $(,)? })*) => {
        $crate::parse::parsed_enums! {$(
            #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
            $name { $($variant),+ }
        )*}

        $(impl $name {
            pub(crate) const ALL: [$name; [$($name::$variant),+].len()] = [$($name::$variant),+];
        })*
    };
}

pub(crate) use choices;
pub(crate) use parsed_enums;

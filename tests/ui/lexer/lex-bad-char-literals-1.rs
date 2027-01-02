static c3: char =
    '\x1' //~ ERROR: numeric character escape is too short
;

static s3: &'static str =
    "\x1" //~ ERROR: numeric character escape is too short
;

static c: char =
    '\●' //~ ERROR: unknown character escape
;

static s: &'static str =
    "\●" //~ ERROR: unknown character escape
;

fn main() {}

//@ reference: expr.literal.escape.hex-ascii
//@ reference: expr.literal.escape.simple
//@ reference: lex.token.literal.char-escape.ascii
//@ reference: lex.token.literal.char-escape.intro

use crate::{
    api::*,
    ops::syntax::{self, Cursor, Token},
};
#[derive(Clone)]
pub(crate) enum Expr {
    Number(f64),
    Text(String),
    Regex(String),
    Variable(String),
    Field(Box<Expr>),
    Array(String, Box<Expr>),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Assign(String, Box<Expr>, Box<Expr>),
    Increment(Box<Expr>, bool, bool),
    Call(String, Vec<Expr>),
    Conditional(Box<Expr>, Box<Expr>, Box<Expr>),
}
#[derive(Clone)]
pub(crate) enum Statement {
    Block(Vec<Statement>),
    Expression(Expr),
    Print(bool, Vec<Expr>),
    If(Expr, Box<Statement>, Option<Box<Statement>>),
    While(Expr, Box<Statement>),
    For(Option<Expr>, Option<Expr>, Option<Expr>, Box<Statement>),
    ForIn(String, String, Box<Statement>),
    Break,
    Continue,
    Next,
    Exit(Option<Expr>),
}
pub(crate) struct Program {
    pub begin: Vec<Statement>,
    pub rules: Vec<(Option<Expr>, Statement)>,
    pub end: Vec<Statement>,
}
fn keyword(cursor: &Cursor, name: &str) -> bool {
    matches!(cursor.peek(),Token::Identifier(s) if s==name)
}
fn separators(cursor: &mut Cursor) {
    while cursor.eat(";") {}
}
fn operator(token: &Token) -> Option<(u8, bool, &str)> {
    let name = match token {
        Token::Symbol(s) | Token::Identifier(s) => s.as_str(),
        _ => return None,
    };
    Some((
        match name {
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" => 1,
            "?" => 2,
            "||" => 3,
            "&&" => 4,
            "in" => 5,
            "~" | "!~" | "==" | "!=" | "<" | ">" | "<=" | ">=" => 6,
            "+" | "-" => 8,
            "*" | "/" | "%" => 9,
            _ => return None,
        },
        matches!(name, "=" | "+=" | "-=" | "*=" | "/=" | "%="),
        name,
    ))
}
fn concat_start(token: &Token) -> bool {
    match token {
        Token::Number(_) | Token::String(_) => true,
        Token::Identifier(s) => !matches!(s.as_str(), "in" | "else" | "BEGIN" | "END"),
        Token::Symbol(s) => s == "$" || s == "(",
        _ => false,
    }
}
fn expression(cursor: &mut Cursor, minimum: u8) -> RemeResult<Expr> {
    expression_context(cursor, minimum, false)
}
fn expression_context(cursor: &mut Cursor, minimum: u8, print_argument: bool) -> RemeResult<Expr> {
    cursor.enter()?;
    let mut left = match cursor.next() {
        Token::Number(n) => {
            let n = n
                .parse::<f64>()
                .map_err(|_| RemeError::config("invalid awk number"))?;
            if !n.is_finite() {
                return Err(RemeError::config("awk numbers must be finite"));
            }
            Expr::Number(n)
        }
        Token::String(s) => Expr::Text(s),
        Token::Pattern(s) => Expr::Regex(s),
        Token::Identifier(name) => {
            if matches!(
                name.as_str(),
                "ENVIRON" | "ARGV" | "ARGC" | "PROCINFO" | "getline" | "system"
            ) {
                return Err(RemeError::config(format!("unsupported awk name: {name}")));
            }
            if cursor.eat("(") {
                let mut args = Vec::new();
                if !cursor.eat(")") {
                    loop {
                        args.push(expression(cursor, 1)?);
                        if cursor.eat(")") {
                            break;
                        }
                        cursor.expect(",")?;
                    }
                }
                Expr::Call(name, args)
            } else if name == "length" {
                Expr::Call(name, vec![])
            } else if cursor.eat("[") {
                let key = expression(cursor, 1)?;
                cursor.expect("]")?;
                Expr::Array(name, Box::new(key))
            } else {
                Expr::Variable(name)
            }
        }
        Token::Symbol(s) if s == "(" => {
            let e = expression(cursor, 1)?;
            cursor.expect(")")?;
            e
        }
        Token::Symbol(s) if s == "$" => Expr::Field(Box::new(expression(cursor, 11)?)),
        Token::Symbol(s) if ["!", "+", "-"].contains(&s.as_str()) => {
            Expr::Unary(s, Box::new(expression(cursor, 10)?))
        }
        Token::Symbol(s) if s == "++" || s == "--" => {
            Expr::Increment(Box::new(expression(cursor, 11)?), s == "++", false)
        }
        _ => return Err(RemeError::config("expected awk expression")),
    };
    let mut chain = 0;
    loop {
        chain += 1;
        if chain > cursor.limits.max_vm_stack {
            return Err(RemeError::limit("awk expression depth"));
        }
        if minimum <= 10 && cursor.eat("++") {
            left = Expr::Increment(Box::new(left), true, true);
            continue;
        }
        if minimum <= 10 && cursor.eat("--") {
            left = Expr::Increment(Box::new(left), false, true);
            continue;
        }
        let next = operator(cursor.peek()).map(|(p, a, s)| (p, a, s.to_owned()));
        if let Some((power, assignment, name)) = next {
            if power < minimum || (print_argument && name == ">") {
                break;
            }
            cursor.next();
            if name == "?" {
                let yes = expression_context(cursor, 1, print_argument)?;
                cursor.expect(":")?;
                let no = expression_context(cursor, power, print_argument)?;
                left = Expr::Conditional(Box::new(left), Box::new(yes), Box::new(no));
                continue;
            }
            let right = expression_context(
                cursor,
                if assignment { power } else { power + 1 },
                print_argument,
            )?;
            left = if assignment {
                Expr::Assign(name, Box::new(left), Box::new(right))
            } else {
                Expr::Binary(name, Box::new(left), Box::new(right))
            };
        } else if minimum <= 7 && concat_start(cursor.peek()) {
            left = Expr::Binary(
                "concat".into(),
                Box::new(left),
                Box::new(expression_context(cursor, 8, print_argument)?),
            );
        } else {
            break;
        }
    }
    cursor.leave();
    Ok(left)
}
fn statement(cursor: &mut Cursor) -> RemeResult<Statement> {
    cursor.enter()?;
    separators(cursor);
    let result = if cursor.eat("{") {
        let mut statements = Vec::new();
        separators(cursor);
        while !cursor.eat("}") {
            if matches!(cursor.peek(), Token::End) {
                return Err(RemeError::config("unclosed awk block"));
            }
            statements.push(statement(cursor)?);
            separators(cursor);
        }
        Statement::Block(statements)
    } else if keyword(cursor, "if") {
        cursor.next();
        cursor.expect("(")?;
        let condition = expression(cursor, 1)?;
        cursor.expect(")")?;
        let yes = statement(cursor)?;
        separators(cursor);
        let no = if keyword(cursor, "else") {
            cursor.next();
            Some(Box::new(statement(cursor)?))
        } else {
            None
        };
        Statement::If(condition, Box::new(yes), no)
    } else if keyword(cursor, "while") {
        cursor.next();
        cursor.expect("(")?;
        let condition = expression(cursor, 1)?;
        cursor.expect(")")?;
        Statement::While(condition, Box::new(statement(cursor)?))
    } else if keyword(cursor, "for") {
        cursor.next();
        cursor.expect("(")?;
        let saved = cursor.position;
        let for_in = if let Token::Identifier(variable) = cursor.next() {
            if keyword(cursor, "in") {
                cursor.next();
                let array = cursor.identifier()?;
                Some((variable, array))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((variable, array)) = for_in {
            cursor.expect(")")?;
            Statement::ForIn(variable, array, Box::new(statement(cursor)?))
        } else {
            cursor.position = saved;
            let init = if cursor.eat(";") {
                None
            } else {
                let e = expression(cursor, 1)?;
                cursor.expect(";")?;
                Some(e)
            };
            let condition = if cursor.eat(";") {
                None
            } else {
                let e = expression(cursor, 1)?;
                cursor.expect(";")?;
                Some(e)
            };
            let step = if cursor.eat(")") {
                None
            } else {
                let e = expression(cursor, 1)?;
                cursor.expect(")")?;
                Some(e)
            };
            Statement::For(init, condition, step, Box::new(statement(cursor)?))
        }
    } else if keyword(cursor, "print") || keyword(cursor, "printf") {
        let formatted = keyword(cursor, "printf");
        cursor.next();
        let mut args = Vec::new();
        if !cursor.peek().symbol(";")
            && !cursor.peek().symbol("}")
            && !matches!(cursor.peek(), Token::End)
        {
            loop {
                // A top-level > is output redirection, which this engine rejects.
                // Parenthesized expressions still allow comparison with >.
                args.push(expression_context(cursor, 1, true)?);
                if !cursor.eat(",") {
                    break;
                }
            }
        }
        if formatted && args.is_empty() {
            return Err(RemeError::config("awk printf needs a format"));
        }
        Statement::Print(formatted, args)
    } else if keyword(cursor, "break") {
        cursor.next();
        Statement::Break
    } else if keyword(cursor, "continue") {
        cursor.next();
        Statement::Continue
    } else if keyword(cursor, "next") {
        cursor.next();
        Statement::Next
    } else if keyword(cursor, "exit") {
        cursor.next();
        let value = if cursor.peek().symbol(";")
            || cursor.peek().symbol("}")
            || matches!(cursor.peek(), Token::End)
        {
            None
        } else {
            Some(expression(cursor, 1)?)
        };
        Statement::Exit(value)
    } else {
        Statement::Expression(expression(cursor, 1)?)
    };
    cursor.leave();
    Ok(result)
}
pub(crate) fn parse(program: &str, limits: &RemeOperationLimits) -> RemeResult<Program> {
    let tokens = syntax::lex(program, true, limits)?;
    let mut cursor = Cursor::new(tokens, limits);
    let mut program = Program {
        begin: vec![],
        rules: vec![],
        end: vec![],
    };
    separators(&mut cursor);
    while !matches!(cursor.peek(), Token::End) {
        if keyword(&cursor, "BEGIN") {
            cursor.next();
            program.begin.push(statement(&mut cursor)?);
        } else if keyword(&cursor, "END") {
            cursor.next();
            program.end.push(statement(&mut cursor)?);
        } else {
            let condition = if cursor.peek().symbol("{") {
                None
            } else {
                Some(expression(&mut cursor, 1)?)
            };
            let action = if cursor.peek().symbol("{") {
                statement(&mut cursor)?
            } else {
                Statement::Print(false, vec![])
            };
            program.rules.push((condition, action));
        }
        separators(&mut cursor);
    }
    Ok(program)
}

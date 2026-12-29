use crate::{
    api::*,
    ops::syntax::{self, Cursor, Token},
};
use serde_json::Value;
use std::sync::Arc;
pub(crate) type Expr = Arc<Expression>;
#[derive(Clone)]
pub(crate) enum Access {
    Field(String, bool),
    Index(i64, bool),
    Variable(String, bool),
    Iterate(bool),
}
#[derive(Clone)]
pub(crate) enum Expression {
    Identity,
    Literal(Value),
    Variable(String),
    Access(Expr, Access),
    Pipe(Expr, Expr),
    Comma(Expr, Expr),
    Binary(String, Expr, Expr),
    Unary(String, Expr),
    Array(Option<Expr>),
    Object(Vec<(String, Expr)>),
    Call(String, Vec<Expr>),
    Conditional(Expr, Expr, Expr),
}
fn precedence(token: &Token) -> Option<(u8, &str)> {
    let name = match token {
        Token::Symbol(s) | Token::Identifier(s) => s.as_str(),
        _ => return None,
    };
    Some((
        match name {
            "|" => 1,
            "," => 2,
            "//" => 3,
            "or" => 4,
            "and" => 5,
            "==" | "!=" | "<" | ">" | "<=" | ">=" => 6,
            "+" | "-" => 7,
            "*" | "/" | "%" => 8,
            _ => return None,
        },
        name,
    ))
}
fn expression(cursor: &mut Cursor, minimum: u8) -> RemeResult<Expr> {
    expression_context(cursor, minimum, true)
}
fn expression_context(cursor: &mut Cursor, minimum: u8, allow_comma: bool) -> RemeResult<Expr> {
    cursor.enter()?;
    let mut left = match cursor.next() {
        Token::Symbol(s) if s == "." => Arc::new(Expression::Identity),
        Token::Field(field) => Arc::new(Expression::Access(
            Arc::new(Expression::Identity),
            Access::Field(field, cursor.eat("?")),
        )),
        Token::Symbol(s) if s == "$" => Arc::new(Expression::Variable(cursor.identifier()?)),
        Token::Symbol(s) if s == "(" => {
            let value = expression(cursor, 1)?;
            cursor.expect(")")?;
            value
        }
        Token::Symbol(s) if s == "[" => {
            if cursor.eat("]") {
                Arc::new(Expression::Array(None))
            } else {
                let value = expression(cursor, 1)?;
                cursor.expect("]")?;
                Arc::new(Expression::Array(Some(value)))
            }
        }
        Token::Symbol(s) if s == "{" => {
            let mut fields = Vec::new();
            if !cursor.eat("}") {
                loop {
                    let key = match cursor.next() {
                        Token::Identifier(s) | Token::String(s) => s,
                        _ => return Err(RemeError::config("jq object keys must be literal")),
                    };
                    let value = if cursor.eat(":") {
                        // A field value permits pipes, but its unparenthesized
                        // comma belongs to the surrounding object.
                        expression_context(cursor, 1, false)?
                    } else {
                        Arc::new(Expression::Access(
                            Arc::new(Expression::Identity),
                            Access::Field(key.clone(), false),
                        ))
                    };
                    fields.push((key, value));
                    if cursor.eat("}") {
                        break;
                    }
                    cursor.expect(",")?;
                }
            }
            Arc::new(Expression::Object(fields))
        }
        Token::Symbol(s) if s == "-" => Arc::new(Expression::Unary(s, expression(cursor, 9)?)),
        Token::Number(n) => Arc::new(Expression::Literal(
            serde_json::from_str(&n).map_err(|_| RemeError::config("invalid jq number"))?,
        )),
        Token::String(s) => Arc::new(Expression::Literal(Value::String(s))),
        Token::Identifier(name) if name == "null" => Arc::new(Expression::Literal(Value::Null)),
        Token::Identifier(name) if name == "true" || name == "false" => {
            Arc::new(Expression::Literal(Value::Bool(name == "true")))
        }
        Token::Identifier(name) if name == "if" => {
            let condition = expression(cursor, 1)?;
            if cursor.identifier()? != "then" {
                return Err(RemeError::config("jq if needs then"));
            }
            let yes = expression(cursor, 1)?;
            if cursor.identifier()? != "else" {
                return Err(RemeError::config("jq if needs else"));
            }
            let no = expression(cursor, 1)?;
            if cursor.identifier()? != "end" {
                return Err(RemeError::config("jq if needs end"));
            }
            Arc::new(Expression::Conditional(condition, yes, no))
        }
        Token::Identifier(name) => {
            let mut args = Vec::new();
            if cursor.eat("(") && !cursor.eat(")") {
                loop {
                    args.push(expression(cursor, 1)?);
                    if cursor.eat(")") {
                        break;
                    }
                    cursor.expect(";")?;
                }
            }
            let arity = match name.as_str() {
                "select" | "map" | "sort_by" | "group_by" | "unique_by" | "has" => 1,
                "keys" | "length" | "add" | "sort" | "unique" | "empty" | "not" | "type"
                | "tostring" | "tonumber" | "values" | "min" | "max" => 0,
                _ => {
                    return Err(RemeError::config(format!(
                        "unsupported jq function: {name}"
                    )));
                }
            };
            if args.len() != arity {
                return Err(RemeError::config("invalid jq function arity"));
            }
            Arc::new(Expression::Call(name, args))
        }
        _ => return Err(RemeError::config("expected jq expression")),
    };
    let mut chain = 0usize;
    loop {
        chain += 1;
        if chain > cursor.limits.max_vm_stack {
            return Err(RemeError::limit("jq expression depth"));
        }
        if let Token::Field(field) = cursor.peek().clone() {
            cursor.next();
            let optional = cursor.eat("?");
            left = Arc::new(Expression::Access(left, Access::Field(field, optional)));
            continue;
        }
        if cursor.eat("[") {
            let access = if cursor.eat("]") {
                Access::Iterate(cursor.eat("?"))
            } else {
                let negative = cursor.eat("-");
                let mut access = match cursor.next() {
                    Token::Number(n) => Access::Index(
                        (n.parse::<f64>()
                            .map_err(|_| RemeError::config("invalid jq numeric index"))?
                            * if negative { -1.0 } else { 1.0 }) as i64,
                        false,
                    ),
                    Token::String(s) if !negative => Access::Field(s, false),
                    Token::Symbol(s) if s == "$" && !negative => {
                        Access::Variable(cursor.identifier()?, false)
                    }
                    _ => return Err(RemeError::config("jq index must be a literal or variable")),
                };
                cursor.expect("]")?;
                if cursor.eat("?") {
                    match &mut access {
                        Access::Field(_, o)
                        | Access::Index(_, o)
                        | Access::Variable(_, o)
                        | Access::Iterate(o) => *o = true,
                    }
                }
                access
            };
            left = Arc::new(Expression::Access(left, access));
            continue;
        }
        let Some((power, name)) = precedence(cursor.peek()) else {
            break;
        };
        if power < minimum || (name == "," && !allow_comma) {
            break;
        }
        let name = name.to_owned();
        cursor.next();
        let right = expression_context(cursor, power + 1, allow_comma)?;
        left = Arc::new(match name.as_str() {
            "|" => Expression::Pipe(left, right),
            "," => Expression::Comma(left, right),
            _ => Expression::Binary(name, left, right),
        });
    }
    cursor.leave();
    Ok(left)
}
pub(crate) fn compile(program: &str, limits: &RemeOperationLimits) -> RemeResult<Expr> {
    let tokens = syntax::lex(program, false, limits)?;
    let mut cursor = Cursor::new(tokens, limits);
    let result = expression(&mut cursor, 1)?;
    if !matches!(cursor.peek(), Token::End) {
        return Err(RemeError::config("unsupported trailing jq syntax"));
    }
    Ok(result)
}

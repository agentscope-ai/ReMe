use super::parser::{Expr, Program, Statement};
use crate::api::*;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Begin,
    Record,
    End,
}
#[derive(Clone)]
pub(crate) enum Instruction {
    Number(f64),
    Text(String),
    AddressVariable(String),
    AddressField,
    AddressArray(String),
    Load,
    Duplicate,
    Pop,
    Store,
    StorePost,
    Unary(String),
    Binary(String),
    ToBool,
    Jump(usize),
    JumpIfFalse(usize),
    JumpFalseKeep(usize),
    JumpTrueKeep(usize),
    Call(String, usize),
    Split(String, usize),
    Substitute(bool),
    Print(bool, usize),
    ForeachInit(usize, String),
    ForeachNext(usize, String, usize),
    ForeachDrop(usize),
    Next,
    Exit(bool),
}
pub(crate) struct CompiledProgram {
    pub begin: Vec<Instruction>,
    pub record: Vec<Instruction>,
    pub end: Vec<Instruction>,
    pub patterns: Vec<String>,
}
struct Loop {
    breaks: Vec<usize>,
    continues: Vec<usize>,
}
struct Compiler {
    code: Vec<Instruction>,
    loops: Vec<Loop>,
    next_loop: usize,
    phase: Phase,
    maximum: usize,
    patterns: std::collections::BTreeSet<String>,
}
impl Compiler {
    fn emit(&mut self, instruction: Instruction) -> RemeResult<usize> {
        if self.code.len() >= self.maximum {
            return Err(RemeError::limit("awk instructions"));
        }
        let at = self.code.len();
        self.code.push(instruction);
        Ok(at)
    }
    fn address(&mut self, expression: &Expr) -> RemeResult<()> {
        match expression {
            Expr::Variable(name) => {
                self.emit(Instruction::AddressVariable(name.clone()))?;
            }
            Expr::Field(index) => {
                self.expression(index)?;
                self.emit(Instruction::AddressField)?;
            }
            Expr::Array(name, index) => {
                self.expression(index)?;
                self.emit(Instruction::AddressArray(name.clone()))?;
            }
            _ => {
                return Err(RemeError::config(
                    "awk assignment needs a variable, field or array entry",
                ));
            }
        }
        Ok(())
    }
    fn pattern(&mut self, e: &Expr) -> RemeResult<()> {
        if let Expr::Regex(s) | Expr::Text(s) = e {
            self.patterns.insert(s.clone());
            self.emit(Instruction::Text(s.clone()))?;
            Ok(())
        } else {
            self.expression(e)
        }
    }
    fn expression(&mut self, e: &Expr) -> RemeResult<()> {
        match e {
            Expr::Number(n) => {
                self.emit(Instruction::Number(*n))?;
            }
            Expr::Text(s) => {
                self.emit(Instruction::Text(s.clone()))?;
            }
            Expr::Regex(pattern) => {
                self.patterns.insert(pattern.clone());
                self.emit(Instruction::Number(0.0))?;
                self.emit(Instruction::AddressField)?;
                self.emit(Instruction::Load)?;
                self.emit(Instruction::Text(pattern.clone()))?;
                self.emit(Instruction::Binary("~".into()))?;
            }
            Expr::Variable(_) | Expr::Field(_) | Expr::Array(_, _) => {
                self.address(e)?;
                self.emit(Instruction::Load)?;
            }
            Expr::Unary(op, value) => {
                self.expression(value)?;
                self.emit(Instruction::Unary(op.clone()))?;
            }
            Expr::Binary(op, left, right) if op == "&&" || op == "||" => {
                self.expression(left)?;
                self.emit(Instruction::ToBool)?;
                let jump = self.emit(if op == "&&" {
                    Instruction::JumpFalseKeep(0)
                } else {
                    Instruction::JumpTrueKeep(0)
                })?;
                self.expression(right)?;
                self.emit(Instruction::ToBool)?;
                let end = self.code.len();
                self.code[jump] = if op == "&&" {
                    Instruction::JumpFalseKeep(end)
                } else {
                    Instruction::JumpTrueKeep(end)
                };
            }
            Expr::Binary(op, left, right) if op == "in" => {
                self.expression(left)?;
                if let Expr::Variable(array) = right.as_ref() {
                    self.emit(Instruction::Text(array.clone()))?;
                } else {
                    return Err(RemeError::config("awk in requires an array name"));
                }
                self.emit(Instruction::Call("in".into(), 2))?;
            }
            Expr::Binary(op, left, right) => {
                self.expression(left)?;
                if op == "~" || op == "!~" {
                    self.pattern(right)?
                } else {
                    self.expression(right)?
                }
                self.emit(Instruction::Binary(op.clone()))?;
            }
            Expr::Assign(op, target, value) => {
                self.address(target)?;
                if op != "=" {
                    self.emit(Instruction::Duplicate)?;
                    self.emit(Instruction::Load)?;
                }
                self.expression(value)?;
                if op != "=" {
                    self.emit(Instruction::Binary(op[..1].into()))?;
                }
                self.emit(Instruction::Store)?;
            }
            Expr::Increment(target, increment, postfix) => {
                self.address(target)?;
                self.emit(Instruction::Duplicate)?;
                self.emit(Instruction::Load)?;
                if *postfix {
                    self.emit(Instruction::Duplicate)?;
                }
                self.emit(Instruction::Number(1.0))?;
                self.emit(Instruction::Binary(
                    if *increment { "+" } else { "-" }.into(),
                ))?;
                self.emit(if *postfix {
                    Instruction::StorePost
                } else {
                    Instruction::Store
                })?;
            }
            Expr::Conditional(condition, yes, no) => {
                self.expression(condition)?;
                let skip = self.emit(Instruction::JumpIfFalse(0))?;
                self.expression(yes)?;
                let end = self.emit(Instruction::Jump(0))?;
                self.code[skip] = Instruction::JumpIfFalse(self.code.len());
                self.expression(no)?;
                self.code[end] = Instruction::Jump(self.code.len());
            }
            Expr::Call(name, args) => match name.as_str() {
                "sub" | "gsub" => {
                    if !(2..=3).contains(&args.len()) {
                        return Err(RemeError::config("awk sub/gsub needs 2 or 3 arguments"));
                    }
                    self.pattern(&args[0])?;
                    self.expression(&args[1])?;
                    if let Some(target) = args.get(2) {
                        self.address(target)?
                    } else {
                        self.emit(Instruction::Number(0.0))?;
                        self.emit(Instruction::AddressField)?;
                    }
                    self.emit(Instruction::Substitute(name == "gsub"))?;
                }
                "split" => {
                    if !(2..=3).contains(&args.len()) {
                        return Err(RemeError::config("awk split needs 2 or 3 arguments"));
                    }
                    self.expression(&args[0])?;
                    let Expr::Variable(array) = &args[1] else {
                        return Err(RemeError::config("awk split requires an array name"));
                    };
                    if let Some(separator) = args.get(2) {
                        self.pattern(separator)?
                    }
                    self.emit(Instruction::Split(array.clone(), args.len() - 1))?;
                }
                _ => {
                    let valid = match name.as_str() {
                        "length" => args.len() <= 1,
                        "substr" => (2..=3).contains(&args.len()),
                        "index" => args.len() == 2,
                        "tolower" | "toupper" | "int" | "sqrt" | "abs" => args.len() == 1,
                        _ => false,
                    };
                    if !valid {
                        return Err(RemeError::config(format!(
                            "unsupported awk function or arity: {name}"
                        )));
                    }
                    for argument in args {
                        self.expression(argument)?
                    }
                    self.emit(Instruction::Call(name.clone(), args.len()))?;
                }
            },
        }
        Ok(())
    }
    fn statement(&mut self, s: &Statement) -> RemeResult<()> {
        match s {
            Statement::Block(statements) => {
                for s in statements {
                    self.statement(s)?
                }
            }
            Statement::Expression(e) => {
                self.expression(e)?;
                self.emit(Instruction::Pop)?;
            }
            Statement::Print(formatted, args) => {
                for arg in args {
                    self.expression(arg)?
                }
                self.emit(Instruction::Print(*formatted, args.len()))?;
            }
            Statement::If(condition, yes, no) => {
                self.expression(condition)?;
                let skip = self.emit(Instruction::JumpIfFalse(0))?;
                self.statement(yes)?;
                let end = self.emit(Instruction::Jump(0))?;
                self.code[skip] = Instruction::JumpIfFalse(self.code.len());
                if let Some(no) = no {
                    self.statement(no)?
                }
                self.code[end] = Instruction::Jump(self.code.len());
            }
            Statement::While(condition, body) => {
                let start = self.code.len();
                self.expression(condition)?;
                let end = self.emit(Instruction::JumpIfFalse(0))?;
                self.loops.push(Loop {
                    breaks: vec![],
                    continues: vec![],
                });
                self.statement(body)?;
                let continuing = start;
                self.emit(Instruction::Jump(start))?;
                let finished = self.code.len();
                self.code[end] = Instruction::JumpIfFalse(finished);
                self.patch_loop(continuing, finished)?;
            }
            Statement::For(init, condition, step, body) => {
                if let Some(init) = init {
                    self.expression(init)?;
                    self.emit(Instruction::Pop)?;
                }
                let start = self.code.len();
                if let Some(condition) = condition {
                    self.expression(condition)?
                } else {
                    self.emit(Instruction::Number(1.0))?;
                }
                let end = self.emit(Instruction::JumpIfFalse(0))?;
                self.loops.push(Loop {
                    breaks: vec![],
                    continues: vec![],
                });
                self.statement(body)?;
                let continuing = self.code.len();
                if let Some(step) = step {
                    self.expression(step)?;
                    self.emit(Instruction::Pop)?;
                }
                self.emit(Instruction::Jump(start))?;
                let finished = self.code.len();
                self.code[end] = Instruction::JumpIfFalse(finished);
                self.patch_loop(continuing, finished)?;
            }
            Statement::ForIn(variable, array, body) => {
                let id = self.next_loop;
                self.next_loop += 1;
                self.emit(Instruction::ForeachInit(id, array.clone()))?;
                let start = self.code.len();
                let next = self.emit(Instruction::ForeachNext(id, variable.clone(), 0))?;
                self.loops.push(Loop {
                    breaks: vec![],
                    continues: vec![],
                });
                self.statement(body)?;
                self.emit(Instruction::Jump(start))?;
                let drop = self.code.len();
                self.emit(Instruction::ForeachDrop(id))?;
                self.code[next] = Instruction::ForeachNext(id, variable.clone(), drop);
                self.patch_loop(start, drop)?;
            }
            Statement::Break | Statement::Continue => {
                if self.loops.is_empty() {
                    return Err(RemeError::config("awk break/continue outside a loop"));
                }
                let position = self.emit(Instruction::Jump(0))?;
                let frame = self.loops.last_mut().expect("loop");
                if matches!(s, Statement::Break) {
                    frame.breaks.push(position)
                } else {
                    frame.continues.push(position)
                }
            }
            Statement::Next => {
                if self.phase != Phase::Record {
                    return Err(RemeError::config(
                        "awk next only belongs in a record action",
                    ));
                }
                self.emit(Instruction::Next)?;
            }
            Statement::Exit(value) => {
                if let Some(e) = value {
                    self.expression(e)?
                }
                self.emit(Instruction::Exit(value.is_some()))?;
            }
        }
        Ok(())
    }
    fn patch_loop(&mut self, continuing: usize, finished: usize) -> RemeResult<()> {
        let frame = self
            .loops
            .pop()
            .ok_or_else(|| RemeError::state("missing compiler loop"))?;
        for position in frame.breaks {
            self.code[position] = Instruction::Jump(finished)
        }
        for position in frame.continues {
            self.code[position] = Instruction::Jump(continuing)
        }
        Ok(())
    }
}
pub(crate) fn compile(
    program: Program,
    limits: &RemeOperationLimits,
) -> RemeResult<CompiledProgram> {
    fn compiler(phase: Phase, limits: &RemeOperationLimits) -> Compiler {
        Compiler {
            code: vec![],
            loops: vec![],
            next_loop: 0,
            phase,
            maximum: limits.max_program_instructions,
            patterns: Default::default(),
        }
    }
    let mut begin = compiler(Phase::Begin, limits);
    for statement in program.begin {
        begin.statement(&statement)?
    }
    let mut record = compiler(Phase::Record, limits);
    for (condition, action) in program.rules {
        let skip = if let Some(condition) = condition {
            record.expression(&condition)?;
            Some(record.emit(Instruction::JumpIfFalse(0))?)
        } else {
            None
        };
        record.statement(&action)?;
        if let Some(skip) = skip {
            record.code[skip] = Instruction::JumpIfFalse(record.code.len())
        }
    }
    let mut end = compiler(Phase::End, limits);
    for statement in program.end {
        end.statement(&statement)?
    }
    if begin.code.len() + record.code.len() + end.code.len() > limits.max_program_instructions {
        return Err(RemeError::limit("awk instructions"));
    }
    let patterns = begin
        .patterns
        .into_iter()
        .chain(record.patterns)
        .chain(end.patterns)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(CompiledProgram {
        begin: begin.code,
        record: record.code,
        end: end.code,
        patterns,
    })
}

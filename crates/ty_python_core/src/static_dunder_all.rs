//! Analysis of a module's `__all__` before semantic indexing.

use ruff_db::parsed::parsed_module;
use ruff_python_ast::{
    self as ast,
    name::Name,
    visitor::source_order::{
        SourceOrderVisitor, walk_expr as walk_source_order_expr,
        walk_stmt as walk_source_order_stmt,
    },
};

use crate::{Db, ProgramFile};

/// Returns the elements of a list or tuple directly assigned to `__all__`.
fn literal_dunder_all_assignment(stmt: &ast::Stmt) -> Option<&[ast::Expr]> {
    let (target, value) = match stmt {
        ast::Stmt::Assign(ast::StmtAssign { targets, value, .. }) => {
            let [target] = targets.as_slice() else {
                return None;
            };
            (target, value.as_ref())
        }
        ast::Stmt::AnnAssign(ast::StmtAnnAssign {
            target,
            value: Some(value),
            ..
        }) => (target.as_ref(), value.as_ref()),
        _ => return None,
    };
    if !matches!(target, ast::Expr::Name(name) if name.id == "__all__") {
        return None;
    }
    match value {
        ast::Expr::List(ast::ExprList { elts, .. })
        | ast::Expr::Tuple(ast::ExprTuple { elts, .. }) => Some(elts),
        _ => None,
    }
}

/// Returns a literal `__all__` without resolving imports or indexing the file.
///
/// This avoids expanding every name from a module that defines a small `__all__` after importing
/// a large namespace. Other uses of `__all__` fall back to collecting all potentially exported names.
#[salsa::tracked(returns(as_deref), heap_size=ruff_memory_usage::heap_size)]
pub fn static_dunder_all(db: &dyn Db, file: ProgramFile<'_>) -> Option<Box<[Name]>> {
    let parsed = parsed_module(db, file.python_file(db));
    let module = parsed.load(db);
    let (position, elements) = module
        .suite()
        .iter()
        .enumerate()
        .find_map(|(position, stmt)| {
            literal_dunder_all_assignment(stmt).map(|elements| (position, elements))
        })?;
    let mut names = elements
        .iter()
        .map(|element| Some(Name::new(element.as_string_literal_expr()?.value.to_str())))
        .collect::<Option<Vec<_>>>()?;

    for (index, stmt) in module.suite().iter().enumerate() {
        let mut finder = UnknownDunderAllUse {
            initialized: index > position,
            found: false,
        };
        if index == position {
            if let ast::Stmt::AnnAssign(assignment) = stmt {
                finder.visit_expr(&assignment.annotation);
            }
        } else {
            finder.visit_stmt(stmt);
        }
        if finder.found {
            return None;
        }
    }

    names.sort_unstable();
    names.dedup();
    // A wildcard import can expose many modules whose definitions we never
    // inspect. Keep stubs, which are often used for later lookups. A frozen
    // check can release the syntax of a dependency used only for its exports.
    if db.files().is_frozen() {
        let source = file.file(db);
        if source.source_type(db) == ast::PySourceType::Python
            && !source.path(db).is_vendored_path()
            && !db.should_check_file(source)
        {
            parsed.clear_if_unused(&module);
        }
    }

    Some(names.into_boxed_slice())
}

/// Finds operations that cannot be evaluated by `static_dunder_all`.
struct UnknownDunderAllUse {
    initialized: bool,
    found: bool,
}

impl<'a> SourceOrderVisitor<'a> for UnknownDunderAllUse {
    fn visit_expr(&mut self, expr: &'a ast::Expr) {
        if let ast::Expr::Name(name) = expr
            && name.id == "__all__"
        {
            self.found = true;
        } else if !self.found {
            walk_source_order_expr(self, expr);
        }
    }

    fn visit_identifier(&mut self, identifier: &'a ast::Identifier) {
        if identifier == "__all__" {
            self.found = true;
        }
    }

    fn visit_stmt(&mut self, stmt: &'a ast::Stmt) {
        // A wildcard import can replace an existing `__all__`, but one before the literal
        // assignment is overwritten by that assignment.
        if self.initialized
            && let ast::Stmt::ImportFrom(import) = stmt
            && import.names.iter().any(|alias| &alias.name == "*")
        {
            self.found = true;
        } else if !self.found {
            walk_source_order_stmt(self, stmt);
        }
    }
}

#[cfg(test)]
mod tests {
    use ruff_db::files::system_path_to_file;
    use ruff_db::system::DbWithWritableSystem;

    use super::*;
    use crate::TestProgramDb;
    use crate::db::tests::TestDbBuilder;

    #[test]
    fn exports_follow_dependency_edits() -> anyhow::Result<()> {
        let mut db = TestDbBuilder::new()
            .with_file("/src/library.py", "")
            .build()?;
        let file = system_path_to_file(&db, "/src/library.py")?;

        for (source, expected) in [
            ("__all__ = ['z', 'a', 'a']", Some(vec!["a", "z"])),
            ("__all__: tuple[str] = ('b',)", Some(vec!["b"])),
            ("__all__ = ['b', name]", None),
            ("__all__ = ['b']\nfrom other import *", None),
            ("from other import *\n__all__ = []", Some(vec![])),
            ("__all__ = ['b']\n__all__.append('c')", None),
            ("public = 1", None),
            ("__ａｌｌ__ = ['x']", Some(vec!["x"])),
        ] {
            db.write_file("/src/library.py", source)?;
            let program_file = db.program().program_file(&db, file);
            let names = static_dunder_all(&db, program_file);
            assert_eq!(
                names.map(|names| names.iter().map(Name::as_str).collect::<Vec<_>>()),
                expected,
                "{source}",
            );
        }
        Ok(())
    }
}

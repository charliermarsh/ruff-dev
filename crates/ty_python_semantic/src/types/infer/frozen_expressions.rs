use itertools::Either;
use salsa::plumbing::{AsId, FromId, Id};
use ty_python_core::ExpressionNodeKey;
use ty_python_core::ast_ids::CompactExpressionEntry;

use crate::types::{
    ClassLiteral, ClassType, DynamicType, LiteralValueType, LiteralValueTypeKind,
    NominalInstanceType, StringLiteralType, Type,
};

type Entry<'db> = (ExpressionNodeKey, Type<'db>);
type SmallEntry = (ExpressionNodeKey, u32);

enum View<'a, 'db> {
    Compact(&'a [CompactExpressionEntry], &'a [Type<'db>]),
    Mixed(&'a [SmallEntry], &'a [Type<'db>]),
    Wide(&'a [Entry<'db>]),
}

/// Expression types in node order. Most regions need only a node index and
/// a compact type per expression. The less common representation uses a thin
/// pointer so that the map still occupies two words inside each inference result.
#[derive(Debug, Eq, PartialEq, get_size2::GetSize, salsa::SalsaValue)]
pub(super) struct FrozenExpressions<'db>(Entries<'db>);

#[cfg(target_pointer_width = "64")]
static_assertions::assert_eq_size!(FrozenExpressions, [usize; 2]);

#[derive(Debug, Eq, PartialEq, get_size2::GetSize, salsa::SalsaValue)]
enum Entries<'db> {
    Packed(Box<[CompactExpressionEntry]>),
    Extended(Box<ExtendedEntries<'db>>),
}

#[derive(Debug, Eq, PartialEq, get_size2::GetSize, salsa::SalsaValue)]
enum ExtendedEntries<'db> {
    Wide(Box<[Entry<'db>]>),
    Compact {
        entries: Box<[CompactExpressionEntry]>,
        overflow: Box<[Type<'db>]>,
    },
    Mixed {
        entries: Box<[SmallEntry]>,
        overflow: Box<[Type<'db>]>,
    },
}

impl Default for FrozenExpressions<'_> {
    fn default() -> Self {
        Self(Entries::Packed(Box::default()))
    }
}

impl<'db> FrozenExpressions<'db> {
    pub(super) fn from_sorted(entries: Vec<Entry<'db>>) -> Self {
        // The most common case needs just a key and a type handle. A tag
        // and 22 payload bits fit alongside a 14-bit key in five bytes.
        if let Some(packed) = Self::try_compact(&entries) {
            return packed;
        }
        Self(Entries::Extended(Box::new(Self::extend(entries))))
    }

    fn try_compact(entries: &[Entry<'db>]) -> Option<Self> {
        let mut packed = Vec::with_capacity(entries.len());
        let mut overflow = Vec::new();
        for &(key, ty) in entries {
            let code = if let Some(code) = encode(ty)
                && code & (LIMIT - 1) < (1 << 22)
            {
                ((code >> BITS) << 22) | (code & (LIMIT - 1))
            } else {
                // A zero tag indicates an index. If larger IDs are common,
                // the wider format is cheaper than a spill table.
                let index = u32::try_from(overflow.len()).ok()?;
                overflow.push(ty);
                if index >= (1 << 22) || size_of_val(overflow.as_slice()) > 3 * entries.len() {
                    return None;
                }
                index
            };
            packed.push(CompactExpressionEntry::new(key, code)?);
        }
        let entries = packed.into_boxed_slice();
        if overflow.is_empty() {
            Some(Self(Entries::Packed(entries)))
        } else {
            Some(Self(Entries::Extended(Box::new(
                ExtendedEntries::Compact {
                    entries,
                    overflow: overflow.into_boxed_slice(),
                },
            ))))
        }
    }

    fn extend(entries: Vec<Entry<'db>>) -> ExtendedEntries<'db> {
        // A zero tag denotes an index into the spill slice. Even in the worst
        // case, where every entry spills, those indices must fit in 28 bits.
        if entries.len() > LIMIT as usize {
            return ExtendedEntries::Wide(entries.into_boxed_slice());
        }
        let mut overflow = Vec::new();
        let mut next = 0_u32;
        let packed: Box<[_]> = entries
            .iter()
            .map(|&(key, ty)| {
                let code = encode(ty).unwrap_or_else(|| {
                    overflow.push(ty);
                    next += 1;
                    next - 1
                });
                (key, code)
            })
            .collect();

        // After many edits, most handles can have nonzero generations.
        // Keep the original slice if a spill table would cost more space.
        if size_of_val(&*packed) + size_of_val(overflow.as_slice())
            >= size_of_val(entries.as_slice())
        {
            ExtendedEntries::Wide(entries.into_boxed_slice())
        } else {
            ExtendedEntries::Mixed {
                entries: packed,
                overflow: overflow.into_boxed_slice(),
            }
        }
    }

    fn view(&self) -> View<'_, 'db> {
        match &self.0 {
            Entries::Packed(entries) => View::Compact(entries, &[]),
            Entries::Extended(data) => match data.as_ref() {
                ExtendedEntries::Wide(entries) => View::Wide(entries),
                ExtendedEntries::Mixed { entries, overflow } => View::Mixed(entries, overflow),
                ExtendedEntries::Compact { entries, overflow } => View::Compact(entries, overflow),
            },
        }
    }

    pub(super) fn get(&self, key: ExpressionNodeKey) -> Option<Type<'db>> {
        match self.view() {
            View::Compact(entries, overflow) => {
                let i = entries
                    .binary_search_by_key(&key, |entry| entry.key())
                    .ok()?;
                Some(decode_compact(entries[i], overflow))
            }
            View::Wide(entries) => {
                let i = entries.binary_search_by_key(&key, |entry| entry.0).ok()?;
                Some(entries[i].1)
            }
            View::Mixed(entries, overflow) => {
                let i = entries.binary_search_by_key(&key, |entry| entry.0).ok()?;
                Some(decode(entries[i].1, overflow))
            }
        }
    }

    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = Entry<'db>> + '_ {
        match self.view() {
            View::Compact(entries, overflow) => Either::Left(
                entries
                    .iter()
                    .map(move |&entry| (entry.key(), decode_compact(entry, overflow))),
            ),
            View::Wide(entries) => Either::Right(Either::Left(entries.iter().copied())),
            View::Mixed(entries, overflow) => Either::Right(Either::Right(
                entries
                    .iter()
                    .map(move |&(key, code)| (key, decode(code, overflow))),
            )),
        }
    }

    pub(super) fn map_values(
        &mut self,
        mut f: impl FnMut(ExpressionNodeKey, Type<'db>) -> Type<'db>,
    ) {
        *self = Self::from_sorted(self.iter().map(|(key, ty)| (key, f(key, ty))).collect());
    }
}

// The low 28 bits hold the entire ID, including its generation. Any ID
// that does not fit is stored as the original Type in the overflow slice.
const BITS: u32 = 28;
const LIMIT: u32 = 1 << BITS;
const SIMPLE: u32 = 1 << BITS;
const INT: u32 = 2 << BITS;
const STRING: u32 = 3 << BITS;
const CLASS: u32 = 4 << BITS;
const INSTANCE: u32 = 5 << BITS;
const GENERIC_INSTANCE: u32 = 6 << BITS;
const FUNCTION: u32 = 7 << BITS;
const METHOD: u32 = 8 << BITS;
const MODULE: u32 = 9 << BITS;
const UNION: u32 = 10 << BITS;
const INTERSECTION: u32 = 11 << BITS;
const CALLABLE: u32 = 12 << BITS;
const GENERIC: u32 = 13 << BITS;
const TUPLE: u32 = 14 << BITS;
const TYPE_VAR: u32 = 15 << BITS;

fn encode(ty: Type<'_>) -> Option<u32> {
    let (tag, id) = match ty {
        Type::Dynamic(DynamicType::Unknown) => return Some(SIMPLE),
        Type::Dynamic(DynamicType::Any) => return Some(SIMPLE + 1),
        Type::Never => return Some(SIMPLE + 2),
        Type::LiteralValue(literal)
            if literal.is_promotable() && !literal.recursively_defined().is_yes() =>
        {
            match literal.kind() {
                LiteralValueTypeKind::Bool(value) => return Some(SIMPLE + 3 + u32::from(value)),
                LiteralValueTypeKind::Int(value) => {
                    let n = u32::try_from(value.as_i64()).ok()?;
                    return (n < LIMIT).then_some(INT | n);
                }
                LiteralValueTypeKind::String(s) => (STRING, s.as_id()),
                _ => return None,
            }
        }
        Type::ClassLiteral(ClassLiteral::Static(class)) => (CLASS, class.as_id()),
        Type::NominalInstance(instance) if instance.is_object() => return Some(SIMPLE + 5),
        Type::NominalInstance(instance) if let Some(tuple) = instance.exact_tuple() => {
            (TUPLE, tuple.as_id())
        }
        Type::TypeVar(var) => (TYPE_VAR, var.as_id()),
        Type::NominalInstance(instance) => match instance.plain_class()? {
            ClassType::NonGeneric(ClassLiteral::Static(class)) => (INSTANCE, class.as_id()),
            ClassType::Generic(alias) => (GENERIC_INSTANCE, alias.as_id()),
            ClassType::NonGeneric(_) => return None,
        },
        Type::FunctionLiteral(f) => (FUNCTION, f.as_id()),
        Type::BoundMethod(m) => (METHOD, m.as_id()),
        Type::ModuleLiteral(m) => (MODULE, m.as_id()),
        Type::Union(u) => (UNION, u.as_id()),
        Type::Intersection(i) => (INTERSECTION, i.as_id()),
        Type::Callable(c) => (CALLABLE, c.as_id()),
        Type::GenericAlias(g) => (GENERIC, g.as_id()),
        _ => return None,
    };
    let bits = u32::try_from(id.as_bits()).ok()?;
    (bits < LIMIT).then_some(tag | bits)
}

fn decode_compact<'db>(entry: CompactExpressionEntry, overflow: &[Type<'db>]) -> Type<'db> {
    let value = entry.value();
    let code = ((value >> 22) << BITS) | (value & ((1 << 22) - 1));
    decode(code, overflow)
}

fn decode<'db>(code: u32, overflow: &[Type<'db>]) -> Type<'db> {
    let bits = code & (LIMIT - 1);
    let id = || Id::from_bits(u64::from(bits));
    match code - bits {
        SIMPLE => match bits {
            0 => Type::unknown(),
            1 => Type::Dynamic(DynamicType::Any),
            2 => Type::Never,
            5 => Type::object(),
            v => Type::bool_literal(v == 4),
        },
        INT => Type::int_literal(i64::from(bits)),
        STRING => Type::LiteralValue(LiteralValueType::new(
            StringLiteralType::from_id(id()),
            true,
        )),
        CLASS => Type::ClassLiteral(ClassLiteral::Static(FromId::from_id(id()))),
        INSTANCE => Type::NominalInstance(NominalInstanceType::restore_plain_class(
            ClassType::NonGeneric(ClassLiteral::Static(FromId::from_id(id()))),
        )),
        GENERIC_INSTANCE => Type::NominalInstance(NominalInstanceType::restore_plain_class(
            ClassType::Generic(FromId::from_id(id())),
        )),
        FUNCTION => Type::FunctionLiteral(FromId::from_id(id())),
        METHOD => Type::BoundMethod(FromId::from_id(id())),
        MODULE => Type::ModuleLiteral(FromId::from_id(id())),
        UNION => Type::Union(FromId::from_id(id())),
        INTERSECTION => Type::Intersection(FromId::from_id(id())),
        CALLABLE => Type::Callable(FromId::from_id(id())),
        GENERIC => Type::GenericAlias(FromId::from_id(id())),
        TUPLE => Type::tuple(FromId::from_id(id())),
        TYPE_VAR => Type::TypeVar(FromId::from_id(id())),
        _ => overflow[bits as usize],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FunctionType;
    use ruff_python_ast as ast;
    use ruff_text_size::TextRange;

    fn key(n: u32) -> ExpressionNodeKey {
        let name = ast::Identifier::new("name", TextRange::default());
        name.node_index.set(n.into());
        (&name).into()
    }

    #[test]
    fn compact_key_and_value_limits() {
        for k in [0, 1, 255, 256, (1 << 14) - 1, 1 << 14, (1 << 30) + 3] {
            for n in [0, (1 << 22) - 1, 1 << 22, 1 << 28] {
                let t = Type::int_literal(n);
                let frozen = FrozenExpressions::from_sorted(vec![(key(k), t)]);
                assert_eq!(
                    matches!(frozen.0, Entries::Packed(_)),
                    k < 1 << 14 && n < 1 << 22
                );
                assert_eq!(frozen.get(key(k)), Some(t));
                assert_eq!(frozen.get(key(k + 1)), None);
                assert!(frozen.iter().eq([(key(k), t)]));
            }
        }
    }

    #[test]
    fn id_bits_survive_freezing() {
        // Synthetic handles are only compared here, never used for a lookup.
        for bits in [1, u64::from(LIMIT - 1), u64::from(LIMIT), (1u64 << 32) + 1] {
            let ty = Type::FunctionLiteral(FunctionType::from_id(Id::from_bits(bits)));
            assert_eq!(encode(ty).is_some(), bits < u64::from(LIMIT));
            let entries = vec![
                (key(0), Type::Never),
                (key(2), ty),
                (key(4), Type::unknown()),
            ];
            let frozen = FrozenExpressions::from_sorted(entries.clone());
            assert_eq!(frozen.get(key(2)), Some(ty));
            assert_eq!(frozen.get(key(3)), None);
            assert!(frozen.iter().eq(entries));
        }
    }

    #[test]
    fn sparse_overflow_preserves_key_order() {
        let entries: Vec<_> = (0..32)
            .map(|n| {
                (
                    key(n * 2),
                    match n {
                        0 | 31 => Type::int_literal(i64::MAX),
                        15 => Type::int_literal(-1),
                        _ => Type::object(),
                    },
                )
            })
            .collect();
        let frozen = FrozenExpressions::from_sorted(entries.clone());
        let Entries::Extended(data) = &frozen.0 else {
            panic!("missing overflow")
        };
        assert!(
            matches!(data.as_ref(), ExtendedEntries::Compact {overflow,..} if overflow.len() == 3)
        );
        for &(k, t) in &entries {
            assert_eq!(frozen.get(k), Some(t));
        }
        assert!(frozen.iter().eq(entries));
    }

    #[test]
    fn changing_literal_flags_and_overflow() {
        let entries = [
            (key(0), Type::bool_literal(false)),
            (key(1), Type::int_literal(42)),
            (key(2), Type::int_literal(i64::from(LIMIT - 1))),
            (key(3), Type::int_literal(i64::from(LIMIT))),
            (key(4), Type::int_literal(i64::MAX)),
            (key(5), Type::int_literal(i64::MIN)),
            (
                key(6),
                Type::LiteralValue(LiteralValueType::new(42i64, false)),
            ),
        ];
        for n in 0..=entries.len() {
            let mut map = FrozenExpressions::from_sorted(entries[..n].to_vec());
            assert!(map.iter().eq(entries[..n].iter().copied()));
            for &(key, ty) in &entries[..n] {
                assert_eq!(map.get(key), Some(ty));
            }
            map.map_values(|_, _| Type::Never);
            assert_eq!(
                map,
                FrozenExpressions::from_sorted(
                    entries[..n]
                        .iter()
                        .map(|&(key, _)| (key, Type::Never))
                        .collect()
                )
            );
        }
    }
}

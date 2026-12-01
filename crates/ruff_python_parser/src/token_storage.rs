use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use ruff_python_ast::token::{Token, TokenFlags, TokenKind, Tokens};
use ruff_text_size::{Ranged, TextRange, TextSize};

/// Most users of the parser read tokens immediately. A type checker also caches
/// many dependency ASTs whose tokens may never be read.
#[derive(Clone, get_size2::GetSize)]
pub(crate) enum TokenStorage {
    Eager(Tokens),
    Compact(Arc<CompactTokens>),
}

impl TokenStorage {
    pub(crate) fn get(&self) -> &Tokens {
        match self {
            Self::Eager(tokens) => tokens,
            Self::Compact(compact) => compact.get(),
        }
    }

    pub(crate) fn into_tokens(self) -> Tokens {
        match self {
            Self::Eager(tokens) => tokens,
            Self::Compact(compact) => compact.get().clone(),
        }
    }

    pub(crate) fn compact(&mut self) {
        if let Self::Eager(tokens) = self
            && size_of_val(&tokens[..]) > size_of::<CompactTokens>()
        {
            let packed = PackedTokens::encode(tokens);
            if size_of_val(&*packed.entries)
                + size_of_val(&*packed.exceptions)
                + size_of::<CompactTokens>()
                < size_of_val(&tokens[..])
            {
                *self = Self::Compact(Arc::new(CompactTokens {
                    packed: Mutex::new(Some(packed)),
                    decoded: OnceLock::new(),
                }));
            }
        }
    }
}

impl fmt::Debug for TokenStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

impl PartialEq for TokenStorage {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

#[derive(get_size2::GetSize)]
pub(crate) struct CompactTokens {
    packed: Mutex<Option<PackedTokens>>,
    decoded: OnceLock<Tokens>,
}

impl CompactTokens {
    fn get(&self) -> &Tokens {
        self.decoded.get_or_init(|| {
            // Only the first reader takes the lock. Release the packed data
            // when the normal token slice replaces it.
            self.packed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .expect("tokens are decoded only once")
                .decode()
        })
    }
}

#[derive(get_size2::GetSize)]
struct PackedTokens {
    /// Most tokens need only their kind, three bits for the gap after the
    /// previous token, and five bits for the length. Reserve 0xff as an
    /// escape for flagged tokens and ranges that don't fit.
    entries: Box<[(TokenKind, u8)]>,
    exceptions: Box<[Token]>,
}

impl PackedTokens {
    fn encode(tokens: &[Token]) -> Self {
        let mut previous_end = 0;
        let mut exceptions = Vec::new();
        let entries = tokens
            .iter()
            .map(|token| {
                let gap = token.start().to_u32().checked_sub(previous_end);
                previous_end = token.end().to_u32();
                let len = token.range().len().to_u32();
                let byte = if let Some(gap @ 0..=7) = gap
                    && len < 32
                    && token.flags().is_empty()
                {
                    u8::try_from((gap << 5) | len).expect("three-bit gap and five-bit length")
                } else {
                    u8::MAX
                };
                if byte == u8::MAX {
                    exceptions.push(*token);
                }
                (token.kind(), byte)
            })
            .collect();
        Self {
            entries,
            exceptions: exceptions.into_boxed_slice(),
        }
    }

    fn decode(self) -> Tokens {
        let mut previous_end = TextSize::default();
        let mut exceptions = self.exceptions.into_iter();
        let tokens = self
            .entries
            .into_iter()
            .map(|(kind, byte)| {
                let token = if byte == u8::MAX {
                    exceptions.next().expect("each escape stores one token")
                } else {
                    let start = previous_end + TextSize::new(u32::from(byte >> 5));
                    let len = TextSize::new(u32::from(byte & 31));
                    Token::new(kind, TextRange::at(start, len), TokenFlags::empty())
                };
                previous_end = token.end();
                token
            })
            .collect();
        Tokens::new(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_unchecked_source;
    use ruff_python_ast::PySourceType;

    #[test]
    fn range_boundaries_and_flags() {
        let mut tokens = Vec::new();
        let mut end = TextSize::default();
        for gap in [0, 1, 7, 8, 16, 1024] {
            for len in [0, 1, 30, 31, 32, 4096] {
                let range = TextRange::at(end + TextSize::new(gap), TextSize::new(len));
                end = range.end();
                tokens.push(Token::new(
                    TokenKind::Identifier,
                    range,
                    TokenFlags::empty(),
                ));
            }
        }
        tokens.push(Token::new(
            TokenKind::String,
            TextRange::at(end, TextSize::new(3)),
            TokenFlags::DOUBLE_QUOTES,
        ));
        tokens.push(Token::new(
            TokenKind::Dedent,
            TextRange::empty(TextSize::default()),
            TokenFlags::empty(),
        ));
        let decoded = PackedTokens::encode(&tokens).decode();
        assert_eq!(&*decoded, tokens.as_slice());
    }

    #[test]
    fn concurrent_readers_share_tokens() {
        let source = "def f(π):\n    if π:\n        return f'{π!r}'\n    # comment\n    return \"unterminated\n";
        let mut parsed = parse_unchecked_source(source, PySourceType::Python);
        let expected = parsed.tokens().clone();
        parsed.compact_tokens();
        let TokenStorage::Compact(storage) = &parsed.tokens else {
            panic!("expected a compact stream");
        };
        assert!(storage.decoded.get().is_none());
        let clone = parsed.clone();
        std::thread::scope(|scope| {
            let first = scope.spawn(|| parsed.tokens());
            assert_eq!(clone.tokens(), &expected);
            assert!(std::ptr::eq(first.join().unwrap(), clone.tokens()));
        });
    }
}

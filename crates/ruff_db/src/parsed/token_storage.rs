use std::sync::{Mutex, OnceLock};

use ruff_python_ast::token::{Token, TokenFlags, TokenKind, Tokens};
use ruff_text_size::{Ranged, TextRange, TextSize};

/// Indexed dependency modules may be cached without ever reading their tokens.
#[derive(Debug, get_size2::GetSize)]
pub(super) enum TokenStorage {
    Eager(Tokens),
    Compact(Box<CompactTokens>),
}

impl TokenStorage {
    pub(super) fn new(tokens: Tokens) -> Self {
        if let Some(packed) = PackedTokens::encode(&tokens) {
            Self::Compact(Box::new(CompactTokens {
                packed: Mutex::new(Some(packed)),
                decoded: OnceLock::new(),
            }))
        } else {
            Self::Eager(tokens)
        }
    }

    pub(super) fn get(&self) -> &Tokens {
        match self {
            Self::Eager(tokens) => tokens,
            Self::Compact(compact) => compact.get(),
        }
    }
}

#[derive(Debug, get_size2::GetSize)]
pub(super) struct CompactTokens {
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

#[derive(Debug, get_size2::GetSize)]
struct PackedTokens {
    /// Most tokens need only their kind, three bits for the gap after the
    /// previous token, and five bits for the length. Reserve 0xff as an
    /// escape for flagged tokens and ranges that don't fit.
    entries: Box<[(TokenKind, u8)]>,
    exceptions: Box<[Token]>,
}

impl PackedTokens {
    fn encode(tokens: &[Token]) -> Option<Self> {
        // Encoding and decoding briefly keep both representations alive.
        // Limit the extra space per module, even when many tokens near the
        // end of a large file need escapes. Require at least a 2:1 reduction.
        const MAX_PACKED_BYTES: usize = 1024 * 1024;
        let budget = (size_of_val(tokens) / 2).min(MAX_PACKED_BYTES);
        let fixed = size_of::<CompactTokens>() + tokens.len() * size_of::<(TokenKind, u8)>();
        let max_exceptions = budget.checked_sub(fixed)? / size_of::<Token>();

        let mut entries = Vec::with_capacity(tokens.len());
        // Reserve once so that growing the exception list can't overshoot the budget.
        let mut exceptions = Vec::with_capacity(max_exceptions);
        let mut previous_end = 0;
        for token in tokens {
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
                if exceptions.len() == max_exceptions {
                    return None;
                }
                exceptions.push(*token);
            }
            entries.push((token.kind(), byte));
        }
        Some(Self {
            entries: entries.into_boxed_slice(),
            exceptions: exceptions.into_boxed_slice(),
        })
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
    use ruff_python_ast::PySourceType;
    use ruff_python_parser::parse_unchecked_source;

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
        // Start with an overlapping range and leave enough room in the
        // budget to encode all of the escapes.
        tokens.extend(std::iter::repeat_n(
            Token::new(
                TokenKind::Dedent,
                TextRange::empty(TextSize::default()),
                TokenFlags::empty(),
            ),
            128,
        ));
        let decoded = PackedTokens::encode(&tokens).unwrap().decode();
        assert_eq!(&*decoded, tokens.as_slice());
    }

    #[test]
    fn escapes_at_the_end_of_the_stream() {
        let short = Token::new(
            TokenKind::Dedent,
            TextRange::empty(TextSize::default()),
            TokenFlags::empty(),
        );
        let escaped = Token::new(
            TokenKind::Comment,
            TextRange::up_to(TextSize::new(32)),
            TokenFlags::empty(),
        );
        let mut tokens = vec![short; 300];
        let fixed = size_of::<CompactTokens>() + tokens.len() * size_of::<(TokenKind, u8)>();
        let limit = (size_of_val(tokens.as_slice()) / 2 - fixed) / size_of::<Token>();
        let start = tokens.len() - limit;
        tokens[start..].fill(escaped);
        let packed = PackedTokens::encode(&tokens).unwrap();
        assert_eq!(&*packed.decode(), tokens.as_slice());

        tokens[start - 1] = escaped;
        let storage = TokenStorage::new(Tokens::new(tokens.clone()));
        assert!(matches!(storage, TokenStorage::Eager(_)));
        assert_eq!(&storage.get()[..], tokens.as_slice());
    }

    #[test]
    fn very_large_stream_stays_eager() {
        let token = Token::new(
            TokenKind::Newline,
            TextRange::empty(TextSize::default()),
            TokenFlags::empty(),
        );
        let storage = TokenStorage::new(Tokens::new(vec![token; 524_288]));
        assert!(matches!(storage, TokenStorage::Eager(_)));
    }

    #[test]
    fn concurrent_readers_share_tokens() {
        let source = "def f(π: float, x: int, y: str = '', z: bool = True) -> str:\n    if π:\n        return f'{π!r}'\n    # comment\n    return \"unterminated\n";
        let parsed = parse_unchecked_source(source, PySourceType::Python);
        let expected = parsed.tokens().clone();
        let storage = TokenStorage::new(parsed.into_parts().1);
        let TokenStorage::Compact(compact) = &storage else {
            panic!("expected a compact stream");
        };
        assert!(compact.decoded.get().is_none());
        std::thread::scope(|scope| {
            let first = scope.spawn(|| storage.get());
            assert_eq!(storage.get(), &expected);
            assert!(std::ptr::eq(first.join().unwrap(), storage.get()));
        });
    }
}

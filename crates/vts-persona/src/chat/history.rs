//! The conversation so far, and the part of it that fits the model's
//! context.

use crate::llm::Role;

/// One message of the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    /// [`Role::User`] or [`Role::Assistant`].
    pub role: Role,
    pub text: String,
}

/// Turns kept at most; older ones are forgotten.
pub const MAX_KEPT_TURNS: usize = 400;

/// The conversation, oldest first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct History {
    turns: Vec<Turn>,
}

/// A rough token count, on the high side so a budget holds: about four
/// ASCII characters per token, and one and a half tokens per Hangul, kana
/// or kanji character (tokenizers often split them), plus a few tokens of
/// message framing.
pub fn estimate_tokens(text: &str) -> usize {
    let ascii = text.bytes().filter(u8::is_ascii).count();
    let other = text.chars().filter(|c| !c.is_ascii()).count();
    4 + ascii.div_ceil(4) + (other * 3).div_ceil(2)
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    pub fn len(&self) -> usize {
        self.turns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    pub fn clear(&mut self) {
        self.turns.clear();
    }

    pub fn push(&mut self, role: Role, text: impl Into<String>) {
        self.turns.push(Turn { role, text: text.into() });
        if self.turns.len() > MAX_KEPT_TURNS {
            let excess = self.turns.len() - MAX_KEPT_TURNS;
            self.turns.drain(..excess);
        }
    }

    /// Removes the newest turn if it has `role` (a request that failed
    /// leaves its user turn behind).
    pub fn pop_if(&mut self, role: Role) -> Option<Turn> {
        if self.turns.last().is_some_and(|t| t.role == role) { self.turns.pop() } else { None }
    }

    /// The newest turns that fit in `budget` tokens, oldest first. The
    /// newest turn is always included, and the window starts with a user
    /// turn, so the model never sees a reply without what it answered.
    pub fn window(&self, budget: usize) -> &[Turn] {
        let mut used = 0;
        let mut start = self.turns.len();
        for (i, turn) in self.turns.iter().enumerate().rev() {
            let cost = estimate_tokens(&turn.text);
            if start != self.turns.len() && used + cost > budget {
                break;
            }
            used += cost;
            start = i;
        }
        while start + 1 < self.turns.len() && self.turns[start].role != Role::User {
            start += 1;
        }
        &self.turns[start..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(n: usize) -> History {
        let mut h = History::new();
        for i in 0..n {
            h.push(if i % 2 == 0 { Role::User } else { Role::Assistant }, format!("message number {i:02}"));
        }
        h
    }

    #[test]
    fn estimates() {
        assert_eq!(estimate_tokens(""), 4);
        assert_eq!(estimate_tokens("abcdefgh"), 6);
        assert_eq!(estimate_tokens("안녕"), 7);
        assert!(estimate_tokens("こんにちは") > estimate_tokens("hello"));
    }

    #[test]
    fn window_keeps_the_newest_and_starts_with_the_viewer() {
        let h = history(10); // each turn costs 4 + 5 = 9
        assert_eq!(h.window(1000).len(), 10);
        let w = h.window(30); // three turns fit: 7, 8, 9; 7 is an assistant turn
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "message number 08");
        assert_eq!(w[0].role, Role::User);
        // The newest turn always comes, however small the budget.
        assert_eq!(h.window(0).len(), 1);
        assert!(History::new().window(100).is_empty());
    }

    #[test]
    fn forgets_beyond_the_cap_and_pops() {
        let mut h = history(MAX_KEPT_TURNS + 3);
        assert_eq!(h.len(), MAX_KEPT_TURNS);
        assert_eq!(h.turns()[0].text, "message number 03");
        h.push(Role::User, "failed");
        assert_eq!(h.pop_if(Role::Assistant), None);
        assert_eq!(h.pop_if(Role::User).unwrap().text, "failed");
    }
}

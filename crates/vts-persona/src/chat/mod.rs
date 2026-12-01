//! The language core of the chat runtime: the character's system prompt,
//! the conversation within a token budget, and the parser that turns a
//! streamed reply into expressions, pauses and speech for TTS.
//!
//! ```
//! use vts_persona::chat::{ChatOptions, ChatSession, ReplyEvent};
//! # let card = vts_persona::Card::from_json(include_str!("../../tests/data/card_ko.json")).unwrap();
//! let mut session = ChatSession::new(&card, ChatOptions::default());
//! let _request = session.user_turn("안녕!"); // send it with llm::Client::chat_stream
//! let mut parser = session.parser();
//! let mut events = parser.push("[smile] 어서 와! 오늘도 와 줬구나."); // each streamed delta
//! events.extend(parser.finish());
//! assert_eq!(events[0], ReplyEvent::Expression(vts_persona::Emotion::Smile));
//! session.assistant_turn(parser.raw_text());
//! ```

mod history;
mod parser;
mod prompt;

pub use self::history::{History, MAX_KEPT_TURNS, Turn, estimate_tokens};
pub use self::parser::{ChunkOptions, DEFAULT_PAUSE, MAX_PAUSE, ReplyEvent, ReplyParser, parse_reply, parse_tag};
pub use self::prompt::{PromptOptions, system_prompt};
use crate::card::{Card, Language};
use crate::llm::{ChatRequest, Message, Role, strip_think};

/// How a chat session runs.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatOptions {
    /// The language to speak; the card's default if `None`.
    pub language: Option<Language>,
    pub prompt: PromptOptions,
    /// Tokens the system prompt and the history may take together (the
    /// model's context minus the reply).
    pub context_budget: usize,
    pub max_reply_tokens: u32,
    pub temperature: f32,
    pub chunks: ChunkOptions,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            language: None,
            prompt: PromptOptions::default(),
            context_budget: 6000,
            max_reply_tokens: 300,
            temperature: 0.8,
            chunks: ChunkOptions::default(),
        }
    }
}

/// A conversation with one character.
#[derive(Debug, Clone)]
pub struct ChatSession {
    language: Language,
    system: String,
    history: History,
    options: ChatOptions,
}

impl ChatSession {
    pub fn new(card: &Card, options: ChatOptions) -> Self {
        let language = options.language.unwrap_or(card.default_language);
        let system = system_prompt(card, language, &options.prompt);
        Self { language, system, history: History::new(), options }
    }

    pub fn language(&self) -> Language {
        self.language
    }

    pub fn system_prompt(&self) -> &str {
        &self.system
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    pub fn history_mut(&mut self) -> &mut History {
        &mut self.history
    }

    /// Adds what the viewer said and returns the request for the reply.
    pub fn user_turn(&mut self, text: &str) -> ChatRequest {
        self.history.push(Role::User, text.trim());
        self.request()
    }

    /// The request for a reply to the conversation as it stands. Turns of
    /// the same role in a row (a history edited by the host) are joined, as
    /// the chat templates of Gemma and Mistral refuse them.
    pub fn request(&self) -> ChatRequest {
        let budget = self.options.context_budget.saturating_sub(estimate_tokens(&self.system));
        let mut messages = vec![Message::system(self.system.clone())];
        for turn in self.history.window(budget) {
            match messages.last_mut() {
                Some(last) if last.role == turn.role => {
                    if let Some(crate::llm::Part::Text(text)) = last.parts.last_mut() {
                        text.push('\n');
                        text.push_str(&turn.text);
                    }
                }
                _ => messages.push(Message { role: turn.role, parts: vec![crate::llm::Part::Text(turn.text.clone())] }),
            }
        }
        ChatRequest::new(messages).temperature(self.options.temperature).max_tokens(self.options.max_reply_tokens)
    }

    /// Records the character's reply as received (markers included, so the
    /// model keeps using them; thoughts dropped). A reply with nothing left
    /// (empty, or only thoughts) is not kept, and neither is the viewer
    /// turn it answered: the next request would otherwise hold two viewer
    /// turns in a row. Returns whether the reply was kept.
    pub fn assistant_turn(&mut self, raw: &str) -> bool {
        let text = strip_think(raw);
        let text = text.trim();
        if text.is_empty() {
            self.undo_user_turn();
            return false;
        }
        self.history.push(Role::Assistant, text);
        true
    }

    /// Takes back the last viewer turn, e.g. when its request failed.
    pub fn undo_user_turn(&mut self) {
        self.history.pop_if(Role::User);
    }

    /// A parser for the next reply.
    pub fn parser(&self) -> ReplyParser {
        ReplyParser::new(self.options.chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::tests::sample;

    #[test]
    fn requests_carry_the_system_prompt_and_history() {
        let card = sample();
        let mut s = ChatSession::new(&card, ChatOptions::default());
        assert_eq!(s.language(), Language::Korean);
        let r = s.user_turn(" 안녕! ");
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[0].role, Role::System);
        assert!(r.messages[0].text().starts_with("너는 버추얼 유튜버 루미다."));
        assert_eq!(r.messages[1].text(), "안녕!");
        assert_eq!((r.temperature, r.max_tokens), (Some(0.8), Some(300)));
        s.assistant_turn("<think>greet</think>[smile] 어서 와!");
        let r = s.user_turn("뭐 해?");
        let texts: Vec<String> = r.messages.iter().map(Message::text).collect();
        assert_eq!(&texts[1..], ["안녕!", "[smile] 어서 와!", "뭐 해?"]);
        s.undo_user_turn();
        assert_eq!(s.history().len(), 2);
    }

    #[test]
    fn an_empty_reply_takes_its_turn_back() {
        let card = sample();
        let mut s = ChatSession::new(&card, ChatOptions::default());
        s.user_turn("안녕!");
        assert!(!s.assistant_turn("<think>뭐라고 하지</think>  "));
        assert!(s.history().is_empty());
        let r = s.user_turn("왜 말이 없어?");
        let roles: Vec<Role> = r.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [Role::System, Role::User]);
        // A history the host filled in with two viewer turns in a row.
        s.history_mut().push(Role::User, "하나 더");
        let r = s.request();
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[1].text(), "왜 말이 없어?\n하나 더");
    }

    #[test]
    fn long_history_is_trimmed_to_the_budget() {
        let card = sample();
        let options =
            ChatOptions { language: Some(Language::Japanese), context_budget: 2500, ..ChatOptions::default() };
        let mut s = ChatSession::new(&card, options);
        assert!(s.system_prompt().starts_with("あなたは"));
        for i in 0..200 {
            s.history_mut().push(Role::User, format!("질문 {i}번이야, 길게 길게 말해 볼게."));
            s.history_mut().push(Role::Assistant, format!("[smile] 대답 {i}번이야!"));
        }
        let r = s.user_turn("마지막 질문");
        let total: usize = r.messages.iter().map(|m| estimate_tokens(&m.text())).sum();
        assert!(total <= 2500, "{total}");
        assert!(r.messages.len() > 4 && r.messages.len() < 200);
        assert_eq!(r.messages[1].role, Role::User);
        assert_eq!(r.messages.last().unwrap().text(), "마지막 질문");
    }
}

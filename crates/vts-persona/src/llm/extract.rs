//! Finding the JSON object in a model's text, for servers that ignore or
//! do not offer a JSON response format: the whole reply, a fenced code
//! block, or the first balanced `{...}`, after dropping `<think>` blocks;
//! trailing commas are forgiven.

use serde_json::Value;

/// The first JSON object in `text`, if any.
pub fn extract_json_object(text: &str) -> Option<Value> {
    let text = strip_think(text);
    let trimmed = text.trim();
    if let Some(v) = parse_object(trimmed) {
        return Some(v);
    }
    for block in fenced_blocks(trimmed) {
        if let Some(v) = parse_object(block.trim()) {
            return Some(v);
        }
    }
    // Every `{` that starts a balanced object, in order; a handful is
    // plenty (prose rarely holds braces).
    let mut tries = 0;
    for (start, _) in trimmed.match_indices('{') {
        if let Some(end) = balanced_end(&trimmed[start..]) {
            if let Some(v) = parse_object(&trimmed[start..start + end]) {
                return Some(v);
            }
            tries += 1;
            if tries >= 16 {
                break;
            }
        }
    }
    None
}

/// `text` without `<think>...</think>` blocks (reasoning models put their
/// thoughts there). An unclosed block runs to the end. A `</think>` with no
/// `<think>` before it ends thoughts that started before the text (a chat
/// template that opens the block itself, as Qwen3's and DeepSeek-R1's do).
pub fn strip_think(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = match (text.find("</think>"), text.find("<think>")) {
        (Some(end), open) if open.is_none_or(|o| o > end) => &text[end + "</think>".len()..],
        _ => text,
    };
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        match rest[start..].find("</think>") {
            Some(end) => rest = &rest[start + end + "</think>".len()..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

fn parse_object(s: &str) -> Option<Value> {
    if !s.starts_with('{') {
        return None;
    }
    match serde_json::from_str::<Value>(s) {
        Ok(v) if v.is_object() => Some(v),
        Ok(_) => None,
        Err(_) => serde_json::from_str::<Value>(&drop_trailing_commas(s)).ok().filter(Value::is_object),
    }
}

/// The insides of ```` ``` ```` fences, with any language tag removed.
fn fenced_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find("```") {
        let after = &rest[open + 3..];
        let body_start = after.find('\n').map_or(0, |i| i + 1);
        let body = &after[body_start..];
        match body.find("```") {
            Some(close) => {
                blocks.push(&body[..close]);
                rest = &body[close + 3..];
            }
            None => {
                blocks.push(body);
                break;
            }
        }
    }
    blocks
}

/// Byte length of the object `s` starts with, honouring strings and escapes.
fn balanced_end(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Removes commas that directly precede `}` or `]` outside strings.
fn drop_trailing_commas(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    for (i, &c) in chars.iter().enumerate() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
        } else if c == '"' {
            in_string = true;
        } else if c == ',' {
            let next = chars[i + 1..].iter().find(|c| !c.is_whitespace());
            if matches!(next, Some('}' | ']')) {
                continue;
            }
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plain_and_fenced() {
        assert_eq!(extract_json_object(r#" {"a": 1} "#), Some(json!({"a": 1})));
        let fenced = "Here you go:\n```json\n{\"a\": \"}\"}\n```\nEnjoy!";
        assert_eq!(extract_json_object(fenced), Some(json!({"a": "}"})));
        let unclosed = "```\n{\"a\": [1, 2]}";
        assert_eq!(extract_json_object(unclosed), Some(json!({"a": [1, 2]})));
    }

    #[test]
    fn embedded_in_prose() {
        let text =
            r#"Sure! The card is {"name": {"ko": "루나 {달}"}, "list": ["a\"b", "c"]} — hope it helps {not json}"#;
        assert_eq!(extract_json_object(text), Some(json!({"name": {"ko": "루나 {달}"}, "list": ["a\"b", "c"]})));
        assert_eq!(extract_json_object("{oops} then {\"b\": true}"), Some(json!({"b": true})));
        assert_eq!(extract_json_object("no json here"), None);
        assert_eq!(extract_json_object("[1, 2]"), None);
    }

    #[test]
    fn think_blocks_and_trailing_commas() {
        let text = "<think>maybe {\"wrong\": 1}</think>\n{\"right\": [1, 2,], \"s\": \"a,]\",}";
        assert_eq!(extract_json_object(text), Some(json!({"right": [1, 2], "s": "a,]"})));
        assert_eq!(strip_think("a<think>b</think>c<think>d"), "ac");
        // The template opened the block: only its end is in the reply.
        let prefilled = "the user wants {\"a\": 1}... no.\n</think>\n{\"b\": 2}";
        assert_eq!(strip_think(prefilled), "\n{\"b\": 2}");
        assert_eq!(extract_json_object(prefilled), Some(json!({"b": 2})));
    }
}

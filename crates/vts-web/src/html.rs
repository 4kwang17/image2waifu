//! Text for a page. Everything that is not written in this crate (a
//! character's name, a card's lines from the LLM, a path, an error) goes
//! through [`esc`] on its way into HTML, in text and in attribute values
//! alike; attribute values are always double-quoted.

/// `text` as HTML text or a double-quoted attribute's value.
pub fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// Which of the app's top-level places a page belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Characters,
    Setup,
}

/// A whole page: the top rail and `body` (HTML, already escaped where it
/// must be). `scripts`: the page's own scripts under `/static/`, after the
/// shared one.
pub fn page(title: &str, place: Place, body: &str, scripts: &[&str]) -> String {
    let current = |p: Place| if p == place { " aria-current=\"page\"" } else { "" };
    let scripts: String =
        scripts.iter().map(|name| format!("<script src=\"/static/{}\" defer></script>\n", esc(name))).collect();
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{title} · image2waifu</title>\n<link rel=\"icon\" href=\"data:,\">\n\
         <link rel=\"stylesheet\" href=\"/static/app.css\">\n\
         <script src=\"/static/app.js\" defer></script>\n{scripts}</head>\n<body>\n\
         <header class=\"rail\">\n<a class=\"rail-name\" href=\"/\">image2waifu</a>\n<nav>\n\
         <a href=\"/\"{characters}>Characters</a>\n<a href=\"/setup\"{setup}>Setup</a>\n</nav>\n</header>\n\
         {body}\n</body>\n</html>\n",
        title = esc(title),
        characters = current(Place::Characters),
        setup = current(Place::Setup),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_from_outside_cannot_become_markup() {
        assert_eq!(
            esc(r#"<img src=x onerror="a('b')">&"#),
            "&lt;img src=x onerror=&quot;a(&#39;b&#39;)&quot;&gt;&amp;"
        );
        assert_eq!(esc("루나 ルナ"), "루나 ルナ");
        let html = page("</title><script>x</script>", Place::Setup, "<main></main>", &["talk.js"]);
        assert!(!html.contains("<script>x"), "{html}");
        assert!(html.contains("<a href=\"/setup\" aria-current=\"page\">Setup</a>"));
        assert!(html.contains("<script src=\"/static/talk.js\" defer></script>"));
    }
}

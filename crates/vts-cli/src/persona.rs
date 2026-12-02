//! `vts persona`: draft a character card from a picture with any
//! OpenAI-compatible vision model, refine one part of it from feedback,
//! check it, print its system prompt, or chat with it in the terminal
//! (`docs/design/persona.md`).

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use vts_persona::chat::{ChatOptions, ChatSession, ReplyEvent, system_prompt};
use vts_persona::llm::{ApiKey, Client, Endpoint, Provider, StreamEvent, Timeouts, UreqTransport};
use vts_persona::{Card, DraftHints, DraftOptions, Language, PersonaError, Refine, prepare_image};

/// The LLM server, from flags or `VTS_LLM_*` variables.
#[derive(Args, Debug, Clone, Default)]
pub struct EndpointArgs {
    /// The server's API root, e.g. http://localhost:11434/v1 [env: VTS_LLM_BASE_URL]
    #[arg(long, global = true, value_name = "URL")]
    pub base_url: Option<String>,
    /// The model [env: VTS_LLM_MODEL]
    #[arg(long, global = true, value_name = "MODEL")]
    pub model: Option<String>,
    /// ollama, lmstudio, llamacpp, vllm, openrouter, openai or gemini: picks
    /// the base URL and the API key's usual variable
    #[arg(long, global = true, value_name = "ID")]
    pub provider: Option<String>,
    /// The environment variable holding the API key (the key itself is never
    /// passed on the command line) [default: the provider's, else VTS_LLM_API_KEY]
    #[arg(long, global = true, value_name = "VAR")]
    pub api_key_env: Option<String>,
}

#[derive(Args)]
pub struct PersonaArgs {
    #[command(flatten)]
    endpoint: EndpointArgs,
    #[command(subcommand)]
    command: PersonaCommand,
}

#[derive(Subcommand)]
enum PersonaCommand {
    /// Draft a card from a picture (a vision model reads it).
    Draft {
        /// The character's picture (PNG or JPEG).
        picture: PathBuf,
        /// The card to write (`.persona.json`).
        #[arg(short, long, value_name = "CARD")]
        out: PathBuf,
        /// The character's name, if you have one in mind.
        #[arg(long)]
        name: Option<String>,
        /// The vibe you want, in your own words.
        #[arg(long)]
        vibe: Option<String>,
        /// The character's usual language: ko or ja.
        #[arg(long, default_value = "ko", value_name = "LANG")]
        lang: String,
        /// Shrink the picture to this many pixels on its longer side.
        #[arg(long, default_value_t = vts_persona::DEFAULT_MAX_SIDE, value_name = "PX")]
        max_side: u32,
    },
    /// Regenerate one section, field or list line of a card from feedback;
    /// everything else stays as it is. A card a draft left invalid
    /// (`*.invalid.json`) can be refined too, one broken part at a time.
    Refine {
        card: PathBuf,
        /// What to regenerate, e.g. voice, voice.pitch, speech_ko.examples
        /// or speech_ja.examples[1].
        #[arg(long, value_name = "PATH")]
        field: String,
        /// What should change, in your own words.
        #[arg(long)]
        feedback: String,
        /// The picture, for changes to the appearance.
        #[arg(long)]
        picture: Option<PathBuf>,
        /// Where to write the result (default: the card itself).
        #[arg(short, long, value_name = "CARD")]
        out: Option<PathBuf>,
    },
    /// Check a card and print its voice description.
    Check { card: PathBuf },
    /// Print the system prompt a card makes.
    Prompt {
        card: PathBuf,
        /// ko or ja (default: the card's language).
        #[arg(long, value_name = "LANG")]
        lang: Option<String>,
    },
    /// Chat with the character in the terminal (/quit, /reset).
    Chat {
        card: PathBuf,
        /// ko or ja (default: the card's language).
        #[arg(long, value_name = "LANG")]
        lang: Option<String>,
    },
    /// List the server's models.
    Models,
}

pub fn run(args: PersonaArgs) -> Result<()> {
    let endpoint = &args.endpoint;
    match args.command {
        PersonaCommand::Draft { picture, out, name, vibe, lang, max_side } => {
            let client = client(endpoint, true)?;
            let hints = DraftHints { name, vibe, language: Some(language(&lang)?) };
            let card = draft_card(&client, &picture, &hints, max_side, &out)?;
            println!("{}", card.to_json()?);
            eprintln!("voice: {}", card.voice.instruction());
        }
        PersonaCommand::Refine { card, field, feedback, picture, out } => {
            let client = client(endpoint, true)?;
            // Unchecked: an unfinished card is refined a part at a time.
            let current = Card::load_unchecked(&card)?;
            let image = picture.map(|p| read_picture(&p, vts_persona::DEFAULT_MAX_SIDE)).transpose()?;
            let request = Refine { path: field.parse()?, feedback, image };
            let refined = vts_persona::refine(&client, &current, &request, &DraftOptions::default())?;
            let target = out.as_deref().unwrap_or(&card);
            let left = save_refined(&refined.card, target)?;
            println!("{field} before: {}", serde_json::to_string_pretty(&refined.before)?);
            println!("{field} after:  {}", serde_json::to_string_pretty(&refined.after)?);
            eprintln!("wrote {}", target.display());
            if !left.is_empty() {
                eprintln!("the card still breaks {} rule(s) elsewhere; fix them by hand or refine them:", left.len());
                for issue in &left {
                    eprintln!("  {issue}");
                }
            }
        }
        PersonaCommand::Check { card } => {
            let card = Card::load(&card)?;
            println!("valid: {} / {} ({})", card.name.ko, card.name.ja, card.name.romanized);
            println!("voice: {}", card.voice.instruction());
        }
        PersonaCommand::Prompt { card, lang } => {
            let card = load_for_use(&card)?;
            let lang = lang.as_deref().map(language).transpose()?.unwrap_or(card.default_language);
            println!("{}", system_prompt(&card, lang, &Default::default()));
        }
        PersonaCommand::Chat { card, lang } => {
            let client = client(endpoint, true)?;
            chat(&client, &load_for_use(&card)?, lang.as_deref())?;
        }
        PersonaCommand::Models => {
            for model in client(endpoint, false)?.list_models()? {
                println!("{model}");
            }
        }
    }
    Ok(())
}

/// Reads a card to use it (prompt, chat, voice), not to judge it: an
/// approved card keeps working when a later version adds a rule it breaks.
/// The rules it breaks are printed as warnings; `vts persona check` is the
/// strict reader.
pub fn load_for_use(path: &Path) -> Result<Card> {
    let card = Card::load_unchecked(path)?;
    let issues = card.issues();
    if !issues.is_empty() {
        eprintln!(
            "warning: {} breaks {} of the card's rules (vts persona check lists them):",
            path.display(),
            issues.len()
        );
        for issue in &issues {
            eprintln!("  {issue}");
        }
    }
    Ok(card)
}

pub fn language(code: &str) -> Result<Language> {
    Language::parse(code).with_context(|| format!("unknown language {code:?}: use ko or ja"))
}

/// The picture, flattened and shrunk for a vision model.
pub fn read_picture(path: &Path, max_side: u32) -> Result<vts_persona::llm::ImageInput> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    prepare_image(&bytes, max_side).with_context(|| format!("cannot use {} as a picture", path.display()))
}

/// Drafts a card from `picture` and saves it to `out`. A card that still
/// breaks rules after the repairs is written beside it as
/// `<out>.invalid.json` for a hand fix, and is an error.
pub fn draft_card(
    client: &Client<UreqTransport>,
    picture: &Path,
    hints: &DraftHints,
    max_side: u32,
    out: &Path,
) -> Result<Card> {
    let image = read_picture(picture, max_side)?;
    eprintln!("drafting with {} at {} ...", client.endpoint().model, client.endpoint().base_url);
    let started = Instant::now();
    match vts_persona::draft(client, &image, hints, &DraftOptions::default()) {
        Ok(draft) => {
            draft.card.save(out)?;
            eprintln!(
                "wrote {} in {:.0} s ({:?}, {} repair round(s))",
                out.display(),
                started.elapsed().as_secs_f32(),
                draft.mode,
                draft.repairs
            );
            for issue in &draft.fixed {
                eprintln!("  repaired {issue}");
            }
            Ok(draft.card)
        }
        Err(PersonaError::Invalid { value, issues, repairs }) => {
            let partial = out.with_extension("invalid.json");
            std::fs::write(&partial, serde_json::to_string_pretty(&value)?)
                .with_context(|| format!("cannot write {}", partial.display()))?;
            eprintln!("the card still breaks these rules after {repairs} repair round(s):");
            for issue in &issues {
                eprintln!("  {issue}");
            }
            bail!("wrote the card as far as it got to {}; fix it by hand or refine it", partial.display());
        }
        Err(e) => Err(e.into()),
    }
}

/// Writes a refined card: checked when it keeps every rule, else as it is
/// (an unfinished card that still breaks rules outside the refined part).
/// Returns the rules it still breaks.
pub fn save_refined(card: &Card, target: &Path) -> Result<Vec<vts_persona::Issue>> {
    let issues = card.issues();
    if issues.is_empty() {
        card.save(target)?;
    } else {
        card.save_unchecked(target)?;
    }
    Ok(issues)
}

/// A client for the endpoint the flags or `VTS_LLM_*` name, in that order
/// of precedence: `--base-url`, `--provider`, then `VTS_LLM_BASE_URL`.
/// `needs_model`: the command sends chat requests (listing models needs
/// none).
pub fn client(args: &EndpointArgs, needs_model: bool) -> Result<Client<UreqTransport>> {
    let endpoint = endpoint(args, needs_model)?;
    // A local model reading a picture on a CPU is slow.
    let timeouts =
        Timeouts { request: Duration::from_secs(1200), stream_idle: Duration::from_secs(300), ..Timeouts::default() };
    Ok(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
}

/// The server, the model and the key the flags and `VTS_LLM_*` name.
pub fn endpoint(args: &EndpointArgs, needs_model: bool) -> Result<Endpoint> {
    let provider = match &args.provider {
        Some(id) => Some(Provider::from_id(id).with_context(|| format!("unknown provider {id:?}"))?),
        None => None,
    };
    let base_url = base_url(args, provider, std::env::var("VTS_LLM_BASE_URL").ok())
        .context("name the LLM server: --base-url, --provider or VTS_LLM_BASE_URL")?;
    let model = args.model.clone().or_else(|| std::env::var("VTS_LLM_MODEL").ok()).unwrap_or_default();
    if model.is_empty() && needs_model {
        bail!("name the model: --model or VTS_LLM_MODEL (`vts persona models` lists what the server has)");
    }
    let key_env = args
        .api_key_env
        .clone()
        .or_else(|| provider.and_then(Provider::api_key_env).map(str::to_owned))
        .unwrap_or_else(|| "VTS_LLM_API_KEY".to_owned());
    let key = ApiKey::from_env(&key_env);
    if key.is_none() && args.api_key_env.is_some() {
        bail!("the environment variable {key_env} is not set");
    }
    Ok(Endpoint::new(base_url, model).with_api_key(key))
}

/// The server's base URL. A flag beats a variable: `--provider` must not be
/// overridden by a `VTS_LLM_BASE_URL` left in the environment.
fn base_url(args: &EndpointArgs, provider: Option<Provider>, variable: Option<String>) -> Option<String> {
    args.base_url
        .clone()
        .or_else(|| provider.map(|p| p.default_base_url().to_owned()))
        .or_else(|| variable.filter(|v| !v.is_empty()))
}

fn chat(client: &Client<UreqTransport>, card: &Card, lang: Option<&str>) -> Result<()> {
    let options = ChatOptions { language: lang.map(language).transpose()?, ..ChatOptions::default() };
    let mut session = ChatSession::new(card, options);
    let name = card.display_name(session.language()).to_owned();
    eprintln!("chatting with {name} ({}); /quit to leave, /reset to start over", session.language());
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    loop {
        print!("you> ");
        out.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => return Ok(()),
            "/reset" => {
                session.history_mut().clear();
                continue;
            }
            _ => {}
        }
        let request = session.user_turn(line);
        let mut parser = session.parser();
        let stream = match client.chat_stream(&request) {
            Ok(stream) => stream,
            Err(e) => {
                session.undo_user_turn();
                eprintln!("error: {e}");
                continue;
            }
        };
        let show = |events: Vec<ReplyEvent>| {
            for event in events {
                match event {
                    ReplyEvent::Expression(e) => println!("  [face: {e}]"),
                    ReplyEvent::Pause(s) => println!("  [pause {s:.1} s]"),
                    ReplyEvent::Speech(t) => println!("{name}> {t}"),
                    ReplyEvent::UnknownTag(t) => println!("  [ignored tag: {t}]"),
                }
            }
        };
        let mut failed = false;
        for event in stream {
            match event {
                Ok(StreamEvent::Delta(t)) => show(parser.push(&t)),
                Ok(_) => {}
                Err(e) => {
                    eprintln!("error: {e}");
                    failed = true;
                    break;
                }
            }
        }
        show(parser.finish());
        // Nothing to keep (an empty or thoughts-only reply, or a failure
        // before any text): the viewer turn is taken back too.
        if !session.assistant_turn(parser.raw_text()) && !failed {
            eprintln!("(no reply; say it again)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_are_ko_or_ja() {
        assert_eq!(language("ko").unwrap(), Language::Korean);
        assert_eq!(language("ja").unwrap(), Language::Japanese);
        assert!(language("fr").unwrap_err().to_string().contains("use ko or ja"));
    }

    #[test]
    fn the_endpoint_comes_from_the_flags_or_the_provider() {
        let args =
            EndpointArgs { provider: Some("ollama".into()), model: Some("qwen2.5vl:7b".into()), ..Default::default() };
        let ollama = client(&args, true).unwrap();
        assert_eq!(ollama.endpoint().model, "qwen2.5vl:7b");
        assert!(ollama.endpoint().base_url.contains("11434"), "{}", ollama.endpoint().base_url);
        let unknown = EndpointArgs { provider: Some("nope".into()), ..Default::default() };
        assert!(client_error(&unknown).contains("unknown provider"));
        let no_model = EndpointArgs { base_url: Some("http://127.0.0.1:1/v1".into()), ..Default::default() };
        if std::env::var_os("VTS_LLM_MODEL").is_none() {
            assert!(client_error(&no_model).contains("name the model"));
            assert!(client(&no_model, false).is_ok(), "listing models needs no model");
        }
        let missing_key = EndpointArgs {
            api_key_env: Some("VTS_CLI_TEST_SURELY_UNSET_KEY".into()),
            model: Some("m".into()),
            ..no_model.clone()
        };
        assert!(client_error(&missing_key).contains("VTS_CLI_TEST_SURELY_UNSET_KEY is not set"));
    }

    #[test]
    fn flags_beat_the_base_url_variable() {
        let from_env = Some("http://elsewhere:9/v1".to_owned());
        let ollama = Some(Provider::Ollama);
        let none = EndpointArgs::default();
        assert_eq!(base_url(&none, ollama, from_env.clone()).as_deref(), Some("http://localhost:11434/v1"));
        let flag = EndpointArgs { base_url: Some("http://here:1/v1".into()), ..Default::default() };
        assert_eq!(base_url(&flag, ollama, from_env.clone()).as_deref(), Some("http://here:1/v1"));
        assert_eq!(base_url(&none, None, from_env).as_deref(), Some("http://elsewhere:9/v1"));
        assert_eq!(base_url(&none, None, Some(String::new())), None);
    }

    #[test]
    fn a_card_that_breaks_a_later_rule_still_reads_for_use() {
        let dir = std::env::temp_dir().join(format!("vts-cli-persona-use-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut card = Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap();
        // Saved before the endings rule existed: an ending with its punctuation.
        card.speech_ko.endings[0] = "야!".into();
        let path = dir.join("old.persona.json");
        card.save_unchecked(&path).unwrap();
        assert!(Card::load(&path).is_err(), "the strict reader judges it");
        assert_eq!(load_for_use(&path).unwrap(), card, "using it is not judging it");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn refined_cards_are_written_whether_or_not_they_are_finished() {
        let dir = std::env::temp_dir().join(format!("vts-cli-persona-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let card = Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap();
        let path = dir.join("card.persona.json");
        assert!(save_refined(&card, &path).unwrap().is_empty());
        assert_eq!(Card::load(&path).unwrap(), card);
        let mut unfinished = card.clone();
        unfinished.name.ko = "Lumi".into();
        let left = save_refined(&unfinished, &path).unwrap();
        assert_eq!(left[0].path, "name.ko");
        assert_eq!(Card::load_unchecked(&path).unwrap(), unfinished);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn client_error(args: &EndpointArgs) -> String {
        match client(args, true) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        }
    }
}

//! The persona stage by hand: draft a card from a picture, refine one part
//! of it, print its system prompt, or chat with it in the terminal.
//!
//! ```sh
//! export VTS_LLM_BASE_URL=http://localhost:11434/v1 VTS_LLM_MODEL=qwen2.5vl:7b
//! cargo run -p vts-persona --example persona -- draft --image girl.png --out girl.persona.json
//! cargo run -p vts-persona --example persona -- refine --card girl.persona.json \
//!     --field speech_ko.examples --feedback "더 장난스럽게"
//! cargo run -p vts-persona --example persona -- chat --card girl.persona.json
//! ```
//!
//! Cloud servers: `--provider openrouter` (or openai, gemini) picks the base
//! URL and reads the key from the provider's usual variable
//! (`OPENROUTER_API_KEY`, ...); `--api-key-env NAME` names another one.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use vts_persona::chat::{ChatOptions, ChatSession, ReplyEvent, system_prompt};
use vts_persona::llm::{ApiKey, Client, Endpoint, Provider, StreamEvent, Timeouts, UreqTransport};
use vts_persona::{Card, DraftHints, DraftOptions, Language, PersonaError, Refine, prepare_image};

#[derive(Parser)]
#[command(about = "Draft, refine and chat with a vtuber-studio character card")]
struct Args {
    /// The server's API root, e.g. http://localhost:11434/v1 [env: VTS_LLM_BASE_URL]
    #[arg(long, global = true)]
    base_url: Option<String>,
    /// The model [env: VTS_LLM_MODEL]
    #[arg(long, global = true)]
    model: Option<String>,
    /// ollama, lmstudio, llamacpp, vllm, openrouter, openai or gemini
    #[arg(long, global = true)]
    provider: Option<String>,
    /// The environment variable holding the API key (the key itself is never
    /// passed on the command line)
    #[arg(long, global = true)]
    api_key_env: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Draft a card from a picture.
    Draft {
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// The character's name, if you have one in mind
        #[arg(long)]
        name: Option<String>,
        /// The vibe you want, in your own words
        #[arg(long)]
        vibe: Option<String>,
        /// The character's usual language: ko or ja
        #[arg(long, default_value = "ko")]
        lang: String,
        /// Shrink the picture to this many pixels on its longer side
        #[arg(long, default_value_t = vts_persona::DEFAULT_MAX_SIDE)]
        max_side: u32,
    },
    /// Regenerate one section, field or list line of a card from feedback.
    Refine {
        #[arg(long)]
        card: PathBuf,
        /// e.g. voice, speech_ko.examples or speech_ja.examples[1]
        #[arg(long)]
        field: String,
        #[arg(long)]
        feedback: String,
        /// The picture, for appearance changes
        #[arg(long)]
        image: Option<PathBuf>,
        /// Where to write the result (the card itself by default)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Chat with the character in the terminal.
    Chat {
        #[arg(long)]
        card: PathBuf,
        /// ko or ja; the card's default language otherwise
        #[arg(long)]
        lang: Option<String>,
    },
    /// Print the system prompt a card makes.
    Prompt {
        #[arg(long)]
        card: PathBuf,
        #[arg(long)]
        lang: Option<String>,
    },
    /// Check a card and print its voice instruction.
    Validate {
        #[arg(long)]
        card: PathBuf,
    },
    /// List the server's models.
    Models,
}

fn main() -> Result<()> {
    let args = Args::parse();
    match &args.command {
        Command::Draft { image, out, name, vibe, lang, max_side } => {
            let client = client(&args)?;
            let bytes = std::fs::read(image).with_context(|| format!("cannot read {}", image.display()))?;
            let picture = prepare_image(&bytes, *max_side)?;
            let hints = DraftHints { name: name.clone(), vibe: vibe.clone(), language: Some(language(lang)?) };
            eprintln!("drafting with {} at {} ...", client.endpoint().model, client.endpoint().base_url);
            let started = std::time::Instant::now();
            match vts_persona::draft(&client, &picture, &hints, &DraftOptions::default()) {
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
                    println!("{}", draft.card.to_json()?);
                    eprintln!("voice instruction: {}", draft.card.voice.instruction());
                }
                Err(PersonaError::Invalid { value, issues, repairs }) => {
                    let partial = out.with_extension("invalid.json");
                    std::fs::write(&partial, serde_json::to_string_pretty(&value)?)?;
                    eprintln!("the card still breaks these rules after {repairs} repair round(s):");
                    for issue in &issues {
                        eprintln!("  {issue}");
                    }
                    bail!("wrote the card as far as it got to {}; fix it by hand or refine it", partial.display());
                }
                Err(e) => return Err(e.into()),
            }
        }
        Command::Refine { card, field, feedback, image, out } => {
            let client = client(&args)?;
            // Unchecked: a draft left in *.invalid.json is refined a part at a time.
            let current = Card::load_unchecked(card)?;
            let image = match image {
                Some(path) => Some(prepare_image(&std::fs::read(path)?, vts_persona::DEFAULT_MAX_SIDE)?),
                None => None,
            };
            let request = Refine { path: field.parse()?, feedback: feedback.clone(), image };
            let refined = vts_persona::refine(&client, &current, &request, &DraftOptions::default())?;
            let target = out.as_deref().unwrap_or(card);
            let left = refined.card.issues();
            if left.is_empty() {
                refined.card.save(target)?;
            } else {
                refined.card.save_unchecked(target)?;
            }
            println!("{field} before: {}", serde_json::to_string_pretty(&refined.before)?);
            println!("{field} after:  {}", serde_json::to_string_pretty(&refined.after)?);
            eprintln!("wrote {}", target.display());
            for issue in &left {
                eprintln!("  still broken: {issue}");
            }
        }
        Command::Chat { card, lang } => {
            let client = client(&args)?;
            chat(&client, &Card::load(card)?, lang.as_deref())?;
        }
        Command::Prompt { card, lang } => {
            let card = Card::load(card)?;
            let lang = lang.as_deref().map(language).transpose()?.unwrap_or(card.default_language);
            println!("{}", system_prompt(&card, lang, &Default::default()));
        }
        Command::Validate { card } => {
            let card = Card::load(card)?;
            println!("valid: {} ({})", card.name.ko, card.name.romanized);
            println!("voice instruction: {}", card.voice.instruction());
        }
        Command::Models => {
            for model in client(&args)?.list_models()? {
                println!("{model}");
            }
        }
    }
    Ok(())
}

fn language(code: &str) -> Result<Language> {
    Language::parse(code).with_context(|| format!("unknown language {code:?}: use ko or ja"))
}

fn client(args: &Args) -> Result<Client<UreqTransport>> {
    let provider = match &args.provider {
        Some(id) => Some(Provider::from_id(id).with_context(|| format!("unknown provider {id:?}"))?),
        None => None,
    };
    // Flags first: --provider beats a VTS_LLM_BASE_URL left in the environment.
    let base_url = args
        .base_url
        .clone()
        .or_else(|| provider.map(|p| p.default_base_url().to_owned()))
        .or_else(|| std::env::var("VTS_LLM_BASE_URL").ok().filter(|v| !v.is_empty()))
        .context("set --base-url, --provider or VTS_LLM_BASE_URL")?;
    let model = args.model.clone().or_else(|| std::env::var("VTS_LLM_MODEL").ok()).unwrap_or_default();
    if model.is_empty() && !matches!(args.command, Command::Models) {
        bail!("set --model or VTS_LLM_MODEL (`models` lists what the server has)");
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
    let endpoint = Endpoint::new(base_url, model).with_api_key(key);
    let timeouts =
        Timeouts { request: Duration::from_secs(1200), stream_idle: Duration::from_secs(300), ..Timeouts::default() };
    Ok(Client::with_transport(endpoint, UreqTransport::new(timeouts)))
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

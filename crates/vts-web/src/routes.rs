//! Which request does what. Reading is `GET`; everything that changes
//! something is a `POST` from one of the app's own pages (the guard checks
//! where it comes from), answered with a redirect to the page that shows
//! the result. A character is named by its id, never by a path.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use vts_persona::llm::ApiKey;
use vts_persona::{DraftHints, Language};
use vts_project::{ProjectDir, Stage, Status};

use crate::app::{App, Unfinished};
use crate::guard::Guard;
use crate::http::{Form, Handler, Method, Request, Response, part};
use crate::stages::{self, Drafted, VoiceRequest};
use crate::talk::TalkSetup;
use crate::{card_form, detect, local, pages, settings};

/// The handler a server runs with.
pub fn handler(app: Arc<App>) -> Handler {
    Arc::new(move |request| handle(&app, &request))
}

/// Answers `request`: refused unless it comes from the app's own pages,
/// and sent with the headers that keep the pages to themselves.
pub fn handle(app: &Arc<App>, request: &Request) -> Response {
    if let Err(refused) = app.guard.check(request) {
        return Guard::seal(refused, false);
    }
    let player = request.segments().first() == Some(&"player");
    Guard::seal(route(app, request), player)
}

fn not_found() -> Response {
    let mut response = Response::html(pages::problem("Not found", "There is no such page."));
    response.status = 404;
    response
}

fn bad(message: &str) -> Response {
    let mut response = Response::html(pages::problem("That did not work", message));
    response.status = 400;
    response
}

fn json_error(status: u16, message: &str) -> Response {
    let mut response = Response::json(&json!({"error": message}));
    response.status = status;
    response
}

fn route(app: &Arc<App>, request: &Request) -> Response {
    let segments = request.segments();
    let get = matches!(request.method, Method::Get | Method::Head);
    let post = request.method == Method::Post;
    match segments.as_slice() {
        [] if get => Response::html(pages::home(app, None)),
        ["characters"] if post => create(app, request),
        ["setup"] if get => Response::html(pages::setup(app, request.query("saved"), None)),
        ["setup", what] if post => setup(app, request, what),
        ["job"] if get => job(app),
        ["local"] if get => {
            let status = app.local.status();
            Response::json(&json!({"state": status.word(), "text": pages::local_line(&status)}))
        }
        ["job", "stop"] if post => {
            app.jobs.stop();
            Response::see(local(request.form().text("back")))
        }
        ["static", name] if get => asset(name),
        ["player", rest @ ..] if get => player_file(app, rest),
        ["c", id, rest @ ..] => match app.library().find(id) {
            Some(root) => character(app, request, id, &root, rest),
            None => not_found(),
        },
        _ => not_found(),
    }
}

/// `path` if it is a path on this site, else the home page.
fn local(path: &str) -> &str {
    let safe = path.starts_with('/')
        && !path.starts_with("//")
        && !path.contains(['\\', '\r', '\n'])
        && !path.chars().any(char::is_control);
    if safe { path } else { "/" }
}

fn job(app: &App) -> Response {
    let running = app.jobs.running().map(|r| {
        json!({"character": r.character, "label": r.label, "line": r.line, "seconds": r.seconds, "stopping": r.stopping})
    });
    Response::json(&json!({"running": running, "finished": app.jobs.finished()}))
}

fn asset(name: &str) -> Response {
    let (kind, body): (&str, &str) = match name {
        "app.css" => ("text/css; charset=utf-8", include_str!("../assets/app.css")),
        "app.js" => ("text/javascript; charset=utf-8", include_str!("../assets/app.js")),
        "rig.js" => ("text/javascript; charset=utf-8", include_str!("../assets/rig.js")),
        "talk.js" => ("text/javascript; charset=utf-8", include_str!("../assets/talk.js")),
        "mic.js" => ("text/javascript; charset=utf-8", include_str!("../assets/mic.js")),
        "voice.js" => ("text/javascript; charset=utf-8", include_str!("../assets/voice.js")),
        "setup.js" => ("text/javascript; charset=utf-8", include_str!("../assets/setup.js")),
        _ => return not_found(),
    };
    Response::new(200, kind, body)
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("wasm") => "application/wasm",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("wav") => "audio/wav",
        _ => "application/octet-stream",
    }
}

/// The file at `path`, or 404.
fn file(path: &Path) -> Response {
    match std::fs::read(path) {
        Ok(bytes) => Response::new(200, content_type(path), bytes),
        Err(_) => not_found(),
    }
}

/// A layer as a small picture of the part it holds: the canvas is the
/// whole character's, and an eye is a speck on it.
fn cel(path: &Path) -> Response {
    let Ok(layer) = image::open(path) else {
        return not_found();
    };
    let layer = layer.to_rgba8();
    let (mut left, mut top, mut right, mut bottom) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, pixel) in layer.enumerate_pixels() {
        if pixel[3] > 8 {
            (left, top, right, bottom) = (left.min(x), top.min(y), right.max(x), bottom.max(y));
        }
    }
    let part = if left > right {
        image::DynamicImage::ImageRgba8(layer)
    } else {
        let margin = ((right - left).max(bottom - top) / 12).max(4);
        let (x, y) = (left.saturating_sub(margin), top.saturating_sub(margin));
        let width = (right + margin + 1).min(layer.width()) - x;
        let height = (bottom + margin + 1).min(layer.height()) - y;
        image::DynamicImage::ImageRgba8(image::imageops::crop_imm(&layer, x, y, width, height).to_image())
    };
    let small = if part.width().max(part.height()) > 320 { part.thumbnail(320, 320) } else { part };
    let mut bytes = Vec::new();
    match small.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png) {
        Ok(()) => Response::new(200, "image/png", bytes),
        Err(_) => not_found(),
    }
}

/// A file of the player. The request's segments are never `..` or hold a
/// separator (`http`), so they only name files under the player's folder.
fn player_file(app: &App, rest: &[&str]) -> Response {
    let Some(dir) = &app.player else {
        return not_found();
    };
    if rest.is_empty() {
        return not_found();
    }
    let path = rest.iter().fold(dir.clone(), |path, segment| path.join(segment));
    if path.is_file() { file(&path) } else { not_found() }
}

/// Makes a character from the home page's form and takes its picture.
fn create(app: &App, request: &Request) -> Response {
    let Some(parts) = request.multipart() else {
        return bad("The form did not arrive whole. Try again.");
    };
    let name = part(&parts, "name").map(|p| p.text()).unwrap_or_default();
    let Some(picture) = part(&parts, "picture").filter(|p| !p.bytes.is_empty()) else {
        return home_problem(app, "Choose a picture for the character.");
    };
    // Checked before a folder is made for it.
    if image::load_from_memory(&picture.bytes).is_err() {
        return home_problem(app, "That file is not a picture the app reads. Use a PNG, JPEG or WebP.");
    }
    let library = app.library();
    let root = match library.create(&name) {
        Ok(root) => root,
        Err(error) => return home_problem(app, &format!("The character was not made: {error:#}.")),
    };
    let file_name = picture.file_name.as_deref().unwrap_or("picture");
    if let Err(error) = stages::set_picture(&root, file_name, &picture.bytes) {
        return home_problem(app, &format!("The character was made, but its picture was not taken: {error:#}."));
    }
    Response::see(&format!("/c/{}/picture", crate::library::id_of(&root)))
}

fn home_problem(app: &App, problem: &str) -> Response {
    let mut response = Response::html(pages::home(app, Some(problem)));
    response.status = 400;
    response
}

fn setup(app: &App, request: &Request, what: &str) -> Response {
    let form = request.form();
    let path = |name: &str| Some(form.text(name)).filter(|t| !t.is_empty()).map(PathBuf::from);
    let saved = match what {
        "look" => {
            app.readiness(true);
            return Response::see("/setup");
        }
        "layers" => {
            let dir = path("seethrough_dir");
            if let Some(dir) = &dir
                && let Err(why) = stages::SeeThrough::at(dir)
            {
                return setup_problem(app, &format!("Not saved: {why}."));
            }
            app.update_settings(|s| s.seethrough_dir = dir)
        }
        "models" => return models(app, &form),
        "hf-models" => return hf_models(form.text("q")),
        "local-start" | "local-stop" => {
            if what == "local-stop" {
                app.local.stop();
            } else if let Err(why) = app.start_local() {
                return setup_problem(app, &format!("The model was not started: {why}."));
            }
            // Back to the page that asked, which is one of the app's own.
            let back = form.text("back");
            let own = back.starts_with('/') && !back.starts_with("//") && !back.contains('\\');
            return Response::see(if own { back } else { "/setup#llm" });
        }
        "llm" if form.text("source") == "local" => {
            let (model, program) = (form.text("local_model"), form.text("llama_server"));
            if let Err(why) = local::Model::parse(model) {
                return setup_problem(app, &format!("Not saved: {why}."));
            }
            let mut asked = app.settings();
            asked.llm.llama_server = program.to_owned();
            if !program.is_empty()
                && let Err(why) = detect::llama_server(&asked)
            {
                return setup_problem(app, &format!("Not saved: {why}."));
            }
            let saved = app.update_settings(|s| {
                s.llm.source = "local".to_owned();
                s.llm.local_model = model.to_owned();
                s.llm.llama_server = program.to_owned();
            });
            // Without llama-server the page says how to get it.
            if saved.is_ok() {
                let _ = app.start_local();
            }
            saved
        }
        "llm" => {
            let (url, model) = (form.text("base_url"), form.text("model"));
            let (key, name) = (form.text("api_key"), form.text("api_key_env"));
            if !url.is_empty() && !(url.starts_with("http://") || url.starts_with("https://")) {
                return setup_problem(app, "Not saved: the server address starts with http:// or https://.");
            }
            if !settings::is_variable_name(name) {
                return setup_problem(
                    app,
                    "Not saved: the key's variable is a name such as OPENAI_API_KEY. Paste the key itself into \"API key\".",
                );
            }
            if !key.is_empty() && !settings::is_key(key) {
                return setup_problem(app, "Not saved: a key has no spaces and is one line.");
            }
            let current = app.settings();
            let forget = !form.text("forget").is_empty();
            let name = match name {
                "" if !key.is_empty() && !forget => settings::DEFAULT_KEY_ENV,
                // The app's own name means nothing without its key.
                settings::DEFAULT_KEY_ENV if forget => "",
                name => name,
            };
            let old = current.llm.api_key_env.trim();
            let kept = if forget {
                current.forget_key(old).and_then(|()| current.forget_key(name))
            } else if !key.is_empty() {
                current.save_key(name, key)
            } else if old != name && !old.is_empty() && !name.is_empty() {
                // The saved key follows its variable's new name.
                match current.saved_key(old) {
                    Some(key) => current.save_key(name, &key).and_then(|()| current.forget_key(old)),
                    None => Ok(()),
                }
            } else {
                Ok(())
            };
            if let Err(error) = kept {
                return setup_problem(app, &format!("Not saved: {error:#}."));
            }
            app.local.stop();
            app.update_settings(|s| {
                s.llm.source = "api".to_owned();
                // Another server: its models are not this one's.
                let moved = s.llm.base_url != url;
                s.llm.base_url = url.to_owned();
                s.llm.model = if moved && model == s.llm.model { String::new() } else { model.to_owned() };
                s.llm.api_key_env = name.to_owned();
            })
        }
        "voice" => {
            let (base, device) = (form.text("voice_base"), form.text("voice_device"));
            if !matches!(base, "0.6b" | "1.7b") || !matches!(device, "auto" | "cpu" | "gpu") {
                return setup_problem(app, "Not saved: choose one of the listed options.");
            }
            stages::unload_voice(&app.voice);
            app.update_settings(|s| {
                s.voice_base = base.to_owned();
                s.voice_device = device.to_owned();
            })
        }
        "characters" => {
            let Some(dir) = path("characters_dir") else {
                return setup_problem(app, "Not saved: write the folder to keep characters in.");
            };
            if !dir.is_absolute() {
                return setup_problem(app, "Not saved: write the whole path of the folder, from the top.");
            }
            app.update_settings(|s| s.characters_dir = Some(dir))
        }
        "open" => {
            let Some(dir) = path("folder") else {
                return setup_problem(app, "Write the folder of the character to open.");
            };
            if !ProjectDir::is_project(&dir) {
                return setup_problem(
                    app,
                    &format!("{} is not a character's folder (it has no project.json).", dir.display()),
                );
            }
            let dir = std::path::absolute(&dir).unwrap_or(dir);
            let id = crate::library::id_of(&dir);
            return match app.update_settings(|s| {
                if !s.other_characters.contains(&dir) {
                    s.other_characters.push(dir.clone());
                }
            }) {
                Ok(()) => Response::see(&format!("/c/{id}")),
                Err(error) => setup_problem(app, &format!("Not saved: {error:#}.")),
            };
        }
        _ => return not_found(),
    };
    match saved {
        Ok(()) => {
            app.readiness(true);
            Response::see(&format!("/setup?saved=Saved#{}", if what == "characters" { "characters" } else { what }))
        }
        Err(error) => setup_problem(app, &format!("Not saved: {error:#}.")),
    }
}

/// The models the server at the address being typed offers, for the model
/// field to complete from. The key is the one being typed; the saved one
/// goes only to the server it was saved for.
fn models(app: &App, form: &Form) -> Response {
    let url = form.text("base_url");
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return json_error(400, "the server address starts with http:// or https://");
    }
    let current = app.settings();
    let typed = Some(form.text("api_key")).filter(|key| settings::is_key(key)).map(ApiKey::new);
    let key = typed.or_else(|| (current.llm.base_url.trim() == url).then(|| detect::api_key(&current)).flatten());
    match stages::Llm::models_at(url, key) {
        Ok(models) => Response::json(&json!({"suggested": detect::suggested_model(&models), "models": models})),
        Err(error) => json_error(502, &format!("{error:#}")),
    }
}

/// GGUF models on Hugging Face whose names match `query`, the most
/// downloaded first, for the local model's field to complete from.
fn hf_models(query: &str) -> Response {
    if query.len() < 2 || query.len() > 96 {
        return Response::json(&json!({"models": []}));
    }
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(8))).build().into();
    let found = agent
        .get("https://huggingface.co/api/models")
        .query("search", query)
        .query("filter", "gguf")
        .query("sort", "downloads")
        .query("direction", "-1")
        .query("limit", "12")
        .call()
        .map_err(|e| e.to_string())
        .and_then(|mut answer| answer.body_mut().read_to_string().map_err(|e| e.to_string()))
        .and_then(|body| serde_json::from_str::<Vec<serde_json::Value>>(&body).map_err(|e| e.to_string()));
    match found {
        Ok(list) => {
            let models: Vec<serde_json::Value> = list
                .iter()
                .filter_map(|model| {
                    let id = model.get("id")?.as_str()?;
                    local::Model::parse(id).ok()?;
                    let reads = model.get("pipeline_tag").and_then(|t| t.as_str()) == Some("image-text-to-text");
                    Some(json!({"id": id, "reads": reads || detect::looks_like_vision(id)}))
                })
                .collect();
            Response::json(&json!({"models": models}))
        }
        Err(why) => json_error(502, &format!("Hugging Face did not answer: {why}")),
    }
}

fn setup_problem(app: &App, problem: &str) -> Response {
    let mut response = Response::html(pages::setup(app, None, Some(problem)));
    response.status = 400;
    response
}

/// Where a character's page goes next: its first step not approved, or
/// talking.
fn next_page(id: &str, project: &ProjectDir) -> String {
    match project.project().next_stage() {
        Some(stage) => format!("/c/{id}/{}", stage.name()),
        None => format!("/c/{id}/talk"),
    }
}

fn character(app: &Arc<App>, request: &Request, id: &str, root: &Path, rest: &[&str]) -> Response {
    let get = matches!(request.method, Method::Get | Method::Head);
    let post = request.method == Method::Post;
    let project = match stages::open(root) {
        Ok(project) => project,
        Err(error) => return bad(&format!("{error:#}")),
    };
    let stamped = request.query("stamped").and_then(|s| s.parse::<Stage>().ok());
    match rest {
        [] if get => Response::see(&next_page(id, &project)),
        ["talk"] if get => Response::html(pages::talk(app, id, &project, stamped)),
        // Opened by the talk page's script only: an address followed as a
        // link starts no conversation.
        ["talk", "events"] if get && request.header("sec-fetch-mode") != Some("navigate") => talk_events(app, id, root),
        ["talk", action] if post => talk_action(app, request, id, action),
        ["file", "picture"] if get => match project.picture_path() {
            Some(path) => file(&path),
            None => not_found(),
        },
        ["file", "preview.png"] if get => file(&project.layout().layer_preview()),
        ["file", "voice.wav"] if get => file(&project.layout().voice_clip()),
        ["file", "layer", name] if get && name.ends_with(".png") => file(&project.layout().layers_dir().join(name)),
        ["file", "cel", name] if get && name.ends_with(".png") => cel(&project.layout().layers_dir().join(name)),
        ["model.vts.json"] if get => file(&project.layout().model()),
        ["take", name] if get => {
            let index = name.strip_suffix(".wav").and_then(|n| n.parse::<usize>().ok());
            match index.and_then(|i| app.takes(id).get(i).cloned()) {
                Some(take) => Response::new(200, "audio/wav", take.wav.clone()),
                None => not_found(),
            }
        }
        ["picture"] if post => replace_picture(app, request, id, root),
        [stage, "approve"] if post => match stage.parse::<Stage>() {
            Ok(stage) => approve(app, id, root, stage),
            Err(_) => not_found(),
        },
        ["layers", "split"] if post => split(app, id, root),
        ["layers", "import"] if post => {
            let folder = PathBuf::from(request.form().text("folder"));
            let root = root.to_owned();
            start(app, id, Stage::Layers, "Import the layers", move |_, progress| {
                stages::import(&root, &folder, progress)
            })
        }
        ["rig", "run"] if post => start_rig(app, id, root),
        ["persona", "draft"] if post => draft(app, request, id, root, &project),
        ["persona", "save"] if post => save_card(app, request, id, root),
        ["persona", "refine"] if post => {
            let form = request.form();
            let (path, feedback) = (form.text("path").to_owned(), form.text("feedback").to_owned());
            if feedback.is_empty() {
                app.jobs.report(id, "Rewrite a part", false, "Write what to change first.");
                return Response::see(&format!("/c/{id}/persona"));
            }
            let root = root.to_owned();
            start(app, id, Stage::Persona, "Rewrite a part of the persona", move |app, progress| {
                let llm = app.llm_when_ready(progress)?;
                stages::refine(&root, &path, &feedback, &llm, progress)
            })
        }
        ["voice", "design"] if post => design(app, request, id, root),
        ["voice", "say"] if post => say(app, request, id, root),
        ["voice", "own"] if post => own_voice(app, request, id, root),
        [stage] if get => match stage.parse::<Stage>() {
            Ok(stage) => Response::html(pages::stage(app, id, &project, stage, stamped)),
            Err(_) => not_found(),
        },
        _ => not_found(),
    }
}

/// Starts a job for `stage` of the character and goes to the stage's
/// page, which shows it running (or why it did not start).
fn start(
    app: &Arc<App>,
    id: &str,
    stage: Stage,
    label: &str,
    work: impl FnOnce(&Arc<App>, &crate::jobs::Progress) -> anyhow::Result<String> + Send + 'static,
) -> Response {
    let shared = app.clone();
    if let Err(busy) = app.jobs.start(id, label, move |progress| work(&shared, progress)) {
        app.jobs.report(id, label, false, busy);
    }
    Response::see(&format!("/c/{id}/{}", stage.name()))
}

fn replace_picture(app: &App, request: &Request, id: &str, root: &Path) -> Response {
    let back = Response::see(&format!("/c/{id}/picture"));
    if app.jobs.running().is_some_and(|r| r.character == id) {
        app.jobs.report(id, "Replace the picture", false, "Wait for the running step to finish, or stop it.");
        return back;
    }
    let picture =
        request.multipart().and_then(|parts| part(&parts, "picture").cloned()).filter(|p| !p.bytes.is_empty());
    let Some(picture) = picture else {
        app.jobs.report(id, "Replace the picture", false, "Choose a picture first.");
        return back;
    };
    if let Err(error) = stages::set_picture(root, picture.file_name.as_deref().unwrap_or("picture"), &picture.bytes) {
        app.jobs.report(id, "Replace the picture", false, format!("{error:#}"));
    }
    back
}

/// Takes an uploaded recording as the character's voice.
fn own_voice(app: &Arc<App>, request: &Request, id: &str, root: &Path) -> Response {
    const LABEL: &str = "Use a recording as the voice";
    let back = Response::see(&format!("/c/{id}/voice"));
    let parts = request.multipart().unwrap_or_default();
    let field = |name: &str| part(&parts, name).map(|p| p.text()).unwrap_or_default();
    let Some(clip) = part(&parts, "clip").filter(|p| !p.bytes.is_empty()) else {
        app.jobs.report(id, LABEL, false, "Choose a recording first.");
        return back;
    };
    let samples = match stages::clip_samples(&clip.bytes, field("pcm_rate").parse().ok()) {
        Ok(samples) => samples,
        Err(error) => {
            app.jobs.report(id, LABEL, false, format!("{error:#}"));
            return back;
        }
    };
    let settings = app.settings();
    let voice = stages::OwnVoice {
        samples,
        text: field("text"),
        language: Language::parse(&field("language")),
        base: settings.voice_base(),
        device: settings.voice_device(),
    };
    let (root, character) = (root.to_owned(), id.to_owned());
    start(app, id, Stage::Voice, LABEL, move |app, progress| {
        // A conversation speaks with the voice this replaces.
        app.talks.end_all();
        let hear = |samples: &[f32], language: Language| {
            let samples = crate::talk::resample(samples, vts_voice::SAMPLE_RATE, vts_stt::SAMPLE_RATE);
            app.talks.hear(&samples, language, &app.settings().stt_model)
        };
        let message = stages::own_voice(&root, &voice, &app.voice, &hear, progress)?;
        app.clear_takes(&character);
        Ok(message)
    })
}

fn approve(app: &Arc<App>, id: &str, root: &Path, stage: Stage) -> Response {
    let approved = stages::open(root).and_then(|mut project| {
        project.approve(stage)?;
        Ok(project)
    });
    let project = match approved {
        Ok(project) => project,
        Err(error) => {
            app.jobs.report(id, &format!("Approve the {}", stage.label().to_lowercase()), false, format!("{error:#}"));
            return Response::see(&format!("/c/{id}/{}", stage.name()));
        }
    };
    // Approved layers are rigged at once: it takes no choice and under a
    // minute.
    if stage == Stage::Layers
        && project.project().status(Stage::Rig) != Status::Approved
        && app.jobs.running().is_none()
    {
        let _ = start_rig(app, id, root);
        return Response::see(&format!("/c/{id}/rig?stamped=layers"));
    }
    Response::see(&format!("{}?stamped={}", next_page(id, &project), stage.name()))
}

fn start_rig(app: &Arc<App>, id: &str, root: &Path) -> Response {
    let root = root.to_owned();
    start(app, id, Stage::Rig, "Rig the layers", move |_, progress| stages::rig(&root, progress))
}

fn split(app: &Arc<App>, id: &str, root: &Path) -> Response {
    let seethrough = match &app.readiness(true).seethrough {
        Ok(found) => found.clone(),
        Err(why) => {
            app.jobs.report(id, "Split into layers", false, format!("See-through is not set up: {why}"));
            return Response::see(&format!("/c/{id}/layers"));
        }
    };
    let root = root.to_owned();
    start(app, id, Stage::Layers, "Split the picture into layers", move |app, progress| {
        // The split needs the graphics card's memory to itself.
        app.talks.end_all();
        stages::unload_voice(&app.voice);
        app.talks.unload_ears();
        app.local.stop();
        stages::split(&root, &seethrough, progress)
    })
}

fn draft(app: &Arc<App>, request: &Request, id: &str, root: &Path, project: &ProjectDir) -> Response {
    let form = request.form();
    let text = Some(form.text("vibe").to_owned()).filter(|t| !t.is_empty());
    let hints = DraftHints {
        name: Some(form.text("name").to_owned()).filter(|n| !n.is_empty()),
        vibe: None,
        language: Language::parse(form.text("language")),
    };
    // On a card already drafted the text is feedback on it, which the
    // draft reads from the project; on a first draft it is the hint.
    let drafted = project.project().status(Stage::Persona) != Status::Pending;
    let hints = match text {
        Some(text) if drafted => {
            if let Err(error) = stages::open(root).and_then(|mut p| Ok(p.feedback(Stage::Persona, &text)?)) {
                app.jobs.report(id, "Draft the persona", false, format!("{error:#}"));
                return Response::see(&format!("/c/{id}/persona"));
            }
            hints
        }
        vibe => DraftHints { vibe, ..hints },
    };
    let (root, character) = (root.to_owned(), id.to_owned());
    start(app, id, Stage::Persona, "Draft the persona", move |app, progress| {
        let llm = app.llm_when_ready(progress)?;
        match stages::draft(&root, hints, &llm, progress)? {
            Drafted::Saved(message) => {
                app.set_draft(&character, None);
                Ok(message)
            }
            Drafted::Unfinished { value, issues } => {
                let count = issues.len();
                app.set_draft(&character, Some(Unfinished { value, issues }));
                Ok(format!(
                    "The model's card breaks {count} of the card's rules: fix the marked fields and save it, or draft again"
                ))
            }
        }
    })
}

fn save_card(app: &Arc<App>, request: &Request, id: &str, root: &Path) -> Response {
    let form = request.form();
    let value = card_form::value(&form);
    let back = Response::see(&format!("/c/{id}/persona"));
    match stages::save_card(root, &value) {
        Ok(Ok(())) => {
            app.set_draft(id, None);
            if form.text("then") == "approve" {
                return approve(app, id, root, Stage::Persona);
            }
            app.jobs.report(id, "Save the card", true, "Saved. Approve the persona when it reads right.");
            back
        }
        Ok(Err(issues)) => {
            // Kept as the user wrote it, to finish.
            let count = issues.len();
            app.set_draft(id, Some(Unfinished { value, issues }));
            app.jobs.report(
                id,
                "Save the card",
                false,
                format!("The card breaks {count} of its rules; they are marked below."),
            );
            back
        }
        Err(error) => {
            app.jobs.report(id, "Save the card", false, format!("{error:#}"));
            back
        }
    }
}

fn design(app: &Arc<App>, request: &Request, id: &str, root: &Path) -> Response {
    let form = request.form();
    let settings = app.settings();
    let feedback = form.text("feedback");
    if !feedback.is_empty()
        && let Err(error) = stages::open(root).and_then(|mut p| Ok(p.feedback(Stage::Voice, feedback)?))
    {
        app.jobs.report(id, "Design the voice", false, format!("{error:#}"));
        return Response::see(&format!("/c/{id}/voice"));
    }
    let voice = VoiceRequest {
        text: form.text("text").to_owned(),
        language: Language::parse(form.text("language")),
        seed: form.text("seed").parse().unwrap_or(1),
        base: settings.voice_base(),
        device: settings.voice_device(),
    };
    let (root, character) = (root.to_owned(), id.to_owned());
    start(app, id, Stage::Voice, "Design the voice", move |app, progress| {
        // The design model needs the room a conversation's voice takes.
        app.talks.end_all();
        app.local.stop();
        let message = stages::design_voice(&root, &voice, &app.voice, progress)?;
        app.clear_takes(&character);
        Ok(message)
    })
}

fn say(app: &Arc<App>, request: &Request, id: &str, root: &Path) -> Response {
    let form = request.form();
    let settings = app.settings();
    let text = form.text("text").to_owned();
    let language = Language::parse(form.text("language")).unwrap_or(Language::Korean);
    let (root, character) = (root.to_owned(), id.to_owned());
    start(app, id, Stage::Voice, "Say a line", move |app, progress| {
        let take =
            stages::say(&root, &text, language, settings.voice_base(), settings.voice_device(), &app.voice, progress)?;
        let message = format!("Said it: {:.1} s of speech in {:.1} s", take.audio_seconds, take.seconds);
        app.add_take(&character, take);
        Ok(message)
    })
}

/// The conversation's event stream: starts the conversation if it does
/// not run, and plays it into the page until the page goes away.
fn talk_events(app: &Arc<App>, id: &str, root: &Path) -> Response {
    let settings = app.settings();
    // The stage pages' voice model makes room for the conversation's.
    stages::unload_voice(&app.voice);
    let llm = app.llm().client(true).map(|client| Arc::new(client) as Arc<dyn vts_live::Llm>);
    let voice = vts_live::VoiceSettings {
        checkpoint: settings.voice_base(),
        device: settings.voice_device(),
        ..vts_live::VoiceSettings::default()
    };
    let started = app.talks.start(id, root, TalkSetup { llm, voice });
    let app = app.clone();
    let stream = Response::stream(
        "text/event-stream",
        Box::new(move |out| match started {
            Ok(session) => session.stream(&app.talks, out),
            Err(error) => {
                let data = json!({"message": format!("{error:#}")});
                write!(out, "event: failed\ndata: {data}\n\n")?;
                out.flush()
            }
        }),
    );
    stream.header("x-accel-buffering", "no")
}

fn talk_action(app: &Arc<App>, request: &Request, id: &str, action: &str) -> Response {
    if action == "end" {
        app.talks.end(id);
        return Response::json(&json!({}));
    }
    let Some(session) = app.talks.get(id) else {
        return json_error(409, "The conversation is not running. Press Start.");
    };
    match action {
        "say" => {
            let form = request.form();
            let text = form.text("text");
            if text.is_empty() {
                return json_error(400, "Write something first.");
            }
            session.say(text);
            Response::json(&json!({}))
        }
        "stop" => {
            session.interrupt();
            Response::json(&json!({}))
        }
        "language" => match Language::parse(request.form().text("language")) {
            Some(language) => {
                session.set_language(language);
                Response::json(&json!({"language": language.code()}))
            }
            None => json_error(400, "Choose Korean or Japanese."),
        },
        "hear" => {
            let ended = Instant::now();
            let rate = request.query("rate").and_then(|r| r.parse::<u32>().ok()).unwrap_or(vts_stt::SAMPLE_RATE);
            let heard = crate::talk::decode_recording(&request.body, rate)
                .and_then(|samples| app.talks.hear(&samples, session.language(), &app.settings().stt_model));
            match heard {
                Ok(text) if text.is_empty() => Response::json(&json!({"text": ""})),
                Ok(text) => {
                    session.heard(&text, ended);
                    Response::json(&json!({"text": text}))
                }
                Err(error) => json_error(400, &format!("{error:#}")),
            }
        }
        _ => not_found(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Settings;

    const PORT: u16 = 3939;

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// An app whose settings and characters live in a scratch folder.
    fn app(name: &str) -> (Arc<App>, Scratch) {
        let dir = std::env::temp_dir().join(format!("vts-web-routes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut settings = Settings::load_from(dir.join("web.json"));
        settings.characters_dir = Some(dir.join("characters"));
        // A server that is not there, so no look at the machine adopts one.
        settings.llm.base_url = "http://127.0.0.1:9/v1".into();
        settings.llm.model = "none".into();
        (Arc::new(App::new(PORT, settings, Some(&dir))), Scratch(dir))
    }

    fn get(app: &Arc<App>, path: &str) -> Response {
        handle(app, &Request::new(Method::Get, path).with_header("host", "127.0.0.1:3939"))
    }

    fn post(app: &Arc<App>, path: &str, body: &str) -> Response {
        let request = Request::new(Method::Post, path)
            .with_header("host", "127.0.0.1:3939")
            .with_header("origin", "http://127.0.0.1:3939")
            .with_header("content-type", "application/x-www-form-urlencoded")
            .with_body(body.as_bytes().to_vec());
        handle(app, &request)
    }

    fn png() -> Vec<u8> {
        let image = image::RgbaImage::from_pixel(48, 64, image::Rgba([90, 120, 200, 255]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(image)
            .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        bytes
    }

    fn upload(app: &Arc<App>, path: &str, name: &str, picture: &[u8]) -> Response {
        let mut body = Vec::new();
        body.extend_from_slice(
            format!("--B\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n{name}\r\n").as_bytes(),
        );
        body.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"picture\"; filename=\"a.png\"\r\n\r\n");
        body.extend_from_slice(picture);
        body.extend_from_slice(b"\r\n--B--\r\n");
        let request = Request::new(Method::Post, path)
            .with_header("host", "127.0.0.1:3939")
            .with_header("origin", "http://127.0.0.1:3939")
            .with_header("content-type", "multipart/form-data; boundary=B")
            .with_body(body);
        handle(app, &request)
    }

    #[test]
    fn requests_from_elsewhere_are_refused_and_pages_are_sealed() {
        let (app, _scratch) = app("guard");
        let home = get(&app, "/");
        assert_eq!(home.status, 200);
        assert!(home.get_header("content-security-policy").is_some_and(|p| p.contains("script-src 'self'")));
        assert!(
            home.body_text().contains("<h1>Characters</h1>") && home.body_text().contains("action=\"/characters\"")
        );
        // Another site's page, and a name that resolves here.
        let foreign = Request::new(Method::Post, "/job/stop")
            .with_header("host", "127.0.0.1:3939")
            .with_header("origin", "https://example.com");
        assert_eq!(handle(&app, &foreign).status, 403);
        let rebound = Request::new(Method::Get, "/").with_header("host", "evil.example:3939");
        assert_eq!(handle(&app, &rebound).status, 403);
        assert_eq!(get(&app, "/nope").status, 404);
        assert_eq!(get(&app, "/c/0123456789ab/picture").status, 404, "no such character");
        assert_eq!(get(&app, "/static/app.css").get_header("content-type"), Some("text/css; charset=utf-8"));
        assert_eq!(get(&app, "/static/secrets").status, 404);
        let job = get(&app, "/job");
        assert_eq!(job.body_text(), "{\"finished\":0,\"running\":null}");
    }

    #[test]
    fn a_character_is_made_from_a_picture_and_approved_step_by_step() {
        let (app, scratch) = app("flow");
        assert_eq!(upload(&app, "/characters", "Luna", b"not a picture").status, 400);
        assert!(!scratch.0.join("characters").exists(), "nothing is made for a file that is no picture");
        let made = upload(&app, "/characters", "Luna <3", &png());
        assert_eq!(made.status, 303);
        let location = made.get_header("location").unwrap().to_owned();
        let id = location.split('/').nth(2).unwrap().to_owned();
        assert_eq!(location, format!("/c/{id}/picture"));
        assert_eq!(get(&app, &format!("/c/{id}")).get_header("location"), Some(location.as_str()));

        let page = get(&app, &location).body_text();
        assert!(page.contains("Luna &lt;3") && !page.contains("Luna <3"), "the name is text");
        assert!(page.contains(&format!("action=\"/c/{id}/picture/approve\"")));
        assert_eq!(get(&app, &format!("/c/{id}/file/picture")).get_header("content-type"), Some("image/png"));
        // Only layers are served as layers (a path that climbs out never
        // reaches a route: `http` refuses it).
        assert_eq!(get(&app, &format!("/c/{id}/file/layer/project.json")).status, 404);
        assert_eq!(get(&app, &format!("/c/{id}/project.json")).status, 404);
        assert_eq!(get(&app, &format!("/c/{id}/file/layer/face.png")).status, 404);

        // Layers cannot be made before the picture is approved.
        let layers = get(&app, &format!("/c/{id}/layers")).body_text();
        assert!(layers.contains("approve the picture</a>") && !layers.contains("/layers/split"));
        let approved = post(&app, &format!("/c/{id}/picture/approve"), "");
        assert_eq!(approved.get_header("location"), Some(format!("/c/{id}/layers?stamped=picture").as_str()));
        let layers = get(&app, &format!("/c/{id}/layers?stamped=picture")).body_text();
        assert!(layers.contains("class=\"stamp pressed\""), "the new stamp is pressed");
        assert!(layers.contains("I already have layers"));

        // Approving what does not exist is told on the page, once.
        assert_eq!(post(&app, &format!("/c/{id}/rig/approve"), "").status, 303);
        let rig = get(&app, &format!("/c/{id}/rig")).body_text();
        assert!(rig.contains("did not finish") && rig.contains("class=\"slip\""), "{rig}");
        assert!(!get(&app, &format!("/c/{id}/rig")).body_text().contains("did not finish"));

        // The other pages render for a character with only a picture.
        for page in ["persona", "voice", "talk"] {
            let response = get(&app, &format!("/c/{id}/{page}"));
            assert_eq!(response.status, 200, "{page}");
            assert!(response.body_text().contains("class=\"bag\""), "{page}");
        }
        assert_eq!(post(&app, &format!("/c/{id}/talk/say"), "text=hi").status, 409, "no conversation runs");
        assert_eq!(get(&app, &format!("/c/{id}/take/0.wav")).status, 404);
    }

    #[test]
    fn a_card_is_saved_from_the_form_or_kept_to_finish() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/e2e-1204/kemo-standin/persona.json");
        let Ok(card) = std::fs::read(&sample) else {
            return eprintln!("skipped: no sample card");
        };
        let card: serde_json::Value = serde_json::from_slice(&card).unwrap();
        let (app, _scratch) = app("card");
        let made = upload(&app, "/characters", "Ramiel", &png());
        let id = made.get_header("location").unwrap().split('/').nth(2).unwrap().to_owned();
        post(&app, &format!("/c/{id}/picture/approve"), "");

        // The card as its own form would send it.
        fn pairs(prefix: &str, value: &serde_json::Value, out: &mut Vec<(String, String)>) {
            match value {
                serde_json::Value::Object(map) => {
                    for (key, child) in map {
                        let path = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
                        pairs(&path, child, out);
                    }
                }
                serde_json::Value::Array(items) => {
                    let lines: Vec<&str> = items.iter().filter_map(|i| i.as_str()).collect();
                    out.push((prefix.to_owned(), lines.join("\n")));
                }
                serde_json::Value::String(text) => out.push((prefix.to_owned(), text.clone())),
                _ => {}
            }
        }
        let mut fields = Vec::new();
        pairs("", &card, &mut fields);
        let body = |fields: &[(String, String)]| {
            fields
                .iter()
                .map(|(k, v)| format!("{}={}", crate::http::encode(k), crate::http::encode(v)))
                .collect::<Vec<_>>()
                .join("&")
        };
        let mut broken = fields.clone();
        broken.retain(|(key, _)| key != "name.ko");
        assert_eq!(post(&app, &format!("/c/{id}/persona/save"), &body(&broken)).status, 303);
        let page = get(&app, &format!("/c/{id}/persona")).body_text();
        assert!(
            page.contains("class=\"field wrong\"") && page.contains("To fix:"),
            "kept to finish, with the rule it breaks"
        );
        assert!(app.draft(&id).is_some());

        let saved = post(&app, &format!("/c/{id}/persona/save"), &format!("{}&then=approve", body(&fields)));
        assert_eq!(saved.get_header("location"), Some(format!("/c/{id}/layers?stamped=persona").as_str()));
        assert!(app.draft(&id).is_none());
        let page = get(&app, &format!("/c/{id}/persona")).body_text();
        assert!(page.contains("Save and approve again") && page.contains("라미엘"));
        let voice = get(&app, &format!("/c/{id}/voice")).body_text();
        assert!(voice.contains("Described in the persona as:"), "{voice}");
    }

    #[test]
    fn a_pasted_key_is_saved_under_its_variable_and_forgotten_when_asked() {
        let (app, scratch) = app("setup-key");
        let server = "base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1&model=m";
        assert_eq!(post(&app, "/setup/llm", &format!("{server}&api_key=sk-test%2F1")).status, 303);
        let name = crate::settings::DEFAULT_KEY_ENV;
        assert_eq!(app.settings().llm.api_key_env, name, "a key with no name gets the usual one");
        assert_eq!(app.settings().saved_key(name).as_deref(), Some("sk-test/1"));
        assert_eq!(app.llm().key.as_ref().map(|k| k.expose().to_owned()).as_deref(), Some("sk-test/1"));
        assert!(!std::fs::read_to_string(scratch.0.join("web.json")).unwrap().contains("sk-test"));
        let page = get(&app, "/setup").body_text();
        assert!(
            page.contains("A key is saved as <code>IMAGE2WAIFU_LLM_KEY</code>") && !page.contains("sk-test"),
            "{page}"
        );
        // Saving again without a key keeps it; a new name takes it along.
        assert_eq!(post(&app, "/setup/llm", &format!("{server}&api_key_env=MY_KEY")).status, 303);
        assert_eq!(app.settings().saved_key("MY_KEY").as_deref(), Some("sk-test/1"));
        assert_eq!(app.settings().saved_key(name), None);
        assert_eq!(post(&app, "/setup/llm", &format!("{server}&api_key_env=MY_KEY&forget=key")).status, 303);
        assert_eq!(app.settings().saved_key("MY_KEY"), None);
        assert!(!scratch.0.join("keys.env").exists());
        assert_eq!(app.settings().llm.api_key_env, "MY_KEY", "the variable may still hold a key");
        assert_eq!(post(&app, "/setup/llm", &format!("{server}&api_key=sk-test%2F2")).status, 303);
        assert_eq!(post(&app, "/setup/llm", &format!("{server}&api_key_env={name}&forget=key")).status, 303);
        assert_eq!((app.settings().llm.api_key_env.as_str(), app.settings().saved_key(name)), ("", None));
        // The models of an address being typed: nothing answers there.
        assert_eq!(post(&app, "/setup/models", "base_url=ftp%3A%2F%2Fx").status, 400);
        assert_eq!(post(&app, "/setup/models", "base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1").status, 502);
    }

    #[cfg(unix)]
    #[test]
    fn a_model_run_here_is_saved_started_and_stopped_from_setup() {
        use std::os::unix::fs::PermissionsExt as _;
        let (app, scratch) = app("setup-local");
        let page = get(&app, "/setup").body_text();
        assert!(page.contains("value=\"api\" checked"), "a server is chosen: {page}");
        assert!(page.contains("name=\"local_model\" value=\"Qwen/Qwen3-VL-8B-Instruct-GGUF\""), "{page}");
        app.update_settings(|s| s.llm.base_url.clear()).unwrap();
        assert!(get(&app, "/setup").body_text().contains("value=\"local\" checked"), "nothing chosen yet");
        app.update_settings(|s| s.llm.base_url = "http://127.0.0.1:9/v1".into()).unwrap();
        assert_eq!(post(&app, "/setup/llm", "source=local&local_model=not+a+model").status, 400);
        assert_eq!(post(&app, "/setup/llm", "source=local&local_model=a%2Fb&llama_server=%2Fno%2Fsuch").status, 400);
        assert!(!app.settings().llm.is_local());

        // A stand-in for llama-server that never gets ready.
        let program = scratch.0.join("llama-server");
        std::fs::write(&program, "#!/bin/sh\necho \"downloading $2\"\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let body = format!(
            "source=local&local_model=a%2Fb&llama_server={}",
            crate::http::encode(&program.display().to_string())
        );
        assert_eq!(post(&app, "/setup/llm", &body).status, 303);
        let llm = app.settings().llm;
        assert_eq!(
            (llm.source.as_str(), llm.local_model.as_str(), llm.base_url.as_str()),
            ("local", "a/b", "http://127.0.0.1:9/v1")
        );
        assert_eq!(app.local.status().word(), "starting");
        assert!(app.llm().base_url.is_empty(), "nowhere to ask until it is ready");
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !get(&app, "/local").body_text().contains("downloading a/b") && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let status = get(&app, "/local").body_text();
        assert!(status.contains("\"state\":\"starting\"") && status.contains("downloading a/b"), "{status}");
        let page = get(&app, "/setup").body_text();
        assert!(page.contains("value=\"local\" checked") && page.contains("data-local=\"starting\""), "{page}");
        assert!(page.contains("Stop the model") && !page.contains("setup-row approved\" id=\"llm\""), "{page}");

        let back = post(&app, "/setup/local-stop", "back=%2F%2Fevil.example");
        assert_eq!(back.get_header("location"), Some("/setup#llm"), "only the app's own pages");
        assert_eq!(app.local.status().word(), "stopped");
        let back = post(&app, "/setup/local-start", "back=%2Fc%2Fab%2Fpersona");
        assert_eq!(back.get_header("location"), Some("/c/ab/persona"));
        assert_eq!(app.local.status().word(), "starting");
        // Choosing a server again stops the model the app ran.
        assert_eq!(post(&app, "/setup/llm", "source=api&base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1&model=m").status, 303);
        assert_eq!((app.local.status().word(), app.settings().llm.is_local()), ("stopped", false));
        assert_eq!(app.settings().llm.local_model, "a/b", "kept for the next time");
    }

    #[test]
    fn settings_are_checked_before_they_are_saved() {
        let (app, scratch) = app("setup");
        let page = get(&app, "/setup").body_text();
        assert!(page.contains("<h2>Language model</h2>") && page.contains("id=\"layers\""));
        assert_eq!(post(&app, "/setup/llm", "base_url=ftp%3A%2F%2Fx&model=m").status, 400);
        assert_eq!(
            post(&app, "/setup/llm", "base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1&model=m&api_key_env=sk-abc%2F123")
                .status,
            400,
            "a key is not a variable's name"
        );
        assert_eq!(
            post(&app, "/setup/llm", "base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1&model=m&api_key=two+words").status,
            400
        );
        let saved = post(&app, "/setup/llm", "base_url=http%3A%2F%2F127.0.0.1%3A9%2Fv1&model=qwen&api_key_env=MY_KEY");
        assert_eq!(saved.get_header("location"), Some("/setup?saved=Saved#llm"));
        assert_eq!((app.settings().llm.model.as_str(), app.settings().llm.api_key_env.as_str()), ("qwen", "MY_KEY"));
        assert!(std::fs::read_to_string(scratch.0.join("web.json")).unwrap().contains("\"model\": \"qwen\""));
        assert_eq!(post(&app, "/setup/layers", "seethrough_dir=%2Fno%2Fsuch%2Ffolder").status, 400);
        assert_eq!(post(&app, "/setup/voice", "voice_base=9b&voice_device=auto").status, 400);
        assert_eq!(post(&app, "/setup/voice", "voice_base=1.7b&voice_device=cpu").status, 303);
        assert_eq!(app.settings().voice_base(), vts_voice::Checkpoint::Base1_7B);
        assert_eq!(post(&app, "/setup/open", "folder=%2Fno%2Fsuch").status, 400);
        assert_eq!(post(&app, "/setup/other", "").status, 404);
    }

    #[test]
    fn a_way_back_never_leaves_the_site() {
        assert_eq!(local("/c/ab/layers"), "/c/ab/layers");
        for path in ["", "https://example.com", "//example.com", "/\\example.com", "/a\r\nSet-Cookie: x"] {
            assert_eq!(local(path), "/", "{path:?}");
        }
    }
}

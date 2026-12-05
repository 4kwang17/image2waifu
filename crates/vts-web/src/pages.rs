//! The pages, rendered on the server. A character's pages share one
//! frame: its cut bag on the left (the five checks, each stamped when
//! approved) and a light table on the right holding the step's sheet.
//!
//! Every value that is not written here goes through [`esc`].

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use vts_persona::{Card, Language};
use vts_project::{EventKind, ProjectDir, Stage, Status, format_time};
use vts_stt::ModelId;
use vts_voice::Checkpoint;

use crate::app::App;
use crate::card_form;
use crate::detect::Readiness;
use crate::html::{Place, esc, page};
use crate::http::encode;
use crate::jobs::Running;
use crate::library::Entry;
use crate::local;
use crate::settings::Settings;

/// What a stage is called in a sentence.
fn noun(stage: Stage) -> &'static str {
    match stage {
        Stage::Picture => "picture",
        Stage::Layers => "layers",
        Stage::Rig => "rig",
        Stage::Persona => "persona",
        Stage::Voice => "voice",
    }
}

/// A status in the bag's check grid.
fn state_word(status: Status) -> &'static str {
    match status {
        Status::Pending => "not made",
        Status::Ready => "to check",
        Status::Approved => "approved",
        Status::Stale => "out of date",
    }
}

fn status_class(status: Status) -> &'static str {
    match status {
        Status::Pending => "pending",
        Status::Ready => "ready",
        Status::Approved => "approved",
        Status::Stale => "stale",
    }
}

/// The five checks of a bag, as a list. `here`: the stage shown now;
/// `stamped`: the stage just approved, whose stamp is pressed as the page
/// opens.
fn checks(
    id: &str,
    statuses: &[(Stage, Status); 5],
    dates: &[String; 5],
    here: Option<Stage>,
    stamped: Option<Stage>,
) -> String {
    let mut out = String::from("<ol class=\"checks\">\n");
    for (i, (stage, status)) in statuses.iter().enumerate() {
        let current = if here == Some(*stage) { " aria-current=\"step\"" } else { "" };
        let stamp = match status {
            Status::Approved => {
                let pressed = if stamped == Some(*stage) { " pressed" } else { "" };
                format!("<span class=\"stamp{pressed}\" aria-hidden=\"true\">OK</span>")
            }
            _ => String::new(),
        };
        out.push_str(&format!(
            "<li class=\"check {class}\"><a href=\"/c/{id}/{name}\"{current}><span class=\"check-name\">{label}</span>\
             <span class=\"check-state\">{state}{date}</span></a>{stamp}</li>\n",
            class = status_class(*status),
            name = stage.name(),
            label = stage.label(),
            state = state_word(*status),
            date = if dates[i].is_empty() { String::new() } else { format!(", {}", esc(&dates[i])) },
        ));
    }
    out.push_str("</ol>\n");
    out
}

/// When each stage was last approved (`2026-12-04`), for approved ones.
fn approval_dates(project: &ProjectDir) -> [String; 5] {
    Stage::ALL.map(|stage| {
        if project.project().status(stage) != Status::Approved {
            return String::new();
        }
        let history = &project.project().record(stage).history;
        let approved = history.iter().rev().find(|e| matches!(e.kind, EventKind::Approved | EventKind::Kept));
        approved.map(|e| format_time(e.at).chars().take(10).collect()).unwrap_or_default()
    })
}

/// Whether the character has what talking needs: a rig, a card and a
/// voice, each approved.
pub fn can_talk(project: &ProjectDir) -> bool {
    [Stage::Rig, Stage::Persona, Stage::Voice].iter().all(|s| project.project().status(*s) == Status::Approved)
}

/// A character's cut bag, beside its pages.
fn bag(id: &str, project: &ProjectDir, here: Option<Stage>, talking: bool, stamped: Option<Stage>) -> String {
    let name = esc(&project.project().name);
    let picture = match project.picture_path().filter(|p| p.is_file()) {
        Some(_) => format!("<img class=\"bag-picture\" src=\"/c/{id}/file/picture\" alt=\"\">"),
        None => "<p class=\"bag-picture empty\">No picture yet</p>".to_owned(),
    };
    let talk = if can_talk(project) {
        let current = if talking { " aria-current=\"page\"" } else { "" };
        format!("<a class=\"bag-talk\" href=\"/c/{id}/talk\"{current}>Talk to {name}</a>")
    } else {
        format!("<p class=\"bag-talk waiting\">Talk to {name} once the rig, persona and voice are approved</p>")
    };
    format!(
        "<aside class=\"bag\" aria-label=\"{name}: the steps\">\n<p class=\"bag-label\">Character</p>\n\
         <p class=\"bag-name\">{name}</p>\n{picture}\n{checks}{talk}\n</aside>\n",
        checks = checks(id, &project.project().statuses(), &approval_dates(project), here, stamped),
    )
}

/// The job running now, as the sheet shows it.
fn job_strip(id: &str, running: &Running, back: &str) -> String {
    if running.character != id {
        return format!(
            "<section class=\"slip\"><p>Busy with another character: {}. One thing runs at a time.</p>\
             <p><a href=\"/c/{}\">Go to that character</a></p></section>\n",
            esc(&running.label),
            esc(&running.character)
        );
    }
    let stop = if running.stopping {
        "<p class=\"job-stopping\">Stopping…</p>".to_owned()
    } else {
        format!(
            "<form method=\"post\" action=\"/job/stop\"><input type=\"hidden\" name=\"back\" value=\"{}\">\
             <button class=\"quiet\">Stop</button></form>",
            esc(back)
        )
    };
    format!(
        "<section class=\"job\" data-job>\n<p class=\"job-label\">{}</p>\n\
         <p class=\"job-line\" data-job-line aria-live=\"polite\">{}</p>\n\
         <p class=\"job-time\"><span data-job-time>{}</span> so far</p>\n{stop}\n</section>\n",
        esc(&running.label),
        esc(if running.line.is_empty() { "starting" } else { &running.line }),
        clock(running.seconds),
    )
}

/// Seconds as `2:05`.
fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    format!("{}:{:02}", total / 60, total % 60)
}

/// A yellow correction slip: what is wrong and what to do.
fn slip(body: &str) -> String {
    format!("<section class=\"slip\">{body}</section>\n")
}

/// The frame of a character's page.
#[allow(clippy::too_many_arguments, reason = "the frame's parts, each named")]
fn bench(
    app: &App,
    id: &str,
    project: &ProjectDir,
    here: Option<Stage>,
    stamped: Option<Stage>,
    title: &str,
    sheet: &str,
    scripts: &[&str],
) -> String {
    let name = &project.project().name;
    let mut notes = String::new();
    for ended in app.jobs.take_ended(id) {
        if ended.ok {
            notes.push_str(&format!("<p class=\"done\">{}</p>\n", esc(&ended.message)));
        } else {
            notes.push_str(&slip(&format!(
                "<p>{} did not finish.</p><p class=\"why\">{}</p>",
                esc(&ended.label),
                esc(&ended.message)
            )));
        }
    }
    let running = app.jobs.running();
    let back = format!("/c/{id}/{}", here.map_or("talk", Stage::name));
    let job = running.as_ref().map(|r| job_strip(id, r, &back)).unwrap_or_default();
    let body = format!(
        "<main class=\"bench\" data-character=\"{id}\" data-jobs=\"{jobs}\" data-running=\"{is_running}\">\n{bag}\
         <section class=\"table\">\n<div class=\"pegbar\" aria-hidden=\"true\"><i></i><i></i><i></i></div>\n\
         <article class=\"sheet\">\n<h1>{title}</h1>\n{notes}{job}{sheet}</article>\n</section>\n</main>",
        jobs = app.jobs.finished(),
        is_running = running.is_some(),
        bag = bag(id, project, here, here.is_none(), stamped),
        title = esc(title),
    );
    let tab = if here.is_some() { format!("{title}: {name}") } else { title.to_owned() };
    page(&tab, Place::Characters, &body, scripts)
}

/// Whether a job for this character runs now.
fn busy(app: &App, id: &str) -> bool {
    app.jobs.running().is_some_and(|r| r.character == id)
}

/// What stands between `stage` and running: the inputs not approved yet,
/// as a slip; empty when it may run.
fn waiting_on(id: &str, project: &ProjectDir, stage: Stage) -> String {
    let waiting: Vec<String> = stage
        .inputs()
        .iter()
        .filter(|input| project.project().status(input.stage) != Status::Approved)
        .map(|input| format!("<a href=\"/c/{id}/{}\">approve the {}</a>", input.stage.name(), noun(input.stage)))
        .collect();
    if waiting.is_empty() { String::new() } else { slip(&format!("<p>First {}.</p>", waiting.join(" and "))) }
}

/// Why a result is out of date, and what can be done.
fn stale_slip(project: &ProjectDir, stage: Stage) -> String {
    if project.project().status(stage) != Status::Stale {
        return String::new();
    }
    let reasons = project.project().stale_reasons(stage);
    let why = if reasons.is_empty() { "its inputs changed".to_owned() } else { reasons.join(", ") };
    slip(&format!(
        "<p>This {} is out of date: {}.</p><p>Make it again, or approve it to keep it as it is.</p>",
        noun(stage),
        esc(&why)
    ))
}

/// The approve button of a stage, or that it is approved and what comes
/// next.
fn approve(id: &str, project: &ProjectDir, stage: Stage) -> String {
    match project.project().status(stage) {
        Status::Pending => String::new(),
        Status::Approved => {
            let next = match project.project().next_stage() {
                Some(next) => format!("<a class=\"next\" href=\"/c/{id}/{}\">Next: {}</a>", next.name(), noun(next)),
                None => format!(
                    "<a class=\"next\" href=\"/c/{id}/talk\">Next: talk to {}</a>",
                    esc(&project.project().name)
                ),
            };
            format!("<p class=\"approved-line\">Approved. {next}</p>\n")
        }
        Status::Ready | Status::Stale => format!(
            "<form method=\"post\" action=\"/c/{id}/{}/approve\"><button class=\"approve\">Approve the {}</button></form>\n",
            stage.name(),
            noun(stage)
        ),
    }
}

fn picture_sheet(app: &App, id: &str, project: &ProjectDir) -> String {
    let mut out = String::new();
    let has = project.picture_path().is_some_and(|p| p.is_file());
    if has {
        out.push_str(&format!(
            "<figure class=\"picture\"><img src=\"/c/{id}/file/picture\" alt=\"The picture of {}\"></figure>\n",
            esc(&project.project().name)
        ));
        out.push_str("<p class=\"lead\">Everything is made from this picture. One character, facing front with open eyes, on a plain background works best.</p>\n");
    } else {
        out.push_str("<p class=\"lead\">Choose the picture the character is made from: one character, facing front with open eyes.</p>\n");
    }
    if busy(app, id) {
        return out;
    }
    out.push_str("<div class=\"actions\">\n");
    out.push_str(&approve(id, project, Stage::Picture));
    out.push_str(&format!(
        "<form method=\"post\" action=\"/c/{id}/picture\" enctype=\"multipart/form-data\" class=\"row\">\
         <label for=\"picture-file\">{}</label>\
         <input id=\"picture-file\" type=\"file\" name=\"picture\" accept=\"image/png,image/jpeg,image/webp\" required>\
         <button>{}</button></form>\n",
        if has { "Use another picture" } else { "Picture" },
        if has { "Replace the picture" } else { "Use this picture" },
    ));
    if has {
        out.push_str("<p class=\"hint\">Replacing the picture puts the layers and the persona out of date.</p>\n");
    }
    out.push_str("</div>\n");
    out
}

/// The layer files of a character, in a fixed drawing order where known.
fn layer_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| n.ends_with(".png") && n != "preview.png")
                .collect()
        })
        .unwrap_or_default();
    const ORDER: [&str; 12] =
        ["face", "eye", "iris", "lash", "brow", "nose", "mouth", "hair_front", "hair_back", "body", "arm", "blush"];
    let rank = |name: &str| ORDER.iter().position(|prefix| name.starts_with(prefix)).unwrap_or(ORDER.len());
    names.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    names
}

fn layers_sheet(app: &App, id: &str, project: &ProjectDir, ready: &Readiness) -> String {
    let status = project.project().status(Stage::Layers);
    let mut out = String::new();
    let waiting = waiting_on(id, project, Stage::Layers);
    if status == Status::Pending {
        out.push_str("<p class=\"lead\">The picture is cut into parts that can move on their own: face, eyes, brows, mouth, hair, body. On a graphics card this takes a few minutes.</p>\n");
    } else {
        out.push_str(&stale_slip(project, Stage::Layers));
        out.push_str("<p class=\"lead\">Check that each part holds what its name says, and that the stacked layers look like the picture.</p>\n");
        let dir = project.layout().layers_dir();
        out.push_str("<div class=\"compare\">\n");
        out.push_str(&format!("<figure><img src=\"/c/{id}/file/picture\" alt=\"The picture\"><figcaption>The picture</figcaption></figure>\n"));
        if project.layout().layer_preview().is_file() {
            out.push_str(&format!("<figure><img src=\"/c/{id}/file/preview.png\" alt=\"The layers, stacked\"><figcaption>The layers, stacked</figcaption></figure>\n"));
        }
        out.push_str("</div>\n<ul class=\"cels\">\n");
        for name in layer_files(&dir) {
            let role = name.trim_end_matches(".png");
            out.push_str(&format!(
                "<li><figure><a href=\"/c/{id}/file/layer/{0}\"><img src=\"/c/{id}/file/cel/{0}\" alt=\"\" loading=\"lazy\"></a><figcaption>{1}</figcaption></figure></li>\n",
                encode(&name),
                esc(&role.replace('_', " "))
            ));
        }
        out.push_str("</ul>\n");
    }
    if busy(app, id) {
        return out;
    }
    out.push_str(&waiting);
    out.push_str("<div class=\"actions\">\n");
    out.push_str(&approve(id, project, Stage::Layers));
    if waiting.is_empty() {
        let again = status != Status::Pending;
        match &ready.seethrough {
            Ok(_) => out.push_str(&format!(
                "<form method=\"post\" action=\"/c/{id}/layers/split\"><button class=\"{}\">{}</button></form>\n",
                if again { "" } else { "primary" },
                if again { "Split again" } else { "Split into layers" }
            )),
            Err(why) => out.push_str(&slip(&format!(
                "<p>The layer splitter (See-through) is not set up: {}.</p><p><a href=\"/setup#layers\">Set it up</a>, then come back.</p>",
                esc(why)
            ))),
        }
        out.push_str(&format!(
            "<details><summary>I already have layers</summary>\n\
             <form method=\"post\" action=\"/c/{id}/layers/import\" class=\"row\">\
             <label for=\"layers-folder\">Folder on this computer</label>\
             <input id=\"layers-folder\" name=\"folder\" required placeholder=\"/home/me/layers\">\
             <button>Import this folder</button></form>\n\
             <p class=\"hint\">A folder of See-through output, or of layers named face.png, eye_L.png and so on.</p></details>\n"
        ));
    }
    out.push_str("</div>\n");
    out
}

/// The player, showing the character's model.
fn player(app: &App, id: &str, name: &str) -> String {
    if app.player.is_none() {
        return slip(
            "<p>The player is not built, so the character cannot be shown here.</p>\
             <p class=\"why\">In the source folder: cd crates/vts-studio &amp;&amp; trunk build --release</p>",
        );
    }
    format!(
        "<iframe class=\"player\" data-player title=\"{}, moving\" \
         src=\"/player/index.html?embed=1&amp;bg=EEF4F1&amp;model=%2Fc%2F{id}%2Fmodel.vts.json\"></iframe>\n",
        esc(name)
    )
}

/// The strings of an array field of the rig report.
fn report_list(report: &Value, key: &str) -> Vec<String> {
    report
        .get(key)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
        .unwrap_or_default()
}

fn rig_sheet(app: &App, id: &str, project: &ProjectDir) -> String {
    let status = project.project().status(Stage::Rig);
    let mut out = String::new();
    let waiting = waiting_on(id, project, Stage::Rig);
    let made = status != Status::Pending;
    // What goes beside the player: the try-out, the rigger's notes, the
    // actions.
    let mut side = String::new();
    if made {
        out.push_str(&stale_slip(project, Stage::Rig));
        out.push_str("<p class=\"lead\">Move the pointer over the character: the eyes and head follow. Play the check poses and try the expressions, and look for parts that tear or come apart.</p>\n");
        if app.player.is_some() {
            side.push_str(
                "<div class=\"tryout\" data-tryout hidden>\n\
                 <button type=\"button\" data-check aria-pressed=\"false\">Play the check poses</button>\n\
                 <p class=\"tryout-label\">Expressions</p>\n<div class=\"tryout-list\" data-expressions></div>\n</div>\n",
            );
        }
        let report: Value = std::fs::read(project.layout().rig_report())
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or(Value::Null);
        let warnings = [report_list(&report, "warnings"), report_list(&report, "folds")].concat();
        // The rigger's own notes are for whoever looks into a part that
        // tears: most characters have a few and look right.
        let notes = [warnings, report_list(&report, "added")].concat();
        if !notes.is_empty() {
            let items: String = notes.iter().map(|w| format!("<li>{}</li>", esc(w))).collect();
            side.push_str(&format!(
                "<details class=\"rig-notes\"><summary>The rigger's notes ({})</summary>\n\
                 <p class=\"hint\">Technical, and usually harmless. If a part tears in the check poses, they say which.</p>\n\
                 <ul>{items}</ul></details>\n",
                notes.len()
            ));
        }
    } else {
        out.push_str("<p class=\"lead\">The layers get a skeleton: the head turns, the eyes blink and follow, the mouth opens, the hair sways. This takes under a minute.</p>\n");
    }
    if !busy(app, id) {
        side.push_str(&waiting);
        side.push_str("<div class=\"actions\">\n");
        side.push_str(&approve(id, project, Stage::Rig));
        if waiting.is_empty() {
            side.push_str(&format!(
                "<form method=\"post\" action=\"/c/{id}/rig/run\"><button class=\"{}\">{}</button></form>\n",
                if made { "" } else { "primary" },
                if made { "Rig again" } else { "Rig the layers" }
            ));
        }
        side.push_str("</div>\n");
    }
    if made {
        out.push_str(&format!(
            "<div class=\"stage\">\n{}<div class=\"stage-side\">\n{side}</div>\n</div>\n",
            player(app, id, &project.project().name)
        ));
    } else {
        out.push_str(&side);
    }
    out
}

fn language_options(chosen: Language) -> String {
    [Language::Korean, Language::Japanese]
        .iter()
        .map(|l| {
            format!(
                "<option value=\"{}\"{}>{}</option>",
                l.code(),
                if *l == chosen { " selected" } else { "" },
                l.english_name()
            )
        })
        .collect()
}

/// What the machine has, looked at again when the language model was not
/// ready at the last look: starting a server and reloading the page is
/// enough, no button to find. A model the app runs itself is started
/// when a page needs it and nothing else has the graphics card.
fn ready_for_llm(app: &App) -> Arc<Readiness> {
    let settings = app.settings();
    if settings.llm.is_local() {
        if app.local.status() == local::Status::Stopped && app.jobs.running().is_none() {
            let _ = app.start_local();
        }
        return app.readiness(false);
    }
    let ready = app.readiness(false);
    if ready.llm_ready(&settings) { ready } else { app.readiness(true) }
}

/// How the model the app runs is, in a sentence.
pub fn local_line(status: &local::Status) -> String {
    match status {
        local::Status::Stopped => "The model is not started.".to_owned(),
        local::Status::Starting { model, line, seconds } => {
            let line = if line.trim().is_empty() { "starting" } else { line.trim() };
            format!("{model} is getting ready ({}): {line}", clock(*seconds))
        }
        local::Status::Ready { model, .. } => format!("{model} runs on this computer."),
        local::Status::Failed { model, why } => format!("{model} did not start: {why}."),
    }
}

/// [`local_line`] as the part of a page that follows the model while it
/// starts (`app.js`).
fn local_span(status: &local::Status) -> String {
    format!("<span data-local=\"{}\" aria-live=\"polite\">{}</span>", status.word(), esc(&local_line(status)))
}

/// What the language model server lacks, as a slip; empty when it is
/// ready. `need` is what cannot go on without it: "Talking needs a
/// language model". `back` is the page to return to.
fn llm_slip(app: &App, ready: &Readiness, need: &str, back: &str) -> String {
    let settings = &app.settings();
    if ready.llm_ready(settings) {
        return String::new();
    }
    let setup = "<a href=\"/setup#llm\">Setup</a>";
    if settings.llm.is_local() {
        let status = app.local.status();
        let start = |label: &str| {
            format!(
                "<form method=\"post\" action=\"/setup/local-start\"><input type=\"hidden\" name=\"back\" value=\"{}\"><button>{label}</button></form>",
                esc(back)
            )
        };
        let then = match (&status, &ready.llama) {
            (local::Status::Starting { .. }, _) => {
                "<p>A first start downloads the model, which takes a while. This page goes on by itself when it is ready.</p>".to_owned()
            }
            (_, Err(why)) => format!("<p>It cannot start: {}. See {setup}.</p>", esc(why)),
            (local::Status::Failed { .. }, _) => format!("{}<p>Or choose another in {setup}.</p>", start("Start it again")),
            _ if settings.llm.local_model.trim().is_empty() => format!("<p>Choose a model in {setup}.</p>"),
            _ => start("Start the model"),
        };
        return slip(&format!("<p>{need}. {}</p>{then}", local_span(&status)));
    }
    let (why, then) = match &ready.llm {
        None => ("none is set up yet".to_owned(), format!("Choose one in {setup}, then come back.")),
        Some(Err(why)) => (
            format!("the server at {} does not answer ({why})", settings.llm.base_url),
            format!("Start it and reload this page, or choose another in {setup}."),
        ),
        Some(Ok(_)) if settings.llm.model.trim().is_empty() => {
            ("no model is chosen on the server yet".to_owned(), format!("Choose one in {setup}, then come back."))
        }
        Some(Ok(_)) => (
            format!("the server does not have the model {}", settings.llm.model),
            format!("Choose one it has in {setup}, then come back."),
        ),
    };
    slip(&format!("<p>{need}, and {}.</p><p>{then}</p>", esc(&why)))
}

fn persona_sheet(app: &App, id: &str, project: &ProjectDir, ready: &Readiness) -> String {
    let status = project.project().status(Stage::Persona);
    let name = &project.project().name;
    let mut out = String::new();
    let waiting = waiting_on(id, project, Stage::Persona);
    let llm = llm_slip(app, ready, "Drafting needs a language model that reads pictures", &format!("/c/{id}/persona"));
    let saved: Option<Value> =
        std::fs::read(project.layout().persona()).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let unfinished = app.draft(id);
    let is_busy = busy(app, id);

    if let Some(draft) = &unfinished {
        out.push_str("<p class=\"lead\">The model wrote a card that still breaks some of the card's rules. Fix the marked fields and save, or draft again.</p>\n");
        let items: String = draft.issues.iter().map(|i| format!("<li>{}</li>", esc(i))).collect();
        out.push_str(&slip(&format!("<p>To fix:</p><ul>{items}</ul>")));
        if !is_busy {
            out.push_str(&format!(
                "<form method=\"post\" action=\"/c/{id}/persona/save\" class=\"card\">\n{}\
                 <div class=\"actions\"><button class=\"primary\">Save the card</button></div>\n</form>\n",
                card_form::fields(&draft.value, &draft.issues)
            ));
        }
    } else if let Some(card) = saved.as_ref().filter(|_| status != Status::Pending) {
        out.push_str(&stale_slip(project, Stage::Persona));
        out.push_str(&format!(
            "<p class=\"lead\">Who {} is and how they speak. Read it, change what you like, then approve it. The voice is designed from the Voice part.</p>\n",
            esc(name)
        ));
        let issues = crate::stages::card_issues(card);
        if !issues.is_empty() {
            let items: String = issues.iter().map(|i| format!("<li>{}</li>", esc(i))).collect();
            out.push_str(&slip(&format!("<p>The card breaks these rules:</p><ul>{items}</ul>")));
        }
        if !is_busy {
            let approve_label = if status == Status::Approved { "Save and approve again" } else { "Save and approve" };
            out.push_str(&format!(
                "<form method=\"post\" action=\"/c/{id}/persona/save\" class=\"card\">\n{}\
                 <div class=\"actions sticky\"><button name=\"then\" value=\"approve\" class=\"approve\">{approve_label}</button>\
                 <button>Save changes</button></div>\n</form>\n",
                card_form::fields(card, &issues)
            ));
            if status == Status::Approved {
                out.push_str(&approve(id, project, Stage::Persona));
            }
            let parts: String = card_form::parts()
                .iter()
                .map(|(path, label)| format!("<option value=\"{}\">{}</option>", esc(path), esc(label)))
                .collect();
            out.push_str(&llm);
            if llm.is_empty() && waiting.is_empty() {
                out.push_str(&format!(
                    "<details><summary>Have the model rewrite a part</summary>\n\
                     <form method=\"post\" action=\"/c/{id}/persona/refine\" class=\"stack\">\
                     <p class=\"field\"><label for=\"refine-part\">Part</label><select id=\"refine-part\" name=\"path\">{parts}</select></p>\
                     <p class=\"field\"><label for=\"refine-how\">What to change</label>\
                     <textarea id=\"refine-how\" name=\"feedback\" rows=\"2\" required placeholder=\"More playful, fewer formal endings\"></textarea></p>\
                     <button>Rewrite this part</button></form></details>\n"
                ));
            }
        }
    } else {
        out.push_str(&format!(
            "<p class=\"lead\">A language model looks at the picture and writes who {} is: personality, backstory, how they speak in Korean and Japanese, and what their voice sounds like. You can change every line afterwards.</p>\n",
            esc(name)
        ));
    }
    if is_busy {
        return out;
    }
    out.push_str(&waiting);
    if waiting.is_empty() {
        let drafted = unfinished.is_some() || status != Status::Pending;
        if !drafted {
            out.push_str(&llm);
        }
        if llm.is_empty() {
            let pending: Vec<&str> = project.project().pending_feedback(Stage::Persona);
            let form = format!(
                "<form method=\"post\" action=\"/c/{id}/persona/draft\" class=\"stack\">\
                 <p class=\"field\"><label for=\"draft-name\">Name</label><input id=\"draft-name\" name=\"name\" value=\"{name}\" maxlength=\"80\"></p>\
                 <p class=\"field\"><label for=\"draft-vibe\">{vibe_label} <small>optional</small></label>\
                 <textarea id=\"draft-vibe\" name=\"vibe\" rows=\"2\" placeholder=\"A sleepy fox shrine maiden who teases the viewer\"></textarea>{feedback}</p>\
                 <p class=\"field\"><label for=\"draft-language\">Usual language</label><select id=\"draft-language\" name=\"language\">{languages}</select></p>\
                 <button class=\"{class}\">{button}</button></form>\n",
                name = esc(name),
                vibe_label = if drafted { "What to do differently" } else { "What they are like" },
                feedback = noted(&pending),
                languages = language_options(saved.as_ref().map_or(Language::Korean, card_form::language_of)),
                class = if drafted { "" } else { "primary" },
                button = if drafted { "Draft again" } else { "Draft the persona" },
            );
            if drafted {
                out.push_str(&format!("<details><summary>Draft the whole card again</summary>\n{form}<p class=\"hint\">A new draft replaces this card.</p></details>\n"));
            } else {
                out.push_str(&form);
            }
        }
    }
    out
}

/// The feedback left since the last result, which the next one takes
/// into account besides what the form says.
fn noted(pending: &[&str]) -> String {
    if pending.is_empty() {
        String::new()
    } else {
        format!("<small class=\"noted\">Already noted for the next one: {}</small>", esc(&pending.join("; ")))
    }
}

/// The voice checkpoints designing needs that are missing, as a slip.
fn voice_slip(settings: &Settings, ready: &Readiness) -> String {
    let needed = [Checkpoint::VoiceDesign1_7B, settings.voice_base()];
    let missing: Vec<&str> = needed.iter().filter(|c| !ready.has_voice(**c)).map(|c| c.repo_id()).collect();
    if missing.is_empty() {
        return String::new();
    }
    let commands: String =
        missing.iter().map(|repo| format!("<li><code>hf download {}</code></li>", esc(repo))).collect();
    slip(&format!(
        "<p>The voice models are not downloaded yet. In a terminal, run:</p><ul class=\"commands\">{commands}</ul>\
         <p>Then <a href=\"/setup#voice\">look again in Setup</a>.</p>"
    ))
}

fn voice_sheet(app: &App, id: &str, project: &ProjectDir, ready: &Readiness) -> String {
    let settings = app.settings();
    let status = project.project().status(Stage::Voice);
    let name = &project.project().name;
    let mut out = String::new();
    let waiting = waiting_on(id, project, Stage::Voice);
    let card = Card::load_unchecked(&project.layout().persona()).ok();
    let description = std::fs::read_to_string(project.layout().voice_description()).unwrap_or_default();
    let language = card.as_ref().map_or(Language::Korean, |c| c.default_language);
    let examples: Vec<String> =
        card.as_ref().map(|c| crate::stages::examples(c, language).to_vec()).unwrap_or_default();

    if status == Status::Pending {
        out.push_str(&format!(
            "<p class=\"lead\">A voice is designed from the persona's description of it, by saying one sample sentence. {} then says everything in that voice.</p>\n",
            esc(name)
        ));
    } else {
        out.push_str(&stale_slip(project, Stage::Voice));
        out.push_str("<p class=\"lead\">Listen to the voice. Have it say a line or two, then approve it or design another.</p>\n");
        out.push_str(&format!(
            "<figure class=\"clip\"><figcaption>The voice's sample</figcaption><audio controls preload=\"metadata\" src=\"/c/{id}/file/voice.wav?v={}\"></audio></figure>\n",
            project.project().record(Stage::Voice).history.len()
        ));
        let takes = app.takes(id);
        if !takes.is_empty() {
            out.push_str("<ul class=\"takes\">\n");
            for (i, take) in takes.iter().enumerate() {
                out.push_str(&format!(
                    "<li><p>{}</p><audio controls preload=\"metadata\" src=\"/c/{id}/take/{i}.wav?t={}\"></audio>\
                     <p class=\"hint\">{:.1} s of speech, made in {:.1} s</p></li>\n",
                    esc(&take.text),
                    take.wav.len(),
                    take.audio_seconds,
                    take.seconds
                ));
            }
            out.push_str("</ul>\n");
        }
    }
    if !description.trim().is_empty() {
        out.push_str(&format!(
            "<p class=\"described\">Described in the persona as: {} <a href=\"/c/{id}/persona#card-voice-gender\">Change it</a></p>\n",
            esc(description.trim())
        ));
    }
    if busy(app, id) {
        return out;
    }
    out.push_str(&waiting);
    if !waiting.is_empty() {
        return out;
    }
    let models = voice_slip(&settings, ready);
    out.push_str(&models);
    out.push_str("<div class=\"actions\">\n");
    out.push_str(&approve(id, project, Stage::Voice));
    out.push_str("</div>\n");
    if !models.is_empty() {
        return out;
    }
    if status != Status::Pending {
        out.push_str(&format!(
            "<form method=\"post\" action=\"/c/{id}/voice/say\" class=\"stack\">\
             <p class=\"field\"><label for=\"say-text\">A line to say</label>\
             <textarea id=\"say-text\" name=\"text\" rows=\"2\" required>{}</textarea></p>\
             <p class=\"field\"><label for=\"say-language\">Language</label><select id=\"say-language\" name=\"language\">{}</select></p>\
             <button>Say this line</button></form>\n",
            esc(examples.get(1).or(examples.first()).map_or("", String::as_str)),
            language_options(language)
        ));
    }
    let again = status != Status::Pending;
    let pending: Vec<&str> = project.project().pending_feedback(Stage::Voice);
    // A new seed each time the page is made: another take on the voice.
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() % 100_000);
    let form = format!(
        "<form method=\"post\" action=\"/c/{id}/voice/design\" class=\"stack\">\
         <p class=\"field\"><label for=\"design-text\">Sample sentence</label>\
         <textarea id=\"design-text\" name=\"text\" rows=\"2\" required>{text}</textarea></p>\
         <p class=\"field\"><label for=\"design-language\">Language</label><select id=\"design-language\" name=\"language\">{languages}</select></p>\
         {feedback}\
         <p class=\"field\"><label for=\"design-seed\">Variation <small>another number, another voice</small></label>\
         <input id=\"design-seed\" name=\"seed\" type=\"number\" min=\"0\" max=\"4294967295\" value=\"{seed}\"></p>\
         <button class=\"{class}\">{button}</button></form>\n",
        text = esc(examples.first().map_or("", String::as_str)),
        languages = language_options(language),
        feedback = if again {
            format!(
                "<p class=\"field\"><label for=\"design-feedback\">What to change <small>in English, optional</small></label>\
                 <input id=\"design-feedback\" name=\"feedback\" placeholder=\"Lower and calmer\">{}</p>",
                noted(&pending)
            )
        } else {
            String::new()
        },
        class = if again { "" } else { "primary" },
        button = if again { "Design another voice" } else { "Design the voice" },
    );
    // A voice of the user's own: a recording in place of a designed one.
    let (least, most) = crate::stages::OWN_VOICE_SECONDS;
    let own = format!(
        "<details class=\"own-voice\"><summary>Use a recording as the voice</summary>\n\
         <form method=\"post\" action=\"/c/{id}/voice/own\" enctype=\"multipart/form-data\" class=\"stack\" data-own-voice>\
         <p class=\"field\"><label for=\"own-clip\">Recording <small>{least:.0} to {most:.0} seconds of one person speaking, without music</small></label>\
         <input id=\"own-clip\" name=\"clip\" type=\"file\" accept=\"audio/*,video/mp4,video/webm\" required></p>\
         <p class=\"field\"><label for=\"own-text\">What it says <small>word for word; left empty, the app listens to it</small></label>\
         <textarea id=\"own-text\" name=\"text\" rows=\"2\"></textarea></p>\
         <p class=\"field\"><label for=\"own-language\">Language spoken in it</label><select id=\"own-language\" name=\"language\">{languages}</select></p>\
         <button>Use this voice</button> <span class=\"hint\" data-own-note aria-live=\"polite\"></span></form>\n\
         <p class=\"hint\">{name} then speaks in the recording's voice{replaces}. The recording stays on this computer. Use a voice you may use: your own, or one you have leave for.</p></details>\n",
        languages = language_options(language),
        name = esc(name),
        replaces = if again { ", which replaces this one" } else { "" },
    );
    if again {
        out.push_str(&format!("<details><summary>Design another voice</summary>\n{form}<p class=\"hint\">A new voice replaces this one.</p></details>\n"));
    } else {
        out.push_str(&form);
        out.push_str(
            "<p class=\"hint\">Designing takes about a minute on a graphics card and several on a processor.</p>\n",
        );
    }
    out.push_str(&own);
    out
}

/// A character's page for `stage`.
pub fn stage(app: &App, id: &str, project: &ProjectDir, stage: Stage, stamped: Option<Stage>) -> String {
    let ready = if stage == Stage::Persona { ready_for_llm(app) } else { app.readiness(false) };
    let (sheet, scripts): (String, &[&str]) = match stage {
        Stage::Picture => (picture_sheet(app, id, project), &[]),
        Stage::Layers => (layers_sheet(app, id, project, &ready), &[]),
        Stage::Rig => (rig_sheet(app, id, project), &["rig.js"]),
        Stage::Persona => (persona_sheet(app, id, project, &ready), &[]),
        Stage::Voice => (voice_sheet(app, id, project, &ready), &["voice.js"]),
    };
    bench(app, id, project, Some(stage), stamped, stage.label(), &sheet, scripts)
}

/// The page for talking to a character.
pub fn talk(app: &App, id: &str, project: &ProjectDir, stamped: Option<Stage>) -> String {
    let ready = ready_for_llm(app);
    // After the look: it may have taken over a server it found.
    let settings = app.settings();
    let name = &project.project().name;
    let mut sheet = String::new();
    if !can_talk(project) {
        sheet.push_str(&slip(&format!(
            "<p>{} can talk once the rig, the persona and the voice are approved.</p><p><a href=\"/c/{id}\">Go to the next step</a></p>",
            esc(name)
        )));
        return bench(app, id, project, None, stamped, &format!("Talk to {name}"), &sheet, &[]);
    }
    sheet.push_str(&llm_slip(app, &ready, "Talking needs a language model", &format!("/c/{id}/talk")));
    let can_reply = ready.llm_ready(&settings);
    if !ready.has_voice(settings.voice_base()) {
        sheet.push_str(&slip(&format!(
            "<p>The voice model is not downloaded, so replies show as text only.</p><ul class=\"commands\"><li><code>hf download {}</code></li></ul>",
            esc(settings.voice_base().repo_id())
        )));
    }
    let card = Card::load_unchecked(&project.layout().persona()).ok();
    let language = card.as_ref().map_or(Language::Korean, |c| c.default_language);
    let hears = ready.can_hear();
    sheet.push_str(&format!(
        "<div class=\"talk\" data-talk=\"/c/{id}/talk\" data-name=\"{name}\">\n{player}\
         <div class=\"talk-side\">\n<ol class=\"log\" data-log aria-live=\"polite\" aria-label=\"The conversation\"></ol>\n\
         <p class=\"talk-state\" data-state>{first}</p>\n\
         <form class=\"row\" data-say><label for=\"talk-text\" class=\"sr\">Write to {name}</label>\
         <input id=\"talk-text\" name=\"text\" autocomplete=\"off\" placeholder=\"Write to {name}\" disabled>\
         <button disabled>Send</button></form>\n\
         <div class=\"talk-controls\">\n<button type=\"button\" class=\"primary\" data-start{start_off}>Start talking</button>\n\
         <button type=\"button\" data-mic disabled{mic_hidden}>Hold to speak</button>\n\
         <button type=\"button\" class=\"quiet\" data-stop disabled>Stop the reply</button>\n\
         <span class=\"talk-language\"><label for=\"talk-language\">Replies in</label>\
         <select id=\"talk-language\" data-language>{languages}</select></span>\n</div>\n\
         {ears}</div>\n</div>\n",
        name = esc(name),
        player = player(app, id, name),
        languages = language_options(language),
        first = if can_reply { "Press Start, then write or speak." } else { "" },
        start_off = if can_reply { "" } else { " disabled" },
        mic_hidden = if hears { "" } else { " hidden" },
        ears = if hears {
            "<p class=\"hint\">Hold the button, or the space bar while the text box is not in use, and speak. Your voice stays on this computer.</p>".to_owned()
        } else {
            format!(
                "<p class=\"hint\">To speak instead of writing, download a speech recognition model: <code>hf download {}</code></p>",
                ModelId::Small.repo_id()
            )
        },
    ));
    bench(app, id, project, None, stamped, &format!("Talk to {name}"), &sheet, &["talk.js"])
}

/// A character's bag on the shelf.
fn shelf_bag(entry: &Entry) -> String {
    let picture = if entry.has_picture {
        format!("<img class=\"bag-picture\" src=\"/c/{}/file/picture\" alt=\"\" loading=\"lazy\">", entry.id)
    } else {
        "<p class=\"bag-picture empty\">No picture yet</p>".to_owned()
    };
    let approved = entry.statuses.iter().filter(|(_, s)| *s == Status::Approved).count();
    let marks: String = entry
        .statuses
        .iter()
        .map(|(stage, status)| {
            let stamp = if *status == Status::Approved {
                "<span class=\"stamp small\" aria-hidden=\"true\">OK</span>"
            } else {
                ""
            };
            format!(
                "<li class=\"check {}\"><span class=\"check-name\">{}</span>{stamp}</li>",
                status_class(*status),
                stage.label()
            )
        })
        .collect();
    format!(
        "<li><a class=\"bag shelved\" href=\"/c/{id}\" aria-label=\"{name}, {approved} of 5 steps approved\">\n\
         <p class=\"bag-label\">Character</p><p class=\"bag-name\">{name}</p>\n{picture}\n\
         <ol class=\"checks compact\">{marks}</ol></a></li>\n",
        id = entry.id,
        name = esc(&entry.name),
    )
}

/// What Setup still has to finish, in a few words each.
pub fn setup_gaps(settings: &Settings, ready: &Readiness) -> Vec<&'static str> {
    let mut gaps = Vec::new();
    if ready.seethrough.is_err() {
        gaps.push("the layer splitter");
    }
    if !ready.llm_ready(settings) {
        gaps.push("a language model");
    }
    if !ready.has_voice(Checkpoint::VoiceDesign1_7B) || !ready.has_voice(settings.voice_base()) {
        gaps.push("the voice models");
    }
    gaps
}

/// The characters, and the form that makes a new one.
pub fn home(app: &App, problem: Option<&str>) -> String {
    let settings = app.settings();
    let ready = app.readiness(false);
    let library = app.library();
    let (entries, unreadable) = library.list();
    let mut body = String::from("<main class=\"desk\">\n");
    if let Some(problem) = problem {
        body.push_str(&slip(&format!("<p>{}</p>", esc(problem))));
    }
    if let Some(problem) = &settings.problem {
        body.push_str(&slip(&format!("<p>{}</p>", esc(problem))));
    }
    let gaps = setup_gaps(&settings, &ready);
    if !gaps.is_empty() {
        body.push_str(&slip(&format!(
            "<p>Not set up on this computer yet: {}.</p><p><a href=\"/setup\">Open Setup</a> to see what each needs.</p>",
            esc(&gaps.join(", "))
        )));
    }
    body.push_str("<h1>Characters</h1>\n");
    if entries.is_empty() {
        body.push_str("<p class=\"lead\">One picture becomes a character you can talk to: it is cut into layers, rigged to move, given a persona and a voice. You check each step before the next.</p>\n");
    }
    body.push_str("<ul class=\"shelf\">\n");
    for entry in &entries {
        body.push_str(&shelf_bag(entry));
    }
    body.push_str(
        "<li><form class=\"bag blank\" method=\"post\" action=\"/characters\" enctype=\"multipart/form-data\">\n\
         <p class=\"bag-label\">New character</p>\n\
         <p class=\"field\"><label for=\"new-name\">Name</label><input id=\"new-name\" name=\"name\" required maxlength=\"80\" autocomplete=\"off\"></p>\n\
         <p class=\"field\"><label for=\"new-picture\">Picture</label>\
         <input id=\"new-picture\" type=\"file\" name=\"picture\" accept=\"image/png,image/jpeg,image/webp\" required></p>\n\
         <p class=\"hint\">One character, facing front with open eyes. PNG, JPEG or WebP.</p>\n\
         <button class=\"primary\">Make the character</button>\n</form></li>\n</ul>\n",
    );
    for broken in &unreadable {
        body.push_str(&slip(&format!(
            "<p>The character in {} cannot be opened.</p><p class=\"why\">{}</p>",
            esc(&broken.root.display().to_string()),
            esc(&broken.why)
        )));
    }
    body.push_str(&format!(
        "<p class=\"hint\">Characters are kept in {}. <a href=\"/setup#characters\">Change the folder</a></p>\n</main>",
        esc(&library.dir.display().to_string())
    ));
    page("Characters", Place::Characters, &body, &[])
}

/// One row of Setup: a heading, whether it is ready, and its body.
fn setup_row(anchor: &str, title: &str, ok: Option<bool>, state: &str, body: &str) -> String {
    let (class, stamp) = match ok {
        Some(true) => ("approved", "<span class=\"stamp\" aria-hidden=\"true\">OK</span>"),
        Some(false) => ("missing", ""),
        // A setting, not something the machine has or lacks.
        None => ("", ""),
    };
    format!(
        "<section class=\"setup-row {class}\" id=\"{anchor}\">\n<h2>{title}</h2>\n{stamp}\n<p class=\"setup-state\">{state}</p>\n{body}</section>\n"
    )
}

/// What the machine has for each step, and the settings.
pub fn setup(app: &App, saved: Option<&str>, problem: Option<&str>) -> String {
    let settings = app.settings();
    let ready = app.readiness(false);
    let mut body = String::from("<main class=\"desk setup\">\n<h1>Setup</h1>\n");
    body.push_str("<p class=\"lead\">What this computer has for each step. Everything runs here: nothing is sent anywhere unless you choose an online language model.</p>\n");
    if let Some(problem) = problem {
        body.push_str(&slip(&format!("<p>{}</p>", esc(problem))));
    }
    if let Some(problem) = &settings.problem {
        body.push_str(&slip(&format!("<p>{}</p>", esc(problem))));
    }
    if let Some(saved) = saved {
        body.push_str(&format!("<p class=\"done\">{}</p>\n", esc(saved)));
    }
    for note in std::mem::take(&mut *app.adopted.lock().unwrap_or_else(|e| e.into_inner())) {
        body.push_str(&format!("<p class=\"done\">{}</p>\n", esc(&note)));
    }
    body.push_str("<form method=\"post\" action=\"/setup/look\"><button>Look again</button></form>\n");

    // The graphics card.
    let (gpu_ok, gpu_state) = match (&ready.gpu, ready.gpu_build.is_empty()) {
        (Some(gpu), false) => (true, format!("{}, {:.0} GB, {:.1} GB in use now.", esc(&gpu.name), f64::from(gpu.total_mib) / 1024.0, f64::from(gpu.used_mib) / 1024.0)),
        (Some(gpu), true) => (false, format!("{} is here, but this build of the app runs the voice on the processor. A build with the cuda feature uses it.", esc(&gpu.name))),
        (None, _) => (false, "No NVIDIA graphics card was found. The voice runs on the processor, slowly, and the layer split needs a card.".to_owned()),
    };
    body.push_str(&setup_row("gpu", "Graphics card", Some(gpu_ok), &gpu_state, ""));

    // The layer split.
    let (layers_ok, layers_state) = match &ready.seethrough {
        Ok(found) if found.own_python => {
            (true, format!("See-through is in {}.", esc(&found.dir.display().to_string())))
        }
        Ok(found) => (
            true,
            format!(
                "See-through is in {}. It has no Python environment of its own (.venv), so the system's python3 runs it.",
                esc(&found.dir.display().to_string())
            ),
        ),
        Err(why) => (false, format!("{}.", esc(why))),
    };
    let layers_form = format!(
        "<form method=\"post\" action=\"/setup/layers\" class=\"row\"><label for=\"seethrough\">See-through folder</label>\
         <input id=\"seethrough\" name=\"seethrough_dir\" value=\"{}\" placeholder=\"found by itself when left empty\">\
         <button>Save</button></form>\n\
         <p class=\"hint\">See-through cuts the picture into layers. Get it with: <code>git clone https://github.com/shitagaki-lab/see-through</code>, then follow its README to install.</p>\n",
        esc(&settings.seethrough_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default())
    );
    body.push_str(&setup_row("layers", "Layer split", Some(layers_ok), &layers_state, &layers_form));

    // The language model.
    let llm_ok = ready.llm_ready(&settings);
    let is_local = settings.llm.is_local();
    let local_status = app.local.status();
    let llm_state = match &ready.llm {
        _ if is_local => local_span(&local_status),
        None => "No language model is chosen yet.".to_owned(),
        Some(Err(why)) => format!("The server at {} does not answer: {}.", esc(&settings.llm.base_url), esc(why)),
        Some(Ok(models)) if llm_ok => {
            let others = match models.len().saturating_sub(1) {
                0 => String::new(),
                1 => " It has 1 other model.".to_owned(),
                n => format!(" It has {n} other models."),
            };
            format!("{} answers and has {}.{others}", esc(&settings.llm.base_url), esc(&settings.llm.model))
        }
        Some(Ok(_)) if settings.llm.model.trim().is_empty() => {
            format!("{} answers. Choose one of its models.", esc(&settings.llm.base_url))
        }
        Some(Ok(_)) => {
            format!("{} answers, but has no model named {}.", esc(&settings.llm.base_url), esc(&settings.llm.model))
        }
    };
    let servers: String = ready
        .servers
        .iter()
        .map(|s| format!("<option value=\"{}\">{}</option>", esc(&s.base_url), esc(&s.name)))
        .collect();
    let chosen_models: Vec<String> = match &ready.llm {
        Some(Ok(models)) if !is_local => models.clone(),
        _ => ready
            .servers
            .iter()
            .find(|s| s.base_url == settings.llm.base_url)
            .map(|s| s.models.clone())
            .unwrap_or_default(),
    };
    // A text field that completes from the server's models: the list is
    // the chosen server's here, and the page's script asks again when the
    // address or the key changes.
    let model_options: String = chosen_models
        .iter()
        .map(|model| {
            let reads = if crate::detect::looks_like_vision(model) { " label=\"reads pictures\"" } else { "" };
            format!("<option value=\"{}\"{reads}>", esc(model))
        })
        .collect();
    let model_picks: String = chosen_models
        .iter()
        .map(|model| format!("<button type=\"button\" class=\"pick\">{}</button>", esc(model)))
        .collect();
    let found = if ready.servers.is_empty() && llm_ok && !is_local {
        // The chosen server is elsewhere and answers: nothing to start.
        String::new()
    } else if ready.servers.is_empty() {
        "<p class=\"hint\">No server answers on this computer now. Start one (Ollama, LM Studio, llama.cpp or vLLM) with a model that reads pictures, then look again.</p>".to_owned()
    } else {
        let list: Vec<String> =
            ready.servers.iter().map(|s| format!("{} at {}", esc(&s.name), esc(&s.base_url))).collect();
        format!("<p class=\"hint\">Answering on this computer now: {}.</p>", list.join(", "))
    };
    // Where the key comes from, in the user's words.
    let key_name = settings.llm.api_key_env.trim();
    let keys_file = settings.keys_path().map(|p| p.display().to_string()).unwrap_or_default();
    let key_saved = !key_name.is_empty() && settings.saved_key(key_name).is_some();
    let key_state = if key_saved {
        format!(
            "<p class=\"hint\">A key is saved as <code>{}</code> in {}, which only you can read. \
             <button class=\"quiet\" name=\"forget\" value=\"key\">Forget the key</button></p>",
            esc(key_name),
            esc(&keys_file)
        )
    } else if key_name.is_empty() {
        String::new()
    } else if crate::detect::api_key(&settings).is_some() {
        format!("<p class=\"hint\">The key is read from the variable <code>{}</code>, which is set.</p>", esc(key_name))
    } else {
        format!(
            "<p class=\"hint\">The variable <code>{}</code> is not set where the app was started: paste the key above, or set it and start the app again.</p>",
            esc(key_name)
        )
    };
    // The model the app runs itself.
    let fitting = local::suggested_for(ready.gpu.as_ref().map(|gpu| gpu.total_mib));
    let suggested_options: String =
        local::SUGGESTED.iter().map(|(name, size)| format!("<option value=\"{name}\" label=\"{size}\">")).collect();
    let suggested_picks: String = local::SUGGESTED
        .iter()
        .map(|(name, size)| {
            let fits = if *name == fitting { ", fits this computer" } else { "" };
            format!("<span><button type=\"button\" class=\"pick\">{name}</button> {size}{fits}</span>")
        })
        .collect();
    let llama_state = match &ready.llama {
        Ok(_) => String::new(),
        Err(why) => format!(
            "<p class=\"hint lack\">{}. It is part of llama.cpp: unpack a release from \
             <code>https://github.com/ggml-org/llama.cpp/releases</code> (or <code>brew install llama.cpp</code>), \
             then write here where <code>llama-server</code> is.</p>",
            esc(&why.replacen("llama-server", "The program llama-server", 1))
        ),
    };
    let local_buttons = match &local_status {
        _ if !is_local => "",
        local::Status::Starting { .. } | local::Status::Ready { .. } => {
            "<button class=\"quiet\" formaction=\"/setup/local-stop\">Stop the model</button>"
        }
        _ if ready.llama.is_ok() => {
            "<button class=\"quiet\" formaction=\"/setup/local-start\">Start the model</button>"
        }
        _ => "",
    };
    // A new user, with no server chosen or found: a model run here, with
    // the model to start with and the program found already written in.
    let offer_local = is_local || (settings.llm.source.trim().is_empty() && settings.llm.base_url.trim().is_empty());
    let checked = |local: bool| if local == offer_local { " checked" } else { "" };
    let local_model = match settings.llm.local_model.trim() {
        "" => fitting.to_owned(),
        chosen => chosen.to_owned(),
    };
    let llama_path = match (settings.llm.llama_server.trim(), &ready.llama) {
        ("", Ok(program)) => program.path.display().to_string(),
        (written, _) => written.to_owned(),
    };
    let llm_form = format!(
        "<form method=\"post\" action=\"/setup/llm\" class=\"stack\" data-llm>\
         <fieldset class=\"source\"><legend>Where the model runs</legend>\
         <label><input type=\"radio\" name=\"source\" value=\"local\"{local_checked}> On this computer \
         <small>a model from Hugging Face, which the app downloads and runs</small></label>\
         <label><input type=\"radio\" name=\"source\" value=\"api\"{api_checked}> On a server \
         <small>Ollama, LM Studio and the like, or an online service with a key</small></label></fieldset>\n\
         <div class=\"when-local\">\
         <p class=\"field\"><label for=\"local-model\">Model <small>one that reads pictures, in GGUF form: its name on Hugging Face, or the path of a .gguf file</small></label>\
         <input id=\"local-model\" name=\"local_model\" value=\"{local_model}\" list=\"hf-models\" placeholder=\"{first}\" autocomplete=\"off\">\
         <datalist id=\"hf-models\">{suggested_options}</datalist>\
         <span class=\"picks\" data-hf data-fills=\"local-model\" aria-live=\"polite\">{suggested_picks}</span></p>\
         <p class=\"field\"><label for=\"llama-server\">llama-server <small>the program that runs the model</small></label>\
         <input id=\"llama-server\" name=\"llama_server\" value=\"{llama}\" placeholder=\"where llama-server is\"></p>\
         {llama_state}\
         <p class=\"hint\">Saving starts the model. A first start downloads it (several GB); it is stopped while the picture is split or a voice is designed, and started again when it is needed.</p>\
         </div>\n\
         <div class=\"when-api\">\
         <p class=\"field\"><label for=\"llm-url\">Server address</label>\
         <input id=\"llm-url\" name=\"base_url\" value=\"{url}\" list=\"llm-servers\" placeholder=\"http://127.0.0.1:11434/v1\">\
         <datalist id=\"llm-servers\">{servers}</datalist></p>\
         <p class=\"field\"><label for=\"llm-model\">Model <small>one that reads pictures</small></label>\
         <input id=\"llm-model\" name=\"model\" value=\"{model}\" list=\"llm-models\" placeholder=\"qwen2.5vl:7b\" autocomplete=\"off\">\
         <datalist id=\"llm-models\">{model_options}</datalist>\
         <span class=\"picks\" data-models data-fills=\"llm-model\" aria-live=\"polite\">{model_picks}</span></p>\
         <p class=\"field\"><label for=\"llm-key\">API key <small>only for online servers</small></label>\
         <input id=\"llm-key\" name=\"api_key\" type=\"password\" autocomplete=\"off\" placeholder=\"{key_hint}\"></p>\
         <p class=\"field\"><label for=\"llm-key-env\">Key's variable <small>the name the key is saved under, or of a variable that already holds it</small></label>\
         <input id=\"llm-key-env\" name=\"api_key_env\" value=\"{key}\" placeholder=\"{default_name}\" autocomplete=\"off\"></p>\
         {key_state}{found}\
         <p class=\"hint\">A key you paste is saved on this computer only{keys_place}, and is sent only to the server above.</p>\
         </div>\n\
         <p class=\"actions\"><button>Save</button> {local_buttons}</p></form>\n\
         <p class=\"hint\">The model drafts the persona from the picture and writes the replies when you talk.</p>\n",
        local_checked = checked(true),
        api_checked = checked(false),
        local_model = esc(&local_model),
        first = fitting,
        llama = esc(&llama_path),
        url = esc(&settings.llm.base_url),
        model = esc(&settings.llm.model),
        key = esc(&settings.llm.api_key_env),
        key_hint = if key_saved { "saved; paste another to replace it" } else { "" },
        default_name = crate::settings::DEFAULT_KEY_ENV,
        keys_place = if keys_file.is_empty() || key_saved {
            String::new()
        } else {
            format!(" (in {}, which only you can read)", esc(&keys_file))
        },
    );
    body.push_str(&setup_row("llm", "Language model", Some(llm_ok), &llm_state, &llm_form));

    // The voice.
    let base = settings.voice_base();
    let voice_ok = ready.has_voice(Checkpoint::VoiceDesign1_7B) && ready.has_voice(base);
    let mut voice_list = String::from("<ul class=\"models\">\n");
    for (checkpoint, present) in &ready.voice {
        let role = match checkpoint {
            Checkpoint::VoiceDesign1_7B => "designs a voice",
            Checkpoint::Base0_6B => "speaks, fast",
            Checkpoint::Base1_7B => "speaks, closer to the designed voice",
        };
        voice_list.push_str(&if *present {
            format!("<li class=\"have\">{} <small>{role}, downloaded</small></li>\n", esc(checkpoint.repo_id()))
        } else {
            format!(
                "<li class=\"lack\">{0} <small>{role}</small> <code>hf download {0}</code></li>\n",
                esc(checkpoint.repo_id())
            )
        });
    }
    voice_list.push_str("</ul>\n");
    let device = settings.voice_device.trim();
    let option = |value: &str, label: &str, chosen: &str| {
        format!("<option value=\"{value}\"{}>{label}</option>", if value == chosen { " selected" } else { "" })
    };
    let device = if device.is_empty() { "auto" } else { device };
    let base_code = if base == Checkpoint::Base1_7B { "1.7b" } else { "0.6b" };
    let voice_form = format!(
        "{voice_list}<form method=\"post\" action=\"/setup/voice\" class=\"stack\">\
         <p class=\"field\"><label for=\"voice-base\">Model that speaks</label><select id=\"voice-base\" name=\"voice_base\">{}{}</select></p>\
         <p class=\"field\"><label for=\"voice-device\">Runs on</label><select id=\"voice-device\" name=\"voice_device\">{}{}{}</select></p>\
         <button>Save</button></form>\n",
        option("0.6b", "0.6B: fast", base_code),
        option("1.7b", "1.7B: closer to the designed voice, slower", base_code),
        option("auto", "The graphics card when it has room, else the processor", device),
        option("gpu", "The graphics card", device),
        option("cpu", "The processor", device),
    );
    let voice_state = if voice_ok {
        "The models that design and speak a voice are downloaded."
    } else {
        "Download the models marked below, then look again."
    };
    body.push_str(&setup_row("voice", "Voice", Some(voice_ok), voice_state, &voice_form));

    // Hearing.
    let ears_ok = ready.can_hear();
    let mut ears_list = String::from("<ul class=\"models\">\n");
    for (model, present) in &ready.ears {
        let role = match model {
            ModelId::Small => "fast on a processor",
            ModelId::LargeV3Turbo => "more exact, wants a graphics card",
            ModelId::KotobaV2 => "Japanese, wants a graphics card",
        };
        ears_list.push_str(&if *present {
            format!("<li class=\"have\">{} <small>{role}, downloaded</small></li>\n", esc(model.repo_id()))
        } else {
            format!(
                "<li class=\"lack\">{0} <small>{role}</small> <code>hf download {0}</code></li>\n",
                esc(model.repo_id())
            )
        });
    }
    ears_list.push_str("</ul>\n");
    let ears_state = if ears_ok {
        "You can speak to a character: speech recognition is downloaded."
    } else {
        "Optional. Without it you write to a character instead of speaking."
    };
    body.push_str(&setup_row("ears", "Speech recognition", Some(ears_ok), ears_state, &ears_list));

    // The player.
    let player_state = match &app.player {
        Some(dir) => format!("The player's files are in {}.", esc(&dir.display().to_string())),
        None => "The player is not built, so characters cannot be shown moving. In the source folder: <code>cd crates/vts-studio &amp;&amp; trunk build --release</code>, then start the app again.".to_owned(),
    };
    body.push_str(&setup_row("player", "Player", Some(app.player.is_some()), &player_state, ""));

    // Where characters are kept.
    let characters_form = format!(
        "<form method=\"post\" action=\"/setup/characters\" class=\"row\"><label for=\"characters-dir\">Folder</label>\
         <input id=\"characters-dir\" name=\"characters_dir\" value=\"{}\"><button>Save</button></form>\n\
         <form method=\"post\" action=\"/setup/open\" class=\"row\"><label for=\"open-dir\">Open a character kept elsewhere</label>\
         <input id=\"open-dir\" name=\"folder\" placeholder=\"/home/me/characters/luna\" required><button>Open</button></form>\n",
        esc(&settings.characters_dir().display().to_string())
    );
    body.push_str(&setup_row(
        "characters",
        "Characters folder",
        None,
        "Each character is a folder of plain files: the picture, the layers, the model, the card, the voice.",
        &characters_form,
    ));
    body.push_str("</main>");
    page("Setup", Place::Setup, &body, &["setup.js"])
}

/// A page for something that went wrong, with a way back.
pub fn problem(title: &str, message: &str) -> String {
    let body = format!(
        "<main class=\"desk\">\n<h1>{}</h1>\n{}<p><a href=\"/\">Back to the characters</a></p>\n</main>",
        esc(title),
        slip(&format!("<p>{}</p>", esc(message)))
    );
    page(title, Place::Characters, &body, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_are_listed_in_drawing_order_without_the_preview() {
        let dir = std::env::temp_dir().join(format!("vts-web-pages-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in [
            "body.png",
            "preview.png",
            "mouth.png",
            "eye_L.png",
            "face.png",
            "mapping.json",
            "zzz.png",
            "hair_front.png",
        ] {
            std::fs::write(dir.join(name), "").unwrap();
        }
        assert_eq!(layer_files(&dir), ["face.png", "eye_L.png", "mouth.png", "hair_front.png", "body.png", "zzz.png"]);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(clock(125.9), "2:05");
        assert_eq!(clock(-1.0), "0:00");
    }

    #[test]
    fn a_job_strip_escapes_what_a_program_printed() {
        let running = Running {
            character: "ab".into(),
            label: "Split <the> picture".into(),
            line: "<script>alert(1)</script>".into(),
            seconds: 61.0,
            stopping: false,
        };
        let html = job_strip("ab", &running, "/c/ab/layers");
        assert!(
            html.contains("Split &lt;the&gt; picture") && html.contains("&lt;script&gt;") && !html.contains("<script>")
        );
        assert!(
            html.contains(">1:01</span>")
                && html.contains("action=\"/job/stop\"")
                && html.contains("value=\"/c/ab/layers\"")
        );
        let other = job_strip("cd", &running, "/c/cd/rig");
        assert!(other.contains("Busy with another character") && other.contains("href=\"/c/ab\""));
        let stopping = job_strip("ab", &Running { stopping: true, ..running }, "/c/ab/layers");
        assert!(stopping.contains("Stopping") && !stopping.contains("/job/stop"));
    }

    #[test]
    fn the_checks_show_each_state_and_press_the_new_stamp() {
        let statuses = [
            (Stage::Picture, Status::Approved),
            (Stage::Layers, Status::Approved),
            (Stage::Rig, Status::Stale),
            (Stage::Persona, Status::Ready),
            (Stage::Voice, Status::Pending),
        ];
        let dates = ["2026-12-04".to_owned(), String::new(), String::new(), String::new(), String::new()];
        let html = checks("ab", &statuses, &dates, Some(Stage::Rig), Some(Stage::Layers));
        assert_eq!(html.matches("class=\"stamp").count(), 2);
        assert_eq!(html.matches("class=\"stamp pressed\"").count(), 1);
        assert!(html.contains("approved, 2026-12-04</span>"));
        assert!(html.contains("<a href=\"/c/ab/rig\" aria-current=\"step\">") && html.contains(">out of date</span>"));
        assert!(html.contains("<li class=\"check pending\"><a href=\"/c/ab/voice\">"));
    }
}

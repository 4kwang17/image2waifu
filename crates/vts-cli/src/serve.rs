//! `vts serve`: the app in the browser. Starts the local server, opens
//! its first page and serves until stopped (`docs/design/web.md`).

use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use clap::Args;
use vts_web::{DEFAULT_PORT, Settings, Web};

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// The port to listen on, on this machine only (0: any free port).
    #[arg(long, default_value_t = DEFAULT_PORT)]
    pub port: u16,
    /// Keep characters in this folder (saved as the app's setting).
    #[arg(long, value_name = "DIR")]
    pub dir: Option<PathBuf>,
    /// The player's files (the web build of vts-studio), when they are
    /// not beside the program or in the source checkout.
    #[arg(long, value_name = "DIR", env = "VTS_PLAYER_DIR")]
    pub player: Option<PathBuf>,
    /// Do not open the browser.
    #[arg(long)]
    pub no_open: bool,
}

pub fn run(args: &ServeArgs) -> Result<()> {
    // The ports of things this is often run beside (a web server, an LLM
    // server) are never taken by a typo.
    if matches!(args.port, 80 | 443 | 8080 | 8081) {
        bail!("port {} is left to other servers: choose another (the default is {DEFAULT_PORT})", args.port);
    }
    if let Some(player) = &args.player
        && !player.join("index.html").is_file()
    {
        bail!("{} holds no player (no index.html): build it with trunk in crates/vts-studio", player.display());
    }
    let settings = Settings::load();
    if let Some(problem) = &settings.problem {
        eprintln!("warning: {problem}");
    }
    let web = Web::bind(args.port, settings, args.player.as_deref())?;
    if let Some(dir) = &args.dir {
        let dir = std::path::absolute(dir)?;
        web.app().update_settings(|s| s.characters_dir = Some(dir))?;
    }
    let url = web.url();
    println!("image2waifu is at {url}");
    println!("Characters are kept in {}", web.app().library().dir.display());
    if web.app().player.is_none() {
        println!("The player is not built: characters will not be shown moving (see Setup in the app).");
    }
    println!("Press Ctrl+C to stop.");
    if !args.no_open {
        open(&url);
    }
    web.run();
    Ok(())
}

/// Opens `url` in the user's browser; when that fails the address printed
/// above is what the user has.
fn open(url: &str) {
    let mut command = if cfg!(target_os = "macos") {
        Command::new("open")
    } else if cfg!(windows) {
        let mut command = Command::new("cmd");
        command.args(["/C", "start", ""]);
        command
    } else {
        Command::new("xdg-open")
    };
    let spawned = command.arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    match spawned {
        // Reaped off the main thread, so no zombie waits for the app's end.
        Ok(mut child) => drop(std::thread::spawn(move || child.wait())),
        Err(_) => println!("Open {url} in your browser."),
    }
}

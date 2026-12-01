//! Maps a See-through output directory onto a layer set like `vts layers
//! from-seethrough`, without the CLI: `cargo run -p vts-layers --release
//! --example from_seethrough -- <see-through-output> <out-dir> [width]`.
//! Writes `<role>.png`, `preview.png` and `mapping.json` into the out dir.

use std::error::Error;
use std::path::PathBuf;

use vts_layers::seethrough;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [src, out, rest @ ..] = args.as_slice() else {
        return Err("usage: from_seethrough <see-through-output> <out-dir> [width]".into());
    };
    let width = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(seethrough::DEFAULT_WIDTH);
    let out = PathBuf::from(out);
    let (set, report) = seethrough::map_dir(&PathBuf::from(src), seethrough::Options { width })?;
    set.save_dir(&out)?;
    set.flatten().save(out.join("preview.png"))?;
    std::fs::write(out.join("mapping.json"), serde_json::to_string_pretty(&report)?)?;
    println!("{} layers, {}x{} px -> {}", set.len(), set.width(), set.height(), out.display());
    println!("roles:   {}", report.roles.join(" "));
    for (label, lines) in [("skipped", &report.skipped), ("dropped", &report.dropped), ("cleaned", &report.cleaned)] {
        for line in lines {
            println!("{label}: {line}");
        }
    }
    Ok(())
}

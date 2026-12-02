//! Prints the synthetic vowel templates and, given a folder with
//! vowel-{a,i,u,e,o}.wav, the templates measured on them (for tuning).
use vts_live::lipsync::VowelProfile;

fn main() {
    let show = |name: &str, p: &VowelProfile| {
        println!("{name}");
        for (v, t) in "aiueo".chars().zip(&p.templates) {
            let row: Vec<String> = t.iter().map(|x| format!("{x:6.1}")).collect();
            println!("  {v} {}", row.join(""));
        }
    };
    show("synthetic", &VowelProfile::synthetic(24_000));
    if let Some(dir) = std::env::args().nth(1) {
        let clips: Vec<(char, Vec<f32>)> = "aiueo"
            .chars()
            .map(|v| (v, vts_voice::Audio::read_wav(format!("{dir}/vowel-{v}.wav")).unwrap().samples))
            .collect();
        let refs: Vec<(char, &[f32])> = clips.iter().map(|(v, c)| (*v, c.as_slice())).collect();
        show("measured", &VowelProfile::calibrate(24_000, &refs).unwrap());
    }
}

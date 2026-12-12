//! Training Lab logic: metrics.jsonl parsing, tailing, aggregation, demo generator.

use std::io::Write;
use std::path::PathBuf;

use voxmorph::gui::lab::demo;
use voxmorph::gui::lab::metrics::{
    EventKind, LineSplitter, RunData, Trend, ema, eta, fmt_duration, higher_is_better, steps_per_sec, trend,
};
use voxmorph::gui::lab::models;
use voxmorph::gui::lab::process::split_args;
use voxmorph::gui::lab::tail::{TailMsg, TailState};

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("voxmorph_lab_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const DOC_EXAMPLE: &str = r#"{"t": 1765580000.1, "step": 100, "epoch": 0, "lr": 0.0003, "loss": {"total": 1.23, "mel": 0.9, "adv": 0.2}}
{"t": 1765580100.4, "step": 500, "epoch": 1, "val": {"mel": 0.81, "cer": 0.21, "spk_sim": 0.74}}
{"t": 1765580101.0, "step": 500, "event": "checkpoint", "path": "ckpt/step_500.pt"}
{"t": 1765580999.0, "step": 12000, "event": "export", "path": "export/voice.vxm"}
{"t": 1765581000.0, "step": 12000, "event": "done"}
"#;

#[test]
fn parses_documented_example() {
    let mut d = RunData::new();
    assert_eq!(d.push_lines(DOC_EXAMPLE.lines()), 0);
    assert_eq!(d.lines, 5);
    assert_eq!(d.loss.keys().cloned().collect::<Vec<_>>(), ["adv", "mel", "total"]);
    assert_eq!(d.val.len(), 3);
    assert_eq!(d.lr.points.len(), 1);
    assert_eq!(d.events.len(), 3);
    assert_eq!(d.events[0].kind, EventKind::Checkpoint);
    assert_eq!(d.events[0].path.as_deref(), Some("ckpt/step_500.pt"));
    assert_eq!(d.exports().count(), 1);
    assert!(d.is_done());
    assert_eq!(d.segment, 0);
    assert_eq!(d.last_step, Some(12000.0));
    assert!((d.elapsed().unwrap() - 999.9).abs() < 1e-6);
    assert_eq!(d.epoch, Some(1.0));
}

#[test]
fn splitter_handles_partial_lines_and_crlf() {
    let mut s = LineSplitter::default();
    assert!(s.feed(b"{\"step\": 1, ").is_empty());
    assert!(s.pending() > 0);
    let l = s.feed(b"\"t\": 2}\r\n{\"step\"");
    assert_eq!(l, vec!["{\"step\": 1, \"t\": 2}".to_string()]);
    let l = s.feed(b": 2}\n\n");
    assert_eq!(l, vec!["{\"step\": 2}".to_string(), String::new()]);
    assert_eq!(s.pending(), 0);
}

#[test]
fn garbage_lines_are_counted_not_fatal() {
    let mut d = RunData::new();
    let lines = [
        r#"{"t": 1, "step": 1, "loss": {"total": 2.0}}"#,
        "not json at all",
        r#"[1, 2, 3]"#,
        r#"{"t": 2, "loss": {"total": 1.0}}"#, // no step
        "",
        "   ",
        r#"{"t": 3, "step": 3, "loss": {"total": 1.5, "weird": "abc", "s": "0.5"}}"#,
        r#"{"t": 4, "step": "4", "loss": 1.25}"#,
    ];
    let bad = d.push_lines(lines);
    assert_eq!(bad, 3);
    assert_eq!(d.bad_lines, 3);
    assert_eq!(d.lines, 3);
    assert!(d.last_bad.as_deref().unwrap().contains("step"));
    let total: Vec<f64> = d.loss["total"].points.iter().map(|p| p.v).collect();
    assert_eq!(total, [2.0, 1.5, 1.25]);
    // non-numeric values are skipped, numeric strings accepted
    assert!(!d.loss.contains_key("weird"));
    assert_eq!(d.loss["s"].points[0].v, 0.5);
}

#[test]
fn restart_starts_new_segment() {
    let mut d = RunData::new();
    for (t, s) in [(0.0, 0), (10.0, 100), (20.0, 200), (30.0, 300)] {
        d.push_line(&format!(r#"{{"t": {t}, "step": {s}, "loss": {{"total": 1.0}}}}"#)).unwrap();
    }
    assert_eq!(d.segment, 0);
    // resumed from the checkpoint at 200 -> step goes backwards
    d.push_line(r#"{"t": 100, "step": 200, "event": "start", "config": {"steps": 1000}}"#).unwrap();
    assert_eq!(d.segment, 1);
    d.push_line(r#"{"t": 110, "step": 250, "loss": {"total": 0.9}}"#).unwrap();
    d.push_line(r#"{"t": 120, "step": 300, "loss": {"total": 0.8}}"#).unwrap();
    let s = &d.loss["total"];
    assert_eq!(s.segment(0).count(), 4);
    assert_eq!(s.segment(1).count(), 2);
    // rate only from the current segment: 100 steps / 20 s (not polluted by the gap)
    assert!((d.steps_per_sec().unwrap() - 100.0 / 20.0).abs() < 1e-9);
    assert_eq!(d.total_steps(), Some(1000.0));
    assert!((d.eta_secs().unwrap() - 700.0 / 5.0).abs() < 1e-9);
    // a fresh `start` at the same step also counts as a restart
    d.push_line(r#"{"t": 130, "step": 300, "event": "start"}"#).unwrap();
    assert_eq!(d.segment, 2);
    // config of the latest start event with config is kept
    assert_eq!(d.total_steps(), Some(1000.0));
}

#[test]
fn events_errors_and_done() {
    let mut d = RunData::new();
    d.push_line(r#"{"t": 0, "step": 0, "event": "start", "config": {"train": {"max_steps": 500}}}"#).unwrap();
    d.push_line(r#"{"t": 5, "step": 50, "event": "error", "message": "CUDA out of memory"}"#).unwrap();
    d.push_line(r#"{"t": 6, "step": 50, "event": "custom_thing"}"#).unwrap();
    assert_eq!(d.total_steps(), Some(500.0));
    let errs: Vec<_> = d.errors().collect();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].message.as_deref(), Some("CUDA out of memory"));
    assert_eq!(d.events[2].kind, EventKind::Other);
    assert_eq!(d.last_event().unwrap().name, "custom_thing");
    assert!(!d.is_done());
    assert!(d.events[1].describe().contains("CUDA"));
}

#[test]
fn eta_and_rate_math() {
    assert_eq!(eta(250.0, 1000.0, 5.0), Some(150.0));
    assert_eq!(eta(1200.0, 1000.0, 5.0), Some(0.0));
    assert_eq!(eta(0.0, 1000.0, 0.0), None);
    // rate over a trailing window: 10 steps/s recently, 1 step/s long ago
    let mut p = vec![];
    for i in 0..100 {
        p.push((i as f64, i as f64)); // 1 step/s for 100 s
    }
    for i in 1..=30 {
        p.push((99.0 + i as f64, 99.0 + 10.0 * i as f64)); // then 10 steps/s for 30 s
    }
    let r = steps_per_sec(&p, 20.0).unwrap();
    assert!((r - 10.0).abs() < 1e-9, "{r}");
    assert!(steps_per_sec(&p[..1], 20.0).is_none());
    // done -> ETA 0
    let mut d = RunData::new();
    d.push_lines(DOC_EXAMPLE.lines());
    assert!(d.eta_secs().is_none(), "no config, no total");
    assert_eq!(fmt_duration(3725.0), "1h 02m");
    assert_eq!(fmt_duration(75.0), "1m 15s");
    assert_eq!(fmt_duration(9.4), "9s");
}

#[test]
fn ema_smoothing() {
    let v = [1.0, 1.0, 1.0, 1.0];
    assert_eq!(ema(&v, 0.9), v.to_vec()); // debiased: constant stays constant
    assert_eq!(ema(&[3.0, 5.0], 0.0), vec![3.0, 5.0]);
    let s = ema(&[0.0, 10.0, 10.0, 10.0, 10.0], 0.5);
    assert_eq!(s[0], 0.0);
    assert!(s.windows(2).all(|w| w[1] >= w[0]));
    assert!(s[4] < 10.0 && s[4] > 8.0);
    // NaN does not poison the rest
    let s = ema(&[1.0, f64::NAN, 1.0], 0.5);
    assert!(s.iter().all(|x| x.is_finite()));
}

#[test]
fn best_and_trend() {
    let mut d = RunData::new();
    let vals = [0.9, 0.7, 0.55, 0.6, 0.65];
    for (i, v) in vals.iter().enumerate() {
        d.push_line(&format!(
            r#"{{"t": {i}, "step": {}, "val": {{"mel": {v}, "spk_sim": {v}}}}}"#,
            (i + 1) * 100
        ))
        .unwrap();
    }
    assert_eq!(d.val["mel"].best(false), Some((300.0, 0.55)));
    assert_eq!(d.val["spk_sim"].best(true), Some((100.0, 0.9)));
    assert!(higher_is_better("spk_sim"));
    assert!(higher_is_better("acc"));
    assert!(!higher_is_better("mel"));
    assert!(!higher_is_better("cer"));

    let down: Vec<(f64, f64)> = (0..30).map(|i| (i as f64, 2.0 - i as f64 * 0.05)).collect();
    let flat: Vec<(f64, f64)> =
        (0..30).map(|i| (i as f64, 1.0 + if i % 2 == 0 { 0.001 } else { -0.001 })).collect();
    let up: Vec<(f64, f64)> = (0..30).map(|i| (i as f64, 1.0 + i as f64 * 0.05)).collect();
    assert_eq!(trend(&down, 20, false, 0.02), Trend::Improving);
    assert_eq!(trend(&down, 20, true, 0.02), Trend::Worsening);
    assert_eq!(trend(&flat, 20, false, 0.02), Trend::Plateau);
    assert_eq!(trend(&up, 20, false, 0.02), Trend::Worsening);
    assert_eq!(trend(&up, 20, true, 0.02), Trend::Improving);
    assert_eq!(trend(&up[..3], 20, true, 0.02), Trend::Unknown);
}

#[test]
fn tail_state_follows_growth_partial_writes_and_truncation() {
    let dir = tmp_dir("tail");
    let path = dir.join("metrics.jsonl");
    let mut st = TailState::default();
    assert_eq!(st.poll(&path), vec![TailMsg::Missing]);
    assert!(st.poll(&path).is_empty(), "Missing is reported once");

    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
    f.write_all(b"{\"t\": 1, \"step\": 1}\n{\"t\": 2, \"st").unwrap();
    f.flush().unwrap();
    assert_eq!(st.poll(&path), vec![TailMsg::Lines(vec![r#"{"t": 1, "step": 1}"#.into()])]);
    assert!(st.poll(&path).is_empty());
    writeln!(f, "ep\": 2}}").unwrap();
    f.flush().unwrap();
    assert_eq!(st.poll(&path), vec![TailMsg::Lines(vec![r#"{"t": 2, "step": 2}"#.into()])]);
    drop(f);

    // Truncate and rewrite (training restarted with a fresh log).
    std::fs::write(&path, "{\"t\": 9, \"step\": 0}\n").unwrap();
    let msgs = st.poll(&path);
    assert_eq!(msgs[0], TailMsg::Reset);
    assert_eq!(msgs[1], TailMsg::Lines(vec![r#"{"t": 9, "step": 0}"#.into()]));

    // Deleted, then recreated with more content than the old offset: read from the top.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(st.poll(&path), vec![TailMsg::Missing]);
    let big: String = (0..20).map(|i| format!("{{\"t\": {i}, \"step\": {i}}}\n")).collect();
    std::fs::write(&path, &big).unwrap();
    match &st.poll(&path)[..] {
        [TailMsg::Lines(l)] => {
            assert_eq!(l.len(), 20);
            assert_eq!(l[0], r#"{"t": 0, "step": 0}"#);
        }
        other => panic!("unexpected {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tailer_thread_delivers_lines() {
    let dir = tmp_dir("tailer");
    let path = dir.join("metrics.jsonl");
    std::fs::write(&path, DOC_EXAMPLE).unwrap();
    let t = voxmorph::gui::lab::tail::Tailer::spawn(path, || {});
    let mut d = RunData::new();
    let start = std::time::Instant::now();
    while d.lines < 5 && start.elapsed().as_secs() < 5 {
        for m in t.drain() {
            if let TailMsg::Lines(l) = m {
                d.push_lines(l);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(d.lines, 5);
    drop(t);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn demo_generator_is_realistic_and_parses() {
    let lines = demo::demo_lines(12000, 12000, 1.765e9);
    let mut d = RunData::new();
    assert_eq!(d.push_lines(&lines), 0);
    assert_eq!(d.total_steps(), Some(12000.0));
    assert!(d.is_done());
    assert_eq!(d.segment, 0);
    assert!(d.loss.contains_key("mel") && d.loss.contains_key("total"));
    assert_eq!(d.val["mel"].points.len(), 24);
    assert_eq!(d.events.iter().filter(|e| e.kind == EventKind::Checkpoint).count(), 6);
    assert_eq!(d.exports().count(), 3);
    // losses go down, similarity goes up
    let mel = &d.loss["mel"].points;
    assert!(mel.last().unwrap().v < mel[0].v * 0.5);
    let sim = &d.val["spk_sim"].points;
    assert!(sim.last().unwrap().v > sim[0].v);
    // speed is ~4 steps/s
    let r = d.steps_per_sec().unwrap();
    assert!(r > 2.0 && r < 6.0, "{r}");
    // deterministic
    assert_eq!(lines, demo::demo_lines(12000, 12000, 1.765e9));
    // partial run: ETA available
    let mut p = RunData::new();
    p.push_lines(demo::demo_lines(12000, 6000, 1.765e9));
    assert!(!p.is_done());
    let eta = p.eta_secs().unwrap();
    assert!(eta > 600.0 && eta < 3000.0, "{eta}");
}

#[test]
fn demo_run_models_are_listed_with_meta() {
    let dir = tmp_dir("models");
    let metrics = demo::write_demo_run(&dir, 12000, 8400, 1.765e9).unwrap();
    let mut d = RunData::new();
    d.push_lines(std::fs::read_to_string(&metrics).unwrap().lines());
    let mut ex: Vec<(f64, String)> = d.exports().map(|e| (e.step, e.path.clone().unwrap())).collect();
    ex.push((9000.0, "export/remote_only.vxm".into())); // announced but not synced
    let m = models::collect(&dir, &ex);
    assert_eq!(m.len(), 3);
    assert!(m[0].exists && m[1].exists && !m[2].exists);
    assert_eq!(m[0].step, Some(4000.0));
    assert_eq!(m[1].title(), "My voice (step 8000)");
    assert!(m[1].summary().contains("16 kHz"));
    assert!(m[2].meta.is_err());
    // a stray file in export/ is picked up too
    demo::write_fake_vxm(&dir.join("export/extra.vxm"), "Extra", 1).unwrap();
    let m = models::collect(&dir, &ex);
    assert_eq!(m.len(), 4);
    assert!(m.iter().any(|e| e.title() == "Extra" && e.step.is_none()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extra_args_split() {
    assert_eq!(
        split_args(r#"--lr 3e-4  --name "my voice" --flag"#),
        ["--lr", "3e-4", "--name", "my voice", "--flag"]
    );
    assert!(split_args("   ").is_empty());
    assert_eq!(split_args(r#"--empty """#), ["--empty", ""]);
}

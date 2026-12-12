//! Local training process: spawn, capture stdout / stderr, stop.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Keep at most this many log lines.
const MAX_LOG: usize = 5000;

#[derive(Clone, Debug)]
pub struct LogLine {
    pub text: String,
    pub stderr: bool,
}

pub type SharedLog = Arc<Mutex<VecDeque<LogLine>>>;

pub fn push_log(log: &SharedLog, text: String, stderr: bool) {
    if let Ok(mut l) = log.lock() {
        if l.len() >= MAX_LOG {
            l.pop_front();
        }
        l.push_back(LogLine { text, stderr });
    }
}

/// A `Command` that never pops up a console window on Windows.
pub fn quiet_command(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

pub struct TrainProcess {
    child: Child,
    pub started: Instant,
    pub exit: Option<ExitStatus>,
    pub command_line: String,
}

impl TrainProcess {
    /// Spawn `python -u <args...>` in `cwd`; output goes to `log`.
    pub fn spawn(python: &str, args: &[String], cwd: Option<&Path>, log: &SharedLog) -> Result<Self, String> {
        let mut cmd = quiet_command(python);
        cmd.arg("-u").args(args).env("PYTHONUNBUFFERED", "1").env("PYTHONIOENCODING", "utf-8");
        if let Some(d) = cwd {
            cmd.current_dir(d);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let command_line =
            format!("{python} -u {}", args.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" "));
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {python}: {e}"))?;
        push_log(log, format!("$ {command_line}"), false);
        if let Some(out) = child.stdout.take() {
            reader(out, log.clone(), false);
        }
        if let Some(err) = child.stderr.take() {
            reader(err, log.clone(), true);
        }
        Ok(Self { child, started: Instant::now(), exit: None, command_line })
    }

    /// Poll for exit (non-blocking). Returns true while running.
    pub fn running(&mut self) -> bool {
        if self.exit.is_none() {
            if let Ok(Some(s)) = self.child.try_wait() {
                self.exit = Some(s);
            }
        }
        self.exit.is_none()
    }

    pub fn stop(&mut self) {
        if self.exit.is_none() {
            // Kill the whole tree on Windows: DataLoader workers would otherwise keep running
            // (and hold the GPU / files) after the main python process is gone.
            #[cfg(windows)]
            {
                let _ = quiet_command("taskkill")
                    .args(["/T", "/F", "/PID", &self.child.id().to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = self.child.kill();
            self.exit = self.child.wait().ok();
        }
    }
}

impl Drop for TrainProcess {
    fn drop(&mut self) {
        self.stop();
    }
}

fn reader(stream: impl Read + Send + 'static, log: SharedLog, stderr: bool) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(stream);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let s = String::from_utf8_lossy(&buf);
                    // Progress bars redraw with '\r'; keep only the last state.
                    let s = s.trim_end_matches(['\n', '\r']);
                    let s = s.rsplit('\r').next().unwrap_or(s);
                    push_log(&log, s.to_owned(), stderr);
                }
            }
        }
    });
}

pub fn quote(a: &str) -> String {
    if a.is_empty() || a.contains([' ', '\t', '"']) {
        format!("\"{}\"", a.replace('"', "\\\""))
    } else {
        a.to_owned()
    }
}

/// Split extra arguments like a shell would (whitespace, with "double quotes").
pub fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut has = false;
    for c in s.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                has = true;
            }
            c if c.is_whitespace() && !quoted => {
                if has {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            c => {
                cur.push(c);
                has = true;
            }
        }
    }
    if has {
        out.push(cur);
    }
    out
}

/// Directories to search for `training/` and virtual environments: the working directory, the
/// executable's directory and its parents (covers `target/release/voxmorph.exe` inside the repo).
pub fn search_roots() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::current_dir() {
        v.push(d);
    }
    if let Some(mut d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        for _ in 0..4 {
            if !v.contains(&d) {
                v.push(d.clone());
            }
            match d.parent() {
                Some(p) => d = p.to_path_buf(),
                None => break,
            }
        }
    }
    v
}

/// Default training script: the first `training/train.py` found under [`search_roots`].
pub fn default_script() -> Option<PathBuf> {
    search_roots().into_iter().map(|r| r.join("training").join("train.py")).find(|p| p.is_file())
}

/// Python interpreters that answer `--version`: virtual environments next to the repo first,
/// then `python` / `py` / `python3` on PATH. Blocking - call from a background thread.
pub fn detect_python() -> Vec<String> {
    let mut cands: Vec<String> = Vec::new();
    for r in search_roots() {
        for venv in [".venv", "venv", "training/.venv", "training/venv"] {
            let base = r.join(venv);
            for exe in ["Scripts/python.exe", "bin/python"] {
                let p = base.join(exe);
                if p.is_file() {
                    let s = p.display().to_string();
                    if !cands.contains(&s) {
                        cands.push(s);
                    }
                }
            }
        }
    }
    for name in ["python", "py", "python3"] {
        cands.push(name.to_owned());
    }
    cands
        .into_iter()
        .filter(|c| {
            quiet_command(c)
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
        .collect()
}

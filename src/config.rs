use crate::Result;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Component, Path, PathBuf},
    time::Duration,
};

pub type Profiles = BTreeMap<String, Model>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub image: String,
    pub source: String,
    pub revision: String,
    pub plugin: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub weights: String,
    pub draft: Option<String>,
    #[serde(default)]
    pub patch: bool,
    #[serde(default)]
    pub map_qwen4_embeddings: bool,
    #[serde(default)]
    pub prefer_fast: bool,
    pub gpu_min_mib: u64,
    pub checkpoint: Option<u64>,
    pub fast: Option<Window>,
    pub full: Window,
    pub paired_full: Option<Window>,
    pub fallback: Option<Window>,
    pub args: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub context: u64,
    #[serde(default)]
    pub ram_gib: u64,
    #[serde(default)]
    pub disk_gib: u64,
    #[serde(default)]
    pub floor_gib: u64,
    pub args: Vec<String>,
}
impl Window {
    pub fn first_sleep_gib(&self, gpu_mib: u64) -> u64 {
        let kv_mib = self
            .args
            .windows(2)
            .find(|args| args[0] == "--kv-cache-memory-bytes")
            .and_then(|args| args[1].parse::<u64>().ok())
            .unwrap_or(0)
            >> 20;
        gpu_mib
            .saturating_sub(kv_mib)
            .div_ceil(1024)
            .saturating_add(1)
            .max(6)
    }
}
impl Model {
    pub fn windows(&self) -> impl Iterator<Item = (&'static str, &Window)> {
        self.fast
            .iter()
            .map(|f| ("fast", f))
            .chain([("full", &self.full)])
    }
    pub fn window(&self, full: bool, sleep: bool) -> (&'static str, &Window) {
        if full || self.fast.is_none() {
            let fallback = self
                .fallback
                .as_ref()
                .filter(|w| !sleep && w.context == self.full.context);
            return ("full", fallback.unwrap_or(&self.full));
        }
        (
            "fast",
            if sleep { None } else { self.fallback.as_ref() }
                .or(self.fast.as_ref())
                .unwrap(),
        )
    }
    pub fn flags(&self, w: &Window) -> Vec<String> {
        let mut result = Vec::new();
        for arg in &self.args {
            match arg.as_str() {
                "@id" => result.push(self.id.clone()),
                "@window" => {
                    result.extend(["--max-model-len".into(), w.context.to_string()]);
                    result.extend_from_slice(&w.args);
                }
                _ => result.push(arg.clone()),
            }
        }
        result
    }
}

pub struct Config {
    pub home: PathBuf,
    pub runtime: PathBuf,
    pub weights: PathBuf,
    pub cache: PathBuf,
    pub kv: PathBuf,
    pub profiles: Profiles,
    pub image: Image,
    pub warm: Option<[String; 2]>,
    pub warm_full: bool,
    pub idle: Duration,
    pub port: u16,
}
fn path(k: &str, default: PathBuf) -> PathBuf {
    env::var_os(k).map(PathBuf::from).unwrap_or(default)
}
fn number(k: &str, default: u64) -> Result<u64> {
    Ok(match env::var(k) {
        Ok(s) => s.parse()?,
        Err(_) => default,
    })
}
fn simple(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}
fn warm_pair(value: &str, profiles: &Profiles) -> Result<Option<[String; 2]>> {
    if value.is_empty() {
        return Ok(None);
    }
    if let Some((a, b)) = value.split_once(',')
        && a != b
        && profiles.contains_key(a)
        && profiles.contains_key(b)
    {
        return Ok(Some([a.to_owned(), b.to_owned()]));
    }
    Err("ROKO_WARM_MODELS must name two different profiles".into())
}
fn reserve_pair_memory(profiles: &mut Profiles, pair: &[String; 2], limit: u64) -> Result<()> {
    if !(1..=512).contains(&limit) {
        return Err("ROKO_WARM_KV_GIB must be between 1 and 512".into());
    }
    for name in pair {
        let model = profiles.get_mut(name).unwrap();
        if let Some(paired) = model.paired_full.take() {
            model.full = paired;
        }
        let cap = model.fast.as_ref().map_or(limit, |w| w.ram_gib.min(limit));
        for window in model.fast.iter_mut().chain([&mut model.full]) {
            let saved = window.ram_gib.saturating_sub(cap);
            window.ram_gib -= saved;
            window.floor_gib -= saved;
        }
    }
    Ok(())
}
fn validate(profiles: &Profiles) -> Result<()> {
    let mut ids = HashSet::new();
    if profiles.is_empty() {
        return Err("no model profiles".into());
    }
    for (name, m) in profiles {
        if !simple(name)
            || !simple(&m.id)
            || !ids.insert(&m.id)
            || (m.patch && m.map_qwen4_embeddings)
            || (m.prefer_fast && m.fast.as_ref().is_none_or(|w| w.context >= m.full.context))
            || m.args.iter().filter(|s| s.as_str() == "@window").count() != 1
            || m.args.iter().filter(|s| s.as_str() == "@id").count() != 1
            || m.paired_full
                .as_ref()
                .is_some_and(|w| w.context != m.full.context)
            || m.windows().map(|(_, w)| w).chain(&m.paired_full).any(|w| {
                w.context == 0
                    || w.context > m.full.context
                    || w.ram_gib == 0
                    || w.ram_gib > 512
                    || w.disk_gib > 16384
                    || w.floor_gib < w.ram_gib
            })
            || std::iter::once(&m.weights).chain(m.draft.iter()).any(|s| {
                s.is_empty()
                    || s.contains(':')
                    || !Path::new(s)
                        .components()
                        .all(|c| matches!(c, Component::Normal(_)))
            })
        {
            return Err(format!("invalid profile {name}").into());
        }
    }
    Ok(())
}
impl Config {
    pub fn read() -> Result<Self> {
        let base = PathBuf::from(env::var_os("HOME").ok_or("missing HOME")?);
        let uid = fs::metadata(&base)?.uid();
        let runtime = path("XDG_RUNTIME_DIR", PathBuf::from(format!("/run/user/{uid}")));
        let mut profiles = match env::var_os("ROKO_PROFILES") {
            Some(file) => serde_json::from_slice(&fs::read(file)?)?,
            None => serde_json::from_str(include_str!("../vllm/profiles.json"))?,
        };
        validate(&profiles)?;
        let warm = warm_pair(&env::var("ROKO_WARM_MODELS").unwrap_or_default(), &profiles)?;
        let warm_full = match number("ROKO_WARM_FULL", 0)? {
            0 => false,
            1 => true,
            _ => return Err("ROKO_WARM_FULL must be 0 or 1".into()),
        };
        if let Some(pair) = &warm {
            if warm_full {
                for name in pair {
                    profiles.get_mut(name).unwrap().prefer_fast = false;
                }
            }
            reserve_pair_memory(&mut profiles, pair, number("ROKO_WARM_KV_GIB", 512)?)?;
        }
        let port = number("ROKO_LLM_PORT", 18001)?.try_into()?;
        if port == 0 {
            return Err("invalid port".into());
        }
        Ok(Self {
            home: path("ROKO_INFERENCE_HOME", base.join(".local/share/roko-vllm")),
            runtime: path("ROKO_INFERENCE_RUNTIME", runtime.join("roko-vllm")),
            weights: path("ROKO_MODEL_ROOT", base.join("models/vllm")),
            cache: path("ROKO_BUILD_CACHE", base.join(".cache/roko-vllm")),
            kv: path("ROKO_KV_ROOT", base.join(".cache/roko-vllm-kv")),
            profiles,
            warm,
            warm_full,
            port,
            idle: Duration::from_secs(number("ROKO_LLM_IDLE_SECONDS", 900)?.min(31536000)),
            image: serde_json::from_str(include_str!("../vllm/engine.json"))?,
        })
    }
    pub fn control(&self) -> PathBuf {
        self.runtime.join("control.sock")
    }
    pub fn preferred(&self, name: &str) -> bool {
        self.warm
            .as_ref()
            .is_some_and(|pair| pair.iter().any(|n| n == name))
    }
    pub fn primary(&self, name: &str) -> bool {
        self.warm.as_ref().is_some_and(|pair| pair[0] == name)
    }
    pub fn socket(&self, name: &str) -> PathBuf {
        self.runtime.join(name).join("engine.sock")
    }
    pub fn key(&self) -> PathBuf {
        self.home.join("local.key")
    }
    pub fn init(&self) -> Result<()> {
        private_dir(&self.home)?;
        let mut data = [0; 32];
        getrandom::fill(&mut data).map_err(|_| "random source unavailable")?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(self.key())
        {
            Ok(mut file) => {
                for b in data {
                    write!(file, "{b:02x}")?
                }
                file.sync_all()?;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        self.auth()?;
        println!("Local key ready at {}", self.key().display());
        Ok(())
    }
    pub fn auth(&self) -> Result<Vec<u8>> {
        let meta = fs::symlink_metadata(self.key())?;
        if !meta.is_file() || meta.mode() & 0o077 != 0 || meta.len() > 4096 {
            return Err("expected a private regular local.key".into());
        }
        let key = fs::read_to_string(self.key())?;
        let key = key.trim();
        if key.len() < 32 || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("invalid local.key".into());
        }
        Ok(format!("Bearer {key}").into_bytes())
    }
    pub fn prepare(&self) -> Result<File> {
        private_dir(&self.runtime)?;
        let lock = File::open(&self.runtime)?;
        lock.try_lock()
            .map_err(|_| "another instance owns the runtime directory")?;
        private_dir(&self.cache)?;
        for (name, bytes) in [
            (
                "draft-start.py",
                include_bytes!("../vllm/draft-start.py").as_slice(),
            ),
            (
                "qwen4-start.py",
                include_bytes!("../vllm/qwen4-start.py").as_slice(),
            ),
            (
                "roko_kv.py",
                include_bytes!("../vllm/roko_kv.py").as_slice(),
            ),
            (
                "roko_muse.py",
                include_bytes!("../vllm/roko_muse.py").as_slice(),
            ),
        ] {
            let tmp = self.runtime.join(format!("{name}.{}", std::process::id()));
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&tmp)?;
            f.write_all(bytes)?;
            fs::rename(tmp, self.runtime.join(name))?;
        }
        Ok(lock)
    }
}
pub fn private_dir(dir: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    let meta = fs::symlink_metadata(dir)?;
    if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(format!("expected a private directory at {}", dir.display()).into());
    }
    Ok(())
}
pub fn remove_socket(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_socket() => fs::remove_file(path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        _ => return Err("refusing to replace a non-socket".into()),
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinct_reusable_models() {
        let mut models: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        validate(&models).unwrap();
        assert!(warm_pair("", &models).unwrap().is_none());
        assert_eq!(
            warm_pair("muse,nemotron", &models).unwrap().unwrap(),
            ["muse", "nemotron"]
        );
        for bad in ["muse", "main,main", "muse,fake", "muse,nemotron,main"] {
            assert!(warm_pair(bad, &models).is_err());
        }
        assert_eq!(
            models
                .values()
                .flat_map(|m| m.windows())
                .map(|(_, w)| w.disk_gib)
                .sum::<u64>(),
            56
        );
        let muse = &models["muse"];
        assert!(muse.prefer_fast);
        assert_eq!(muse.full.context, 1048576);
        assert_eq!(muse.window(false, false).1.context, 262144);
        let ordinary = muse.window(false, true).1;
        assert_eq!(ordinary.context, 262144);
        assert!(
            muse.flags(ordinary)
                .iter()
                .all(|a| a != "--enforce-eager" && !a.starts_with("--offload-"))
        );
        let mapped = ordinary
            .args
            .split(|arg| arg == "--cpu-offload-params")
            .nth(1)
            .unwrap();
        assert_eq!(
            mapped,
            ["vision_encoder", "vision_adapter", "vision_projection"]
        );
        assert!(!muse.full.args.iter().any(|a| a == "--cpu-offload-params"));
        assert_eq!(models["nemotron"].window(false, true).0, "full");
        let qwen = &models["main"];
        assert_eq!(qwen.id, "qwen");
        assert!(qwen.prefer_fast);
        assert_eq!(qwen.full.context, 262144);
        let fast = qwen.window(false, true).1;
        assert_eq!(fast.context, 131072);
        assert!(
            !qwen
                .flags(fast)
                .iter()
                .any(|a| a == "--enforce-eager" || a.starts_with("--offload-"))
        );
        assert_eq!(qwen.window(false, false).1.context, 65536);
        let qwen4 = &models["qwen4"];
        assert_eq!(qwen4.id, "qwen4");
        assert_ne!(qwen.weights, qwen4.weights);
        assert_eq!(qwen4.full.context, 262144);
        assert!(qwen4.map_qwen4_embeddings);
        assert_eq!(qwen4.window(false, false).1.context, 262144);
        let reduced = qwen4.flags(qwen4.window(true, false).1);
        assert!(reduced.iter().any(|a| a == "--engram-config.disk_offload"));
        assert!(!reduced.iter().any(|a| a == "--speculative-config"));
        assert_eq!(qwen.window(true, false).1.context, 262144);
        models.get_mut("qwen4").unwrap().patch = true;
        assert!(validate(&models).is_err());
        models.get_mut("qwen4").unwrap().patch = false;
        models.get_mut("main").unwrap().id = "nemotron".into();
        assert!(validate(&models).is_err());
    }
    #[test]
    fn warm_memory_reserves_weights_without_limiting_context_or_disk() {
        let mut profiles: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        let pair = warm_pair("muse,nemotron", &profiles).unwrap().unwrap();
        reserve_pair_memory(&mut profiles, &pair, 512).unwrap();
        validate(&profiles).unwrap();
        let full = &profiles["muse"].full;
        assert_eq!(
            (full.ram_gib, full.floor_gib, full.disk_gib, full.context),
            (2, 28, 16, 1048576)
        );
        assert_eq!(profiles["main"].full.ram_gib, 6);
        assert_eq!(profiles["nemotron"].full.context, 1048576);
    }
    #[test]
    fn warm_cap_only_changes_pair_host_buffers_and_their_ram_checks() {
        let mut profiles: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        let pair = warm_pair("muse,nemotron", &profiles).unwrap().unwrap();
        assert!(reserve_pair_memory(&mut profiles, &pair, 0).is_err());
        assert!(reserve_pair_memory(&mut profiles, &pair, 513).is_err());
        reserve_pair_memory(&mut profiles, &pair, 1).unwrap();
        validate(&profiles).unwrap();
        for (name, floor, disk) in [("muse", 27, 16), ("nemotron", 10, 12)] {
            let full = &profiles[name].full;
            assert_eq!(
                (full.ram_gib, full.floor_gib, full.disk_gib, full.context),
                (1, floor, disk, 1048576)
            );
        }
        assert_eq!(profiles["muse"].fast.as_ref().unwrap().ram_gib, 1);
        assert_eq!(profiles["main"].full.ram_gib, 6);
    }
    #[test]
    fn paired_window_keeps_qwen4_context_drafting_and_cache_budget() {
        let mut profiles: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        let has = |w: &Window, flag: &str| w.args.iter().any(|s| s == flag);
        assert!(has(&profiles["qwen4"].full, "--engram-config.cpu_offload"));
        let pair = warm_pair("qwen4,muse", &profiles).unwrap().unwrap();
        reserve_pair_memory(&mut profiles, &pair, 1).unwrap();
        validate(&profiles).unwrap();
        let qwen4 = &profiles["qwen4"];
        let window = qwen4.window(false, true).1;
        assert_eq!(
            (window.context, window.ram_gib, window.disk_gib),
            (262144, 1, 8)
        );
        assert!(has(window, "--engram-config.disk_offload"));
        assert!(!has(window, "--engram-config.cpu_offload"));
        assert!(has(window, "--speculative-config"));
        let muse = &profiles["muse"];
        assert!(muse.gpu_min_mib <= 21938);
        assert_eq!(muse.full.first_sleep_gib(muse.gpu_min_mib), 15);
        assert_eq!(
            muse.window(false, true).1.first_sleep_gib(muse.gpu_min_mib),
            21
        );
        assert_eq!(muse.full.first_sleep_gib(1024), 6);
        assert_eq!(profiles["muse"].full.context, 1048576);
        assert_eq!(profiles["nemotron"].full.ram_gib, 2);
        assert_eq!(profiles["main"].full.ram_gib, 6);
    }
    #[test]
    fn paired_window_cannot_shrink_context_or_underflow_the_memory_reserve() {
        let mut profiles: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        let paired = |models: &mut Profiles, context, floor| {
            let m = models.get_mut("qwen4").unwrap();
            let w = m.paired_full.as_mut().unwrap();
            w.context = context;
            w.floor_gib = floor;
        };
        paired(&mut profiles, 131072, 15);
        assert!(validate(&profiles).is_err());
        paired(&mut profiles, 262144, 0);
        assert!(validate(&profiles).is_err());
    }
    #[test]
    fn bad_paths_and_unsafe_modes_fail() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("preserve");
        fs::write(&file, b"test").unwrap();
        assert!(remove_socket(&file).is_err());
        let link = dir.path().join("runtime");
        std::os::unix::fs::symlink(dir.path(), &link).unwrap();
        assert!(private_dir(&link).is_err());
        let mut models: Profiles =
            serde_json::from_str(include_str!("../vllm/profiles.json")).unwrap();
        models.get_mut("muse").unwrap().weights = "../outside".into();
        assert!(validate(&models).is_err());
        assert!(!simple("../bad"));
    }
}

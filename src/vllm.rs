use crate::{
    Result,
    config::{Config, private_dir, remove_socket},
};
use reqwest::Client;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::{Child, Command},
    time::{Instant, sleep, timeout},
};

pub fn client(path: &Path) -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .unix_socket(path.to_path_buf())
        .pool_max_idle_per_host(4)
        .pool_idle_timeout(Duration::from_secs(60))
        .connect_timeout(Duration::from_secs(3))
        .build()?)
}
pub fn available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        })
        .unwrap_or(0)
        >> 20
}
async fn output(cmd: &mut Command) -> Result<String> {
    let out = timeout(Duration::from_secs(6), cmd.kill_on_drop(true).output()).await??;
    if !out.status.success() {
        return Err("system query failed".into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().into())
}
pub async fn free_gpu() -> Result<u64> {
    Ok(output(Command::new("nvidia-smi").args([
        "--id=0",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]))
    .await?
    .parse()?)
}
pub async fn encrypted(path: &Path) -> Result<bool> {
    let mount = output(
        Command::new("findmnt")
            .args(["-nro", "SOURCE", "-T"])
            .arg(path),
    )
    .await?;
    let dev = mount.split('[').next().unwrap_or_default();
    if !dev.starts_with("/dev/") {
        return Ok(false);
    }
    Ok(
        output(Command::new("lsblk").args(["-nrs", "-o", "TYPE", dev]))
            .await?
            .lines()
            .next()
            == Some("crypt"),
    )
}
fn mount(cmd: &mut Command, path: &Path, target: &str) -> Result<()> {
    let src = path.to_str().ok_or("mount path must be UTF-8")?;
    if src.contains(':') || !path.is_absolute() {
        return Err("invalid mount path".into());
    }
    cmd.arg("-v").arg(format!("{src}:{target}"));
    Ok(())
}
fn revision(image: &str, model: &str, draft: &str, flags: &[String]) -> String {
    let mut h = Sha256::new();
    for value in [image, model, draft]
        .into_iter()
        .chain(flags.iter().map(String::as_str))
    {
        h.update(value.as_bytes());
        h.update([0]);
    }
    format!("{:x}", h.finalize())
}

async fn launch_command(
    c: &Config,
    name: &str,
    full: bool,
    sleepable: bool,
    min_gpu: u64,
) -> Result<Command> {
    let m = &c.profiles[name];
    let (kind, w) = m.window(full, sleepable);
    if sleepable && available() < w.floor_gib {
        return Err("insufficient available RAM".into());
    }
    if free_gpu().await? < min_gpu {
        return Err("insufficient free GPU memory".into());
    }
    let container = format!("roko-vllm-{name}");
    let exists = Command::new("podman")
        .args(["container", "exists", &container])
        .status()
        .await?;
    if exists.code() != Some(1) {
        return Err("container name unavailable".into());
    }
    let run = c.runtime.join(name);
    private_dir(&run)?;
    remove_socket(&c.socket(name))?;
    let mut cmd = Command::new("podman");
    cmd.args([
        "run",
        "--rm",
        "--name",
        &container,
        "--pull=never",
        "--network",
        "none",
        "--log-driver=none",
        "--cap-drop",
        "all",
        "--security-opt=no-new-privileges",
        "--umask=0077",
        "--device",
        "nvidia.com/gpu=0",
        "--user",
        "0:0",
    ]);
    let weights = c.weights.join(&m.weights);
    let draft = m.draft.as_ref().map(|d| c.weights.join(d));
    if !weights.is_dir() || draft.as_ref().is_some_and(|p| !p.is_dir()) {
        return Err("model weights are missing".into());
    }
    mount(&mut cmd, &weights, "/model:ro")?;
    mount(&mut cmd, &run, "/sockets:rw")?;
    mount(&mut cmd, &c.cache, "/root/.cache:rw")?;
    if let Some(dir) = &draft {
        mount(&mut cmd, dir, "/draft:ro")?;
    }
    for var in [
        "VLLM_HOST_IP=127.0.0.1",
        "VLLM_NO_USAGE_STATS=1",
        "DO_NOT_TRACK=1",
        "HF_HUB_OFFLINE=1",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "OMP_NUM_THREADS=1",
        if w.args.iter().any(|arg| arg == "--offload-group-size") {
            "PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1,pinned_max_cached_size_mb:8"
        } else {
            "PYTORCH_ALLOC_CONF=expandable_segments:True"
        },
        "TORCHINDUCTOR_COMPILE_THREADS=4",
        "TOKENIZERS_PARALLELISM=false",
        "TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor",
        "TRITON_CACHE_DIR=/root/.cache/triton",
    ] {
        cmd.args(["-e", var]);
    }
    let mut flags = m.flags(w);
    if m.map_qwen4_embeddings {
        cmd.args(["-e", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64"]);
    }
    if flags.iter().any(|arg| arg == "/roko_muse.py") {
        mount(
            &mut cmd,
            &c.runtime.join("roko_muse.py"),
            "/roko_muse.py:ro",
        )?;
    }
    let mut shm = 2;
    if sleepable {
        cmd.args(["-e", "VLLM_SERVER_DEV_MODE=1"]);
        let hash = revision(
            &c.image.image,
            &weights.to_string_lossy(),
            &draft.as_deref().unwrap_or(Path::new("")).to_string_lossy(),
            &flags,
        );
        if let Some(n) = m.checkpoint {
            flags.extend(["--prefix-cache-retention-interval".into(), n.to_string()])
        }
        flags.extend([
            "--enable-sleep-mode".into(),
            "--sleep-mode-offload-cudagraph".into(),
        ]);
        shm = w.ram_gib + 1;
        private_dir(&c.kv)?;
        let dir = c.kv.join(format!("{name}-{kind}"));
        private_dir(&dir)?;
        if w.disk_gib > 0 && encrypted(&dir).await.unwrap_or(false) {
            mount(&mut cmd, &dir, "/kv:rw")?;
            mount(
                &mut cmd,
                &c.runtime.join("roko_kv.py"),
                &format!("{}:ro", c.image.plugin),
            )?;
            let transfer = json!({
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "recompute",
                "kv_connector_extra_config": {
                    "spec_name": "TieringOffloadingSpec",
                    "cpu_bytes_to_use": w.ram_gib << 30,
                    "secondary_tiers": [{
                        "type": "PrivateNVMe",
                        "module_path": "roko_kv",
                        "root_dir": "/kv",
                        "revision": hash,
                        "limit": w.disk_gib << 30,
                        "n_read_threads": 4,
                        "n_write_threads": 2
                    }]
                }
            });
            flags.extend(["--kv-transfer-config".into(), transfer.to_string()]);
        } else {
            eprintln!("Disk cache off for {name}, using RAM only");
            flags.extend(["--kv-offloading-size".into(), w.ram_gib.to_string()]);
        }
    }
    cmd.arg(format!("--shm-size={shm}g"));
    let adapter = if m.map_qwen4_embeddings {
        Some("qwen4-start.py")
    } else if m.patch && (sleepable || m.draft.is_some()) {
        Some("draft-start.py")
    } else {
        None
    };
    if let Some(script) = adapter {
        mount(&mut cmd, &c.runtime.join(script), &format!("/{script}:ro"))?;
        cmd.args([
            "--entrypoint",
            "python3",
            &c.image.image,
            &format!("/{script}"),
        ]);
    } else {
        cmd.args(["--entrypoint", "vllm", &c.image.image]);
    }
    cmd.args(["serve", "/model"]).args(flags).args([
        "--gpu-memory-utilization",
        "0.84",
        "--uds",
        "/sockets/engine.sock",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "1024",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--enable-auto-tool-choice",
        "--disable-uvicorn-access-log",
        "--no-enable-log-requests",
        "--generation-config",
        "auto",
    ]);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    Ok(cmd)
}

pub struct Engine {
    pub name: String,
    pub context: u64,
    pub client: Client,
    pub can_sleep: bool,
    pub first_sleep_gib: u64,
    pub need: u64,
    child: Child,
}
impl Engine {
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
    pub async fn stop(mut self) -> Result<()> {
        if let Some(pid) = self.child.id() {
            let _ = Command::new("kill")
                .arg("-TERM")
                .arg(pid.to_string())
                .status()
                .await;
            if timeout(Duration::from_secs(30), self.child.wait())
                .await
                .is_err()
            {
                self.child.kill().await?;
                return Err("GPU release timed out".into());
            }
        }
        eprintln!("Released {}", self.name);
        Ok(())
    }
    async fn rpc(&self, path: &str, status: &str) -> Result<()> {
        let result = self
            .client
            .post(format!("http://localhost/{path}"))
            .timeout(Duration::from_secs(45))
            .json(&json!({}))
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        if result["status"] != status {
            return Err("engine state mismatch".into());
        }
        Ok(())
    }
    pub async fn park(&mut self) -> Result<()> {
        let then = Instant::now();
        let before = free_gpu().await?;
        self.rpc("sleep?level=1&mode=wait&reset_connector=false", "sleeping")
            .await?;
        self.need = free_gpu().await?.saturating_sub(before) + 192;
        eprintln!(
            "Parked {} in {} ms, {} GiB RAM available, {} MiB to wake",
            self.name,
            then.elapsed().as_millis(),
            available(),
            self.need
        );
        Ok(())
    }
    pub async fn wake(&self) -> Result<()> {
        let then = Instant::now();
        self.rpc("wake_up", "awake").await?;
        eprintln!("Resumed {} in {} ms", self.name, then.elapsed().as_millis());
        Ok(())
    }
    pub async fn launch(
        c: &Config,
        name: &str,
        full: bool,
        park: bool,
        sharing: bool,
        oom: &AtomicBool,
    ) -> Result<Self> {
        let m = &c.profiles[name];
        let min_gpu = if sharing { m.gpu_min_mib } else { 22000 };
        let mut cmd = launch_command(c, name, full, park, min_gpu).await?;
        let client = client(&c.socket(name))?;
        let mut child = cmd.spawn()?;
        let mut stderr = BufReader::new(child.stderr.take().unwrap()).lines();
        let flag = Arc::new(AtomicBool::new(false));
        let seen = flag.clone();
        let label = name.to_string();
        tokio::spawn(async move {
            let mut reported = false;
            while let Ok(Some(line)) = stderr.next_line().await {
                if line.contains("CUDA out of memory") {
                    seen.store(true, Ordering::Relaxed)
                }
                if !reported && line.contains("GiB KV cache is needed") {
                    eprintln!("Engine {label} needs more GPU KV memory for this window");
                    reported = true;
                }
                if !reported
                    && let Some(kind) = [
                        "CUDA out of memory",
                        "RuntimeError:",
                        "ValueError:",
                        "AssertionError:",
                        "ImportError:",
                        "TypeError:",
                        "error: unrecognized",
                    ]
                    .into_iter()
                    .find(|s| line.contains(s))
                {
                    eprintln!("Engine {label} reported {}", kind.trim_end_matches(':'));
                    reported = true;
                }
            }
        });
        let mut engine = Self {
            name: name.into(),
            client,
            context: 0,
            can_sleep: park,
            first_sleep_gib: m.gpu_min_mib.div_ceil(1024).saturating_add(1).max(6),
            need: 0,
            child,
        };
        eprintln!(
            "Starting {name} with {} tokens, sleep {park}",
            m.window(full, park).1.context
        );
        let until = Instant::now() + Duration::from_secs(230);
        while Instant::now() < until && engine.alive() {
            sleep(Duration::from_millis(350)).await;
            let Ok(r) = engine
                .client
                .get("http://localhost/v1/models")
                .timeout(Duration::from_secs(3))
                .send()
                .await
            else {
                continue;
            };
            if !r.status().is_success() {
                continue;
            }
            let Ok(catalog) = r.json::<Value>().await else {
                continue;
            };
            let ctx = catalog["data"]
                .as_array()
                .and_then(|list| list.iter().find(|item| item["id"] == m.id))
                .and_then(|item| item["max_model_len"].as_u64())
                .unwrap_or(0);
            if ctx < m.window(full, park).1.context || !engine.alive() {
                break;
            }
            engine.context = ctx;
            eprintln!("Ready {name} {ctx}");
            return Ok(engine);
        }
        engine.stop().await?;
        oom.store(flag.load(Ordering::Relaxed), Ordering::Relaxed);
        Err("model failed to start or advertised an incorrect context".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_revision_binds_image_weights_draft_and_flags() {
        let sig = revision("image", "weights", "draft", &["a".into(), "b".into()]);
        assert_ne!(sig, revision("image", "weights", "draft", &["ab".into()]));
        assert_ne!(
            sig,
            revision("image", "weights", "other", &["a".into(), "b".into()])
        );
        assert_eq!(sig.len(), 64);
    }
}

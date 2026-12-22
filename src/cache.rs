use crate::{
    Result,
    config::{Config, private_dir},
    vllm,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
    sync::Arc,
    time::Duration,
};

fn block(name: &str) -> bool {
    let valid = |s: &str, n| {
        s.len() == n
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    };
    let Some((hash, suffix)) = name.split_once(".bin") else {
        return false;
    };
    valid(hash, 64)
        && (suffix.is_empty()
            || suffix
                .strip_prefix('_')
                .and_then(|v| v.strip_suffix(".tmp"))
                .is_some_and(|s| valid(s, 32)))
}
fn scan(dir: &Path, clear: bool) -> Result<(u64, u64)> {
    let (mut count, mut bytes) = (0, 0);
    for item in fs::read_dir(dir)? {
        let entry = item?;
        let kind = match entry.file_type() {
            Ok(k) => k,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        if kind.is_dir() {
            let (n, b) = scan(&entry.path(), clear)?;
            count += n;
            bytes += b;
            if clear {
                let _ = fs::remove_dir(entry.path());
            }
        } else if kind.is_file() && block(&entry.file_name().to_string_lossy()) {
            let Ok(m) = entry.metadata() else { continue };
            if clear {
                fs::remove_file(entry.path())?
            }
            count += 1;
            bytes += m.len();
        }
    }
    Ok((count, bytes))
}
fn inspect(c: &Config, clear: bool) -> Result<Value> {
    let mut profiles = Vec::new();
    let mut locks = Vec::new();
    let mut total = 0;
    let mut capacity = 0;
    if c.kv.exists() {
        private_dir(&c.kv)?;
    }
    for (name, model) in &c.profiles {
        for (kind, w) in model.windows() {
            let label = format!("{name}-{kind}");
            let dir = c.kv.join(&label);
            capacity += w.disk_gib;
            if dir.exists() {
                private_dir(&dir)?;
                if clear {
                    let lock = File::open(&dir)?;
                    lock.try_lock().map_err(|_| "cache still in use")?;
                    locks.push(lock);
                }
            }
            profiles.push((label, dir, w.disk_gib));
        }
    }
    let mut rows = Vec::new();
    for (label, dir, limit) in profiles {
        let (count, size) = if dir.exists() {
            scan(&dir, clear)?
        } else {
            (0, 0)
        };
        total += size;
        rows.push(json!({"profile":label,"size":size,"blocks":count,"limit":limit}));
    }
    Ok(json!({"bytes":total,"limit":capacity,"profiles":rows}))
}
pub async fn clear(c: Arc<Config>) -> Result<Value> {
    tokio::task::spawn_blocking(move || inspect(&c, true)).await?
}
fn tokens(metrics: &str, source: &str) -> u64 {
    let label = format!("source=\"{source}\"");
    metrics
        .lines()
        .filter(|l| {
            l.starts_with("vllm:prompt_tokens_cached_by_source_total{") && l.contains(&label)
        })
        .filter_map(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        .sum::<f64>() as u64
}
pub async fn show(c: &Config, state: &Value) -> Result<()> {
    let info = inspect(c, false)?;
    for row in info["profiles"].as_array().unwrap() {
        println!(
            "{:<16} {:7.3} / {:2} GiB  {:6} blocks",
            row["profile"].as_str().unwrap(),
            gib(&row["size"]),
            row["limit"],
            row["blocks"]
        );
    }
    println!(
        "NVMe KV blocks   {:7.3} / {} GiB",
        gib(&info["bytes"]),
        info["limit"]
    );
    for name in ["model", "parked"]
        .into_iter()
        .filter_map(|k| state[k].as_str())
        .filter(|s| c.profiles.contains_key(*s))
    {
        let req = vllm::client(&c.socket(name))?
            .get("http://localhost/metrics")
            .timeout(Duration::from_secs(2));
        if let Ok(resp) = req.send().await
            && let Ok(data) = resp.text().await
        {
            println!(
                "{name} tokens reused since load    GPU {}    RAM {}    NVMe tier {}",
                tokens(&data, "device"),
                tokens(&data, "host"),
                tokens(&data, "disk")
            );
        }
    }
    Ok(())
}
pub fn gib(v: &Value) -> f64 {
    v.as_u64().unwrap_or(0) as f64 / 1073741824.0
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clear_only_owned_data_and_ignore_symlinks() {
        let t = tempfile::tempdir().unwrap();
        let sub = t.path().join("sub");
        fs::create_dir(&sub).unwrap();
        let file = format!("{}.bin", "d".repeat(64));
        fs::write(sub.join(&file), b"block").unwrap();
        fs::write(t.path().join(&file), b"stay").unwrap();
        fs::write(sub.join("preserve.bin"), b"keep").unwrap();
        std::os::unix::fs::symlink(t.path(), sub.join("outside")).unwrap();
        assert_eq!(scan(&sub, true).unwrap(), (1, 5));
        assert!(
            !sub.join(&file).exists()
                && t.path().join(&file).exists()
                && sub.join("preserve.bin").exists()
        );
    }
    #[test]
    fn reads_only_cache_token_counters() {
        let s = "vllm:prompt_tokens_cached_by_source_total{source=\"disk\",engine=\"0\"} 1.024e3\nvllm:prompt_tokens_cached_by_source_total{source=\"host\"} 25.0\n";
        assert_eq!(tokens(s, "disk"), 1024);
        assert_eq!(tokens(s, "device"), 0);
    }
}

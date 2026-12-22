use crate::{Result, config::Config, vllm};
use std::{fs, path::Path};
use tokio::process::Command;

fn ready(root: &Path) -> Result<()> {
    if !root.join("config.json").is_file() {
        return Err(format!("missing config in {}", root.display()).into());
    }
    let index = root.join("model.safetensors.index.json");
    if index.is_file() {
        let json: serde_json::Value = serde_json::from_slice(&fs::read(index)?)?;
        let files = json["weight_map"]
            .as_object()
            .ok_or("missing weight map")?
            .values()
            .map(|v| v.as_str().unwrap_or_default())
            .collect::<std::collections::HashSet<_>>();
        if !files.is_empty() && files.iter().all(|p| root.join(p).is_file()) {
            return Ok(());
        }
    } else if root.join("model.safetensors").is_file() {
        return Ok(());
    }
    Err(format!("missing weight files in {}", root.display()).into())
}

async fn present(cfg: &Config) -> Result<bool> {
    let status = Command::new("podman")
        .args(["image", "exists", &cfg.image.image])
        .status()
        .await?;
    match status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err("could not inspect Podman images".into()),
    }
}
pub async fn check(cfg: &Config) -> Result<()> {
    println!("vLLM {}  {}", cfg.image.revision, cfg.image.source);
    for (name, m) in &cfg.profiles {
        println!(
            "{name}  {} tokens  {}",
            m.full.context,
            cfg.weights.join(&m.weights).display()
        );
        for relative in std::iter::once(&m.weights).chain(m.draft.iter()) {
            ready(&cfg.weights.join(relative))?;
        }
    }
    if !present(cfg).await? {
        return Err("missing pinned vLLM image".into());
    }
    println!("GPU free {} MiB", vllm::free_gpu().await?);
    let mut parent = cfg.kv.as_path();
    while !parent.exists() {
        parent = parent.parent().ok_or("invalid cache path")?;
    }
    println!(
        "Encrypted KV storage detected {}",
        vllm::encrypted(parent).await.unwrap_or(false)
    );
    Ok(())
}

pub async fn fetch(cfg: &Config, name: &str) -> Result<()> {
    if name == "image" {
        if !present(cfg).await?
            && (!Command::new("podman")
                .arg("pull")
                .arg(&cfg.image.source)
                .status()
                .await?
                .success()
                || !present(cfg).await?)
        {
            return Err("the pinned vLLM image is unavailable".into());
        }
        println!("Pinned vLLM image ready");
        return Ok(());
    }
    let m = cfg.profiles.get(name).ok_or("unknown model profile")?;
    for relative in std::iter::once(&m.weights).chain(m.draft.iter()) {
        let dir = cfg.weights.join(relative);
        if ready(&dir).is_ok() {
            println!("Already present {}", dir.display());
            continue;
        }
        let (repo, rev) = relative.rsplit_once('/').ok_or("missing revision")?;
        if repo.split('/').count() != 2
            || repo.starts_with('-')
            || rev.len() != 40
            || !rev.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("expected an owner/model/revision weight path".into());
        }
        let status = Command::new("hf")
            .args(["download", repo, "--revision", rev, "--local-dir"])
            .arg(&dir)
            .status()
            .await
            .map_err(|_| "the Hugging Face CLI (hf) is required to download new weights")?;
        if !status.success() {
            return Err("weight download failed".into());
        }
        ready(&dir)?;
    }
    Ok(())
}

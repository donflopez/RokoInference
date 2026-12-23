use crate::{
    Result,
    config::{Config, Model, remove_socket},
    pool::WindowChoice,
    scheduler::{Admin, Lease, Scheduler},
};
use axum::serve::ListenerExt;
use axum::{
    Json, Router,
    body::{Body, Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use std::{sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::{
    net::{TcpListener, UnixListener},
    sync::Semaphore,
    time::timeout,
};

const MAX: usize = 64 << 20;
#[derive(Clone)]
struct Api {
    scheduler: Arc<Scheduler>,
    auth: Arc<[u8]>,
    budget: Arc<Semaphore>,
    slots: Arc<Semaphore>,
}
#[derive(Deserialize, Serialize)]
struct Prompt<'a> {
    #[serde(borrow)]
    model: &'a str,
    #[serde(borrow)]
    messages: &'a RawValue,
    #[serde(skip_serializing)]
    stream: bool,
    #[serde(skip_serializing)]
    max_tokens: Option<u64>,
    #[serde(skip_serializing)]
    max_completion_tokens: Option<u64>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    tools: Option<&'a RawValue>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<&'a RawValue>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a RawValue>,
}

fn error(code: StatusCode, message: &str) -> Response {
    (code, Json(json!({"error":message}))).into_response()
}
fn busy() -> Response {
    error(StatusCode::SERVICE_UNAVAILABLE, "engine busy")
}
fn allowed(headers: &HeaderMap, auth: &[u8]) -> bool {
    !headers.contains_key("origin")
        && !headers.contains_key("sec-fetch-site")
        && headers.get_all(header::AUTHORIZATION).iter().count() == 1
        && headers
            .get(header::AUTHORIZATION)
            .is_some_and(|h| bool::from(h.as_bytes().ct_eq(auth)))
}
async fn public(State(api): State<Api>, req: Request) -> Response {
    if !allowed(req.headers(), &api.auth) {
        return error(StatusCode::FORBIDDEN, "Forbidden");
    }
    if req.method() == Method::GET && req.uri().path() == "/v1/models" {
        let models = api
            .scheduler
            .config
            .profiles
            .values()
            .map(|m| {
                json!({
                    "id":m.id, "object":"model",
                    "max_model_len":m.full.context, "owned_by":"local"
                })
            })
            .collect::<Vec<_>>();
        return Json(json!({"object":"list","data":models})).into_response();
    }
    if req.method() != Method::POST || req.uri().path() != "/v1/chat/completions" {
        return error(StatusCode::NOT_FOUND, "unknown operation");
    }
    let Ok(_slot) = api.slots.try_acquire() else {
        return busy();
    };
    let size = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse::<usize>().ok())
        .unwrap_or(MAX);
    if size > MAX {
        return error(StatusCode::PAYLOAD_TOO_LARGE, "request too large");
    }
    let Ok(_budget) = api.budget.try_acquire_many(size as u32) else {
        return busy();
    };
    let body = match timeout(Duration::from_secs(60), to_bytes(req.into_body(), size)).await {
        Ok(Ok(data)) => data,
        Ok(Err(_)) => return error(StatusCode::PAYLOAD_TOO_LARGE, "request too large"),
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "request timeout"),
    };
    let Ok(prompt) = serde_json::from_slice::<Prompt>(&body) else {
        return error(StatusCode::BAD_REQUEST, "invalid chat request");
    };
    let Some((name, model)) = api
        .scheduler
        .config
        .profiles
        .iter()
        .find(|(_, m)| m.id == prompt.model)
    else {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    };
    if !prompt.stream || !prompt.messages.get().starts_with('[') {
        return error(StatusCode::BAD_REQUEST, "expected streaming chat messages");
    }
    let reserve = prompt
        .max_completion_tokens
        .or(prompt.max_tokens)
        .unwrap_or(8192)
        .saturating_add(4096);
    let mut choice = WindowChoice::minimum(model.fast.as_ref().is_none_or(|w| w.context < reserve));
    let mut priority = false;
    loop {
        let lease = match api.scheduler.acquire(name, choice, priority).await {
            Ok(lease) => lease,
            Err(reason) => return error(StatusCode::SERVICE_UNAVAILABLE, reason),
        };
        if let Some(next) = select_window(model, choice, &lease, &prompt, body.len(), reserve).await
        {
            choice = next;
            priority = true;
            continue;
        }
        let response = lease
            .client
            .post("http://localhost/v1/chat/completions")
            .timeout(Duration::from_secs(14340))
            .header(header::CONTENT_TYPE, "application/json")
            .body(body.clone())
            .send()
            .await;
        let Ok(r) = response else {
            return error(StatusCode::BAD_GATEWAY, "inference interrupted");
        };
        if lease.context < model.full.context && r.status() == StatusCode::BAD_REQUEST {
            let data = r.bytes().await.unwrap_or_default();
            if length_error(&data) {
                choice = WindowChoice::Full;
                priority = true;
                continue;
            }
            return (
                StatusCode::BAD_REQUEST,
                [
                    (header::CONTENT_TYPE, "application/json"),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                data,
            )
                .into_response();
        }
        return stream(r, lease);
    }
}
fn length_error(data: &Bytes) -> bool {
    let s = String::from_utf8_lossy(data).to_ascii_lowercase();
    s.contains("maximum context length") || s.contains("context_length_exceeded")
}
fn stream(response: reqwest::Response, lease: Lease) -> Response {
    let status = response.status();
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    if let Some(t) = response.headers().get(header::CONTENT_TYPE) {
        headers.insert(header::CONTENT_TYPE, t.clone());
    }
    let chunks = response.bytes_stream().map(move |chunk| {
        let _hold = &lease;
        chunk
    });
    (status, headers, Body::from_stream(chunks)).into_response()
}
async fn select_window(
    model: &Model,
    choice: WindowChoice,
    lease: &Lease,
    prompt: &Prompt<'_>,
    len: usize,
    reserve: u64,
) -> Option<WindowChoice> {
    let fast = model.fast.as_ref()?;
    if lease.context < model.full.context {
        if choice == WindowChoice::Fast && lease.context >= fast.context {
            return None;
        }
        let fits = fits_window(prompt, len, lease, lease.context, reserve).await?;
        return (!fits).then_some(WindowChoice::Full);
    }
    if choice == WindowChoice::Any
        && model.prefer_fast
        && fits_window(prompt, len, lease, fast.context, reserve).await?
    {
        return Some(WindowChoice::Fast);
    }
    None
}
async fn fits_window(
    prompt: &Prompt<'_>,
    len: usize,
    lease: &Lease,
    context: u64,
    reserve: u64,
) -> Option<bool> {
    let fits = |tokens: u64| tokens.saturating_add(reserve) <= context;
    if fits(len as u64)
        && !prompt.messages.get().contains("image_url")
        && prompt.messages.get().matches("\"role\"").take(200).count() < 200
    {
        return Some(true);
    }
    let response = lease
        .client
        .post("http://localhost/tokenize")
        .timeout(Duration::from_secs(30))
        .json(prompt)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return length_error(&response.bytes().await.ok()?).then_some(false);
    }
    let data = response.json::<Value>().await.ok()?;
    data["count"].as_u64().map(fits)
}
async fn control(State(s): State<Arc<Scheduler>>, req: Request) -> Response {
    let path = req.uri().path();
    if req.method() == Method::GET && path == "/status" {
        return Json(s.status()).into_response();
    }
    if req.method() != Method::POST {
        return error(StatusCode::BAD_REQUEST, "invalid control request");
    }
    let parts = path.trim_start_matches('/').split('/').collect::<Vec<_>>();
    let action = match parts.as_slice() {
        ["unload"] => Admin::Unload,
        ["clear-cache"] => Admin::Clear,
        ["load", name] | ["load", name, "full"] if s.config.profiles.contains_key(*name) => {
            Admin::Load((*name).into(), parts.len() == 3)
        }
        _ => return error(StatusCode::BAD_REQUEST, "invalid control request"),
    };
    match s.manual(action).await {
        Ok(value) => Json(value).into_response(),
        Err(msg) => error(StatusCode::CONFLICT, msg),
    }
}
pub async fn serve(config: Arc<Config>) -> Result<()> {
    let _lock = config.prepare()?;
    let api = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, config.port)).await?;
    let api = api.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    let socket = config.control();
    remove_socket(&socket)?;
    let ctl = UnixListener::bind(&socket)?;
    let scheduler = Scheduler::new(config.clone());
    let router = Router::new().fallback(public).with_state(Api {
        scheduler: scheduler.clone(),
        auth: config.auth()?.into(),
        budget: Arc::new(Semaphore::new(256 << 20)),
        slots: Arc::new(Semaphore::new(34)),
    });
    let private = Router::new()
        .fallback(control)
        .with_state(scheduler.clone());
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut worker = tokio::spawn(scheduler.clone().run());
    let api = tokio::spawn(async move { axum::serve(api, router).await });
    let ctl = tokio::spawn(async move { axum::serve(ctl, private).await });
    eprintln!("Ready on 127.0.0.1:{}", config.port);
    let failed = tokio::select! {
      _=term.recv()=>false,
      _=tokio::signal::ctrl_c()=>false,
      _=api=>true,_=ctl=>true,
      _=&mut worker=>return Err("scheduler stopped".into())
    };
    scheduler.close();
    worker.await?;
    remove_socket(&socket)?;
    if failed {
        return Err("listener stopped".into());
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_one_exact_bearer_and_no_browser_context() {
        let mut h = HeaderMap::new();
        let auth = b"Bearer test";
        assert!(!allowed(&h, auth));
        h.insert("authorization", "Bearer test".parse().unwrap());
        assert!(allowed(&h, auth));
        assert!(!allowed(&h, b"Bearer nope"));
        for name in ["origin", "sec-fetch-site", "authorization"] {
            let mut other = h.clone();
            other.append(name, "test".parse().unwrap());
            assert!(!allowed(&other, auth));
        }
    }
    #[test]
    fn tokenize_preserves_tools_and_template() {
        let bytes=br#"{"stream":true,"model":"qwen","messages":[{"role":"user","content":"sample"}],"cache_salt":"synthetic","tools":[{}],"max_tokens":1234,"chat_template_kwargs":{"enable_thinking":false}}"#;
        let p = serde_json::from_slice::<Prompt>(bytes).unwrap();
        assert_eq!(p.max_tokens, Some(1234));
        assert_eq!(
            serde_json::to_value(&p).unwrap(),
            json!({"model":"qwen","messages":[{"role":"user","content":"sample"}],"tools":[{}],"chat_template_kwargs":{"enable_thinking":false}})
        );
    }
    #[test]
    fn only_context_errors_are_retried() {
        assert!(length_error(&Bytes::from_static(b"Maximum context length")));
        assert!(!length_error(&Bytes::from_static(b"unknown tool")));
    }
}

use crate::{
    cache,
    config::Config,
    pool::{Pool, WindowChoice},
    vllm,
};
use reqwest::Client;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::{Notify, oneshot};

const GRACE: Duration = Duration::from_millis(650);
const LIMIT: usize = 32;
pub type Answer<T> = std::result::Result<T, &'static str>;
pub enum Admin {
    Load(String, bool),
    Unload,
    Clear,
}
struct Job {
    name: String,
    choice: WindowChoice,
    tx: oneshot::Sender<Answer<Lease>>,
}

pub struct Lease {
    pub context: u64,
    pub client: Client,
    scheduler: Arc<Scheduler>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.scheduler.state.lock().unwrap();
        state.busy -= 1;
        state.last = Instant::now();
        state.warm_after = Some(state.last + self.scheduler.restore_delay());
        state.grace = true;
        self.scheduler.notify.notify_one()
    }
}
struct State {
    queue: VecDeque<Job>,
    busy: usize,
    switching: bool,
    closing: bool,
    last: Instant,
    grace: bool,
    overtakes: usize,
    wait_since: Option<Instant>,
    current: Option<String>,
    context: Option<u64>,
    parked: Option<String>,
    parked_context: Option<u64>,
    warm_after: Option<Instant>,
    sleep: bool,
    admin: Option<(Admin, oneshot::Sender<Answer<Value>>)>,
}
impl State {
    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            busy: 0,
            switching: false,
            closing: false,
            last: Instant::now(),
            grace: false,
            overtakes: 0,
            wait_since: None,
            current: None,
            context: None,
            parked: None,
            parked_context: None,
            warm_after: Some(Instant::now()),
            sleep: false,
            admin: None,
        }
    }

    fn snapshot(&mut self, pool: &Pool) {
        self.current = pool.engine.as_ref().map(|e| e.name.clone());
        self.parked = pool.parked.as_ref().map(|e| e.name.clone());
        self.parked_context = pool.parked.as_ref().map(|e| e.context);
        self.context = pool.engine.as_ref().map(|e| e.context);
        self.sleep = pool.engine.as_ref().is_some_and(|e| e.can_sleep);
    }
    fn clear_wait(&mut self) {
        self.overtakes = 0;
        self.wait_since = None;
    }
    fn choose(&mut self, now: Instant, full: bool) -> std::result::Result<usize, Duration> {
        let Some(current) = &self.current else {
            return Ok(0);
        };
        if *current == self.queue[0].name {
            return Ok(0);
        }
        let waited = now.duration_since(*self.wait_since.get_or_insert(now));
        let gap = if self.grace {
            GRACE.saturating_sub(now.duration_since(self.last))
        } else {
            Duration::ZERO
        };
        if self.overtakes < 6
            && waited < Duration::from_secs(12)
            && (self.busy > 0 || !gap.is_zero() || self.overtakes > 0)
        {
            if let Some(i) = self
                .queue
                .iter()
                .position(|j| &j.name == current && j.choice.accepts(full))
            {
                self.overtakes += 1;
                return Ok(i);
            }
            if self.busy == 0 && !gap.is_zero() {
                return Err(gap);
            }
        }
        Ok(0)
    }
}
pub struct Scheduler {
    pub config: Arc<Config>,
    state: Mutex<State>,
    notify: Notify,
    profiles: Value,
}
enum Step {
    Wait(Duration),
    Dispatch(Job),
    Switch(String, WindowChoice),
    Warm(String),
    Manual(Admin, oneshot::Sender<Answer<Value>>),
    Idle,
    Trim,
    Close,
}
impl Scheduler {
    pub fn new(config: Arc<Config>) -> Arc<Self> {
        let profiles = config
            .profiles
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    json!({"backend":"vllm","id":m.id,"context":m.full.context}),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        Arc::new(Self {
            config,
            notify: Notify::new(),
            profiles: Value::Object(profiles),
            state: Mutex::new(State::new()),
        })
    }
    fn restore_delay(&self) -> Duration {
        if self.config.idle.is_zero() {
            Duration::from_secs(60)
        } else {
            self.config.idle.min(Duration::from_secs(60))
        }
    }
    pub fn status(&self) -> Value {
        let s = self.state.lock().unwrap();
        json!({
             "model": s.current, "context": s.context, "parked": s.parked,
             "parkedContext": s.parked_context, "warmModels": self.config.warm,
             "warmFull": self.config.warm_full,
             "warmingEnabled": self.config.warm.is_some() && s.warm_after.is_some(),
             "restoreSeconds": self.restore_delay().as_secs(),
             "canSleep": s.sleep, "ready": s.current.is_some() && !s.switching,
             "busy": s.busy, "queued": s.queue.len(), "switching": s.switching,
             "idleSeconds": self.config.idle.as_secs(), "profiles": self.profiles
        })
    }
    pub async fn acquire(&self, name: &str, choice: WindowChoice, priority: bool) -> Answer<Lease> {
        let (tx, rx) = oneshot::channel();
        {
            let mut state = self.state.lock().unwrap();
            state.queue.retain(|j| !j.tx.is_closed());
            if state.closing || state.queue.len() >= LIMIT {
                return Err("engine busy");
            }
            let job = Job {
                name: name.into(),
                choice,
                tx,
            };
            if priority {
                state.queue.push_front(job)
            } else {
                state.queue.push_back(job)
            }
        }
        self.notify.notify_one();
        rx.await.unwrap_or(Err("switcher stopped"))
    }
    pub async fn manual(&self, action: Admin) -> Answer<Value> {
        let (tx, rx) = oneshot::channel();
        {
            let mut s = self.state.lock().unwrap();
            if s.closing || s.switching || s.busy > 0 || !s.queue.is_empty() || s.admin.is_some() {
                return Err("model busy");
            }
            if matches!(action, Admin::Clear) && (s.current.is_some() || s.parked.is_some()) {
                return Err("unload both models before clearing the cache");
            }
            s.admin = Some((action, tx));
            s.switching = true;
        }
        self.notify.notify_one();
        rx.await.unwrap_or(Err("switcher stopped"))
    }
    pub fn close(&self) {
        let mut s = self.state.lock().unwrap();
        s.closing = true;
        s.queue.clear();
        s.admin = None;
        self.notify.notify_one();
    }
    fn step(&self, pool: &Pool, trim: bool, wait: Duration) -> Step {
        let mut s = self.state.lock().unwrap();
        s.snapshot(pool);
        if s.closing {
            return if s.busy == 0 {
                Step::Close
            } else {
                Step::Wait(wait)
            };
        }
        if let Some((action, tx)) = s.admin.take() {
            return Step::Manual(action, tx);
        }
        s.queue.retain(|j| !j.tx.is_closed());
        if trim && s.parked.is_some() {
            s.switching = true;
            return Step::Trim;
        }
        if s.queue.is_empty() {
            s.clear_wait();
            if self.config.warm.is_some() {
                if s.busy == 0
                    && let Some(deadline) = s.warm_after
                {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if !left.is_zero() {
                        return Step::Wait(wait.min(left));
                    }
                    if let Some(target) = pool.warm_target(&self.config) {
                        s.switching = true;
                        return Step::Warm(target.into());
                    }
                }
                return Step::Wait(wait);
            }
            if s.busy == 0 && pool.engine.is_some() && !self.config.idle.is_zero() {
                let left = self.config.idle.saturating_sub(s.last.elapsed());
                if left.is_zero() {
                    s.switching = true;
                    return Step::Idle;
                }
                return Step::Wait(wait.min(left));
            }
            return Step::Wait(wait);
        }
        if s.busy >= 2 {
            return Step::Wait(wait);
        }
        let full = pool
            .engine
            .as_ref()
            .is_some_and(|e| e.context >= self.config.profiles[&e.name].full.context);
        if s.busy == 0
            && pool.parked.as_ref().is_some_and(|p| {
                p.name == s.queue[0].name
                    && s.queue[0]
                        .choice
                        .accepts(p.context >= self.config.profiles[&p.name].full.context)
            })
        {
            s.grace = false;
        }
        let i = match s.choose(Instant::now(), full) {
            Ok(i) => i,
            Err(d) => return Step::Wait(wait.min(d)),
        };
        let j = &s.queue[i];
        if !pool.matches(&self.config, &j.name, j.choice) {
            if s.busy > 0 {
                return Step::Wait(wait);
            }
            let target = Step::Switch(j.name.clone(), j.choice);
            s.clear_wait();
            s.switching = true;
            s.grace = false;
            return target;
        }
        s.busy += 1;
        Step::Dispatch(s.queue.remove(i).unwrap())
    }
    fn complete(&self, pool: &Pool, failed: Option<&str>) {
        let mut s = self.state.lock().unwrap();
        if let Some(name) = failed {
            while s.queue.front().is_some_and(|j| j.name == name) {
                let _ = s
                    .queue
                    .pop_front()
                    .unwrap()
                    .tx
                    .send(Err("engine startup failed"));
            }
        }
        s.snapshot(pool);
        s.switching = false;
        s.last = Instant::now();
    }
    pub async fn run(self: Arc<Self>) {
        let mut pool = Pool::default();
        let mut maintenance = Instant::now() + Duration::from_secs(10);
        loop {
            let mut trim = false;
            if Instant::now() >= maintenance {
                pool.prune();
                trim = pool.parked.is_some() && vllm::available() < 6;
                maintenance = Instant::now() + Duration::from_secs(10);
            }
            match self.step(
                &pool,
                trim,
                maintenance.saturating_duration_since(Instant::now()),
            ) {
                Step::Close => {
                    let _ = pool.unload().await;
                    break;
                }
                Step::Wait(d) => {
                    tokio::select! {_=self.notify.notified()=>{},_=tokio::time::sleep(d)=>{}}
                }
                Step::Dispatch(j) => {
                    let e = pool.engine.as_ref().unwrap();
                    let _ = j.tx.send(Ok(Lease {
                        context: e.context,
                        client: e.client.clone(),
                        scheduler: self.clone(),
                    }));
                }
                Step::Switch(name, choice) => {
                    let failed = pool.ensure(&self.config, &name, choice).await.is_err();
                    self.complete(&pool, failed.then_some(name.as_str()));
                }
                Step::Warm(name) => {
                    eprintln!("Warming {name} while idle");
                    if let Err(err) = pool.warm(&self.config, &name).await {
                        eprintln!("Warmup deferred for {name} ({err})");
                        self.state.lock().unwrap().warm_after =
                            Some(Instant::now() + Duration::from_secs(300));
                    }
                    self.complete(&pool, None);
                }
                Step::Manual(action, tx) => {
                    let unload = matches!(action, Admin::Unload);
                    let load = matches!(action, Admin::Load(..));
                    let result = match action {
                        Admin::Load(name, full) => pool
                            .ensure(&self.config, &name, WindowChoice::minimum(full))
                            .await
                            .map(|_| None),
                        Admin::Unload => {
                            pool.unload().await.map(|_| Some(json!({"released":true})))
                        }
                        Admin::Clear => cache::clear(self.config.clone()).await.map(Some),
                    };
                    if unload || load {
                        self.state.lock().unwrap().warm_after =
                            load.then(|| Instant::now() + self.restore_delay());
                    }
                    self.complete(&pool, None);
                    let _ = tx.send(
                        result
                            .map(|v| v.unwrap_or_else(|| self.status()))
                            .map_err(|_| "operation failed, check roko-llm logs"),
                    );
                }
                Step::Idle => {
                    let _ = pool.park(&self.config).await;
                    self.complete(&pool, None)
                }
                Step::Trim => {
                    let _ = pool.trim().await;
                    self.state.lock().unwrap().warm_after =
                        Some(Instant::now() + Duration::from_secs(300));
                    self.complete(&pool, None)
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn state() -> State {
        let mut s = State::new();
        s.current = Some("muse".into());
        s.busy = 1;
        for name in ["main", "muse"] {
            s.queue.push_back(Job {
                name: name.into(),
                choice: WindowChoice::Full,
                tx: oneshot::channel().0,
            });
        }
        s
    }
    #[test]
    fn limits_followups_and_respects_window() {
        let mut s = state();
        let now = Instant::now();
        assert_eq!(s.choose(now, false), Ok(0));
        for _ in 0..6 {
            assert_eq!(s.choose(now, true), Ok(1));
        }
        assert_eq!(s.choose(now, true), Ok(0));
        s.clear_wait();
        assert_eq!(s.choose(now, true), Ok(1));
        assert_eq!(s.choose(now + Duration::from_secs(12), true), Ok(0));
    }
    #[test]
    fn gives_a_brief_grace_period_after_a_stream() {
        let mut s = state();
        s.busy = 0;
        s.grace = true;
        assert_eq!(s.choose(s.last, false), Err(GRACE));
        assert_eq!(s.choose(s.last + GRACE, false), Ok(0));
    }
}

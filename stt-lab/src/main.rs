use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        DefaultBodyLimit, Multipart,
    },
    http::{HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value as V};
use std::{
    io::Cursor,
    path::PathBuf,
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::{mpsc, Semaphore},
    time::timeout,
};
static SLOTS: Semaphore = Semaphore::const_new(2);
const LIMIT: usize = 16000 * 2 * 120;
type R<T> = Result<T, &'static str>;
fn dir() -> PathBuf {
    std::env::var_os("TINYASR_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("60db-e08-tinyasr"))
}
fn languages() -> V {
    json!({"languages":["hi", "mr", "ur", "en", "ru", "uk", "gu", "bn", "pa", "si", "or", "as", "ta", "te", "kn", "ml"],"language_modes":["selected","compare"],"code_switch":false,"encoding":"linear","sample_rate":16000,"max_seconds":120,"model":"TinyASR","packs":{"hi-mr-ur": ["hi", "mr", "ur"], "en-ru-uk": ["en", "ru", "uk"], "gu-bn-pa-si-or-as": ["gu", "bn", "pa", "si", "or", "as"], "ta-te-kn-ml": ["ta", "te", "kn", "ml"]}})
}
fn choices(lang: &str, mode: &str) -> R<Vec<String>> {
    match (mode,lang){
 ("selected","hi"|"mr"|"ur"|"en"|"ru"|"uk"|"gu"|"bn"|"pa"|"si"|"or"|"as"|"ta"|"te"|"kn"|"ml")=>Ok(vec![lang.into()]),
 ("compare","hi,en"|"en,hi")=>Ok(vec!["hi".into(),"en".into()]),
 _=>Err("Use selected with a language from /v1/languages, or compare with hi,en. Automatic switching is unavailable.")
 }
}
fn warning(mode: &str) -> V {
    if mode == "compare" {
        json!([
            "Independent Hindi and English decodes. No automatic switching or merged transcript."
        ])
    } else {
        json!([])
    }
}
struct Worker {
    _child: Child,
    input: Option<ChildStdin>,
}
struct Job {
    workers: Vec<Worker>,
    rx: mpsc::Receiver<V>,
    info: Vec<V>,
}
impl Job {
    async fn new(langs: &[String], kind: &str) -> R<Self> {
        let (tx, mut rx) = mpsc::channel(128);
        let mut workers = vec![];
        for lang in langs {
            let mut ch = Command::new("node")
                .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/worker.cjs"))
                .arg(dir())
                .arg(lang)
                .arg(kind)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|_| "Node.js unavailable")?;
            let mut lines = BufReader::new(ch.stdout.take().unwrap()).lines();
            let lang = lang.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                while let Ok(Some(s)) = lines.next_line().await {
                    let Ok(mut v) = serde_json::from_str::<V>(&s) else {
                        break;
                    };
                    v["language"] = json!(lang);
                    if tx.send(v).await.is_err() {
                        break;
                    }
                }
            });
            workers.push(Worker {
                input: ch.stdin.take(),
                _child: ch,
            });
        }
        drop(tx);
        let mut info = vec![];
        for _ in langs {
            let v = timeout(Duration::from_secs(30), rx.recv())
                .await
                .map_err(|_| "Worker unavailable")?
                .ok_or("TinyASR unavailable. Check assets and server log.")?;
            if v["type"] != "ready" {
                return Err("Worker initialization failed");
            }
            info.push(v)
        }
        info.sort_by_key(|v| langs.iter().position(|x| v["language"] == *x));
        Ok(Self { workers, rx, info })
    }
    async fn push(&mut self, b: &[u8]) -> R<()> {
        for w in &mut self.workers {
            w.input
                .as_mut()
                .ok_or("Worker closed")?
                .write_all(b)
                .await
                .map_err(|_| "Audio worker closed")?
        }
        Ok(())
    }
    async fn finish(&mut self) -> R<()> {
        for w in &mut self.workers {
            drop(w.input.take())
        }
        Ok(())
    }
}
fn wav(data: Vec<u8>) -> R<Vec<u8>> {
    let mut reader =
        hound::WavReader::new(Cursor::new(data)).map_err(|_| "Expected a PCM WAV file")?;
    let s = reader.spec();
    if s.channels != 1
        || s.sample_rate != 16000
        || s.bits_per_sample != 16
        || s.sample_format != hound::SampleFormat::Int
    {
        return Err("Use mono 16 kHz 16-bit PCM WAV");
    }
    if reader.len() == 0 || reader.len() as usize > LIMIT / 2 {
        return Err("Audio must be nonempty and at most 120 seconds");
    }
    let mut pcm = Vec::new();
    for a in reader.samples::<i16>() {
        pcm.extend(a.map_err(|_| "Truncated WAV")?.to_le_bytes())
    }
    Ok(pcm)
}
async fn transcribe(mut form: Multipart) -> R<V> {
    let _permit = SLOTS.try_acquire().map_err(|_| "Busy")?;
    let mut lang = "hi".to_string();
    let mut mode = "selected".to_string();
    let mut pcm = None;
    while let Some(f) = form.next_field().await.map_err(|_| "Malformed upload")? {
        match f.name().unwrap_or("") {
            "file" => pcm = Some(wav(f.bytes().await.map_err(|_| "Invalid audio")?.to_vec())?),
            "languages" | "language" => lang = f.text().await.map_err(|_| "Missing language")?,
            "language_mode" => mode = f.text().await.map_err(|_| "Missing mode")?,
            _ => return Err("Unsupported field"),
        }
    }
    let b = pcm.ok_or("Missing file")?;
    let langs = choices(&lang, &mode)?;
    let start = Instant::now();
    let mut job = Job::new(&langs, "file").await?;
    job.push(&b).await?;
    job.finish().await?;
    let mut results = vec![];
    while results.len() < langs.len() {
        let v = job.rx.recv().await.ok_or("Worker stopped early")?;
        if v["is_final"] == true {
            results.push(v)
        }
    }
    results.sort_by_key(|v| langs.iter().position(|x| v["language"] == *x));
    Ok(
        json!({"model":"TinyASR","language_mode":mode,"warnings":warning(&mode),"text":if results.len()==1{results[0]["text"].clone()}else{V::Null},"results":results,"elapsed_ms":start.elapsed().as_millis()}),
    )
}
async fn api(m: Multipart) -> Response {
    match timeout(Duration::from_secs(240), transcribe(m)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (
            if e == "Busy"
                || matches!(
                    e,
                    "Node.js unavailable"
                        | "Worker unavailable"
                        | "TinyASR unavailable. Check assets and server log."
                )
            {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::BAD_REQUEST
            },
            Json(json!({"error":e})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json!({"error":"Timeout"})),
        )
            .into_response(),
    }
}
async fn send(s: &mut WebSocket, v: V) -> R<()> {
    s.send(Message::Text(v.to_string().into()))
        .await
        .map_err(|_| "Disconnected")
}
fn packet(msg: Message) -> R<V> {
    match msg {
        Message::Text(x) => serde_json::from_str(&x).map_err(|_| "Invalid JSON"),
        _ => Err("Expected JSON"),
    }
}
async fn session(s: &mut WebSocket) -> R<()> {
    let _permit = SLOTS.try_acquire().map_err(|_| "Busy")?;
    send(s, json!({"type":"connected","server_info":languages()})).await?;
    let msg = timeout(Duration::from_secs(10), s.recv())
        .await
        .map_err(|_| "Start timeout")?
        .ok_or("Disconnected")?
        .map_err(|_| "Disconnected")?;
    let v = packet(msg)?;
    if v["type"] != "start" {
        return Err("Expected start");
    }
    let c = &v["config"];
    if c["encoding"] != "linear" || c["sample_rate"] != 16000 {
        return Err("Requires linear PCM16 mono at 16000 Hz");
    }
    let mode = v["language_mode"]
        .as_str()
        .or(c["language_mode"].as_str())
        .unwrap_or("selected");
    let lang = v["languages"]
        .as_array()
        .ok_or("Expected languages array")?
        .iter()
        .map(|v| v.as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(",");
    let langs = choices(&lang, mode)?;
    let mut job = Job::new(&langs, "live").await?;
    send(s,json!({"type":"session_started","languages":langs,"language_mode":mode,"workers":job.info,"warnings":warning(mode),"sample_rate":16000})).await?;
    let mut n = 0;
    let mut ending = false;
    let mut done = 0;
    loop {
        tokio::select! {
        msg=s.recv(),if !ending=>{
        let msg=msg.ok_or("Disconnected")?.map_err(|_|"Disconnected")?;
        let b=match msg{
        Message::Binary(b)=>b.to_vec(),
        Message::Ping(_)|Message::Pong(_)=>continue,
        Message::Close(_)=>return Ok(()),
        other=>{let v=packet(other)?;match v["type"].as_str(){
        Some("stop")=>{ending=true;job.finish().await?;continue},
        Some("audio")=>{if v.get("sample_rate").is_some()&&v["sample_rate"]!=16000{return Err("Rate mismatch")}
        if v.get("encoding").is_some()&&v["encoding"]!="linear"{return Err("Encoding mismatch")}
        STANDARD.decode(v["audio"].as_str().ok_or("Expected audio")?).map_err(|_|"Invalid base64")?},
        _=>return Err("Expected audio or stop")
        }}};
        n+=b.len();if b.is_empty()||b.len()%2!=0||b.len()>32000||n>LIMIT{return Err("Invalid PCM or duration exceeded")}
        job.push(&b).await?;
        },
        event=job.rx.recv()=>{
        let v=event.ok_or("Recognition worker stopped")?;
        if v["is_final"]==true{done+=1;}
        send(s,v).await?;
        if done==langs.len(){send(s,json!({"type":"session_stopped","duration":n as f64/32000.})).await?;return Ok(())}
        }
        }
    }
}
async fn ws(headers: HeaderMap, up: WebSocketUpgrade) -> Response {
    if let Some(origin) = headers.get("origin") {
        if origin
            != format!(
                "http://{}",
                headers
                    .get("host")
                    .and_then(|h| h.to_str().ok())
                    .unwrap_or("")
            )
            .as_str()
        {
            return StatusCode::FORBIDDEN.into_response();
        }
    }
    up.max_message_size(65536).on_upgrade(|mut s| async move {
        let outcome = timeout(Duration::from_secs(260), session(&mut s))
            .await
            .unwrap_or(Err("Session timeout"));
        if let Err(e) = outcome {
            let _ = send(&mut s, json!({"type":"error","message":e})).await;
        }
        let _ = s.send(Message::Close(None)).await;
    })
}
async fn ready() -> Response {
    let ok = tokio::process::Command::new("node")
        .arg("--version")
        .output()
        .await
        .is_ok()
        && [
            "tinyasr.wasm",
            "hi-mr-ur.tzf.gz",
            "en-ru-uk.tzf.gz",
            "gu-bn-pa-si-or-as.tzf.gz",
            "ta-te-kn-ml.tzf.gz",
            "silero_vad.onnx.gz",
        ]
        .iter()
        .all(|k| dir().join(k).is_file());
    (
        if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(
            json!({"ready":ok,"check":"node_and_asset_presence","model":"TinyASR","device":"cpu"}),
        ),
    )
        .into_response()
}
#[tokio::main]
async fn main() {
    let app = Router::new()
        .route(
            "/",
            get(|| async { axum::response::Redirect::temporary("/test") }),
        )
        .route(
            "/test",
            get(|| async { Html(include_str!("../web/index.html")) }),
        )
        .route(
            "/docs",
            get(|| async { Html(include_str!("../web/docs.html")) }),
        )
        .route(
            "/openapi.json",
            get(|| async {
                Json(serde_json::from_str::<V>(include_str!("../web/openapi.json")).unwrap())
            }),
        )
        .route("/healthz", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/readyz", get(ready))
        .route("/health/ready", get(ready))
        .route("/v1/languages", get(|| async { Json(languages()) }))
        .route("/v1/transcribe", post(api))
        .route("/v1/stream", get(ws))
        .layer(DefaultBodyLimit::max(LIMIT + 131072));
    let port = std::env::var("STT_PORT")
        .unwrap_or_else(|_| "8787".into())
        .parse::<u16>()
        .expect("STT_PORT");
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .expect("Bind failed");
    println!("60db STT http://127.0.0.1:{port}/test");
    axum::serve(listener, app).await.unwrap();
}

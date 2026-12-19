use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use ente_core::{b64, crypto::hash, io::Md5Writer};
use uuid::Uuid;

use crate::{TestResult, net::LOCAL_HOST};

#[derive(Default)]
pub struct ObjectStoreControl {
    reads: AtomicUsize,
    interrupted: AtomicUsize,
    multipart_uploads: AtomicUsize,
    held_reads: Mutex<Option<Arc<Gate>>>,
    held_writes: Mutex<Option<Arc<Gate>>>,
}

struct Gate {
    minimum_size: u64,
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Gate {
    fn new(minimum_size: u64) -> Arc<Self> {
        Arc::new(Self {
            minimum_size,
            state: Mutex::new((0, false)),
            changed: Condvar::new(),
        })
    }
}

/// Transfers that don't finish until this is dropped.
pub struct HeldTransfers(Arc<Gate>);

impl HeldTransfers {
    pub fn wait_for(&self, count: usize) {
        let (state, _) = self
            .0
            .changed
            .wait_timeout_while(
                self.0.state.lock().unwrap_or_else(PoisonError::into_inner),
                Duration::from_secs(60),
                |(started, _)| *started < count,
            )
            .unwrap_or_else(PoisonError::into_inner);
        let started = state.0;
        drop(state);
        assert!(
            started >= count,
            "expected {count} held transfers, got {started}"
        );
    }
}

impl Drop for HeldTransfers {
    fn drop(&mut self) {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .1 = true;
        self.0.changed.notify_all();
    }
}

impl ObjectStoreControl {
    pub fn hold_reads(&self, minimum_size: u64) -> HeldTransfers {
        hold(&self.held_reads, minimum_size)
    }

    /// Holds uploads once their bytes have arrived, before they're stored.
    pub fn hold_writes(&self, minimum_size: u64) -> HeldTransfers {
        hold(&self.held_writes, minimum_size)
    }

    /// How many objects were assembled from parts.
    pub fn multipart_uploads(&self) -> usize {
        self.multipart_uploads.load(Ordering::SeqCst)
    }

    pub fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
    pub fn interrupt_reads(&self, count: usize) {
        self.interrupted.store(count, Ordering::SeqCst);
    }
}

fn hold(held: &Mutex<Option<Arc<Gate>>>, minimum_size: u64) -> HeldTransfers {
    let gate = Gate::new(minimum_size);
    *held.lock().unwrap_or_else(PoisonError::into_inner) = Some(gate.clone());
    HeldTransfers(gate)
}

/// Waits while transfers of `size` bytes are held.
fn wait_while_held(held: &Mutex<Option<Arc<Gate>>>, size: u64) {
    let gate = held.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let Some(gate) = gate.filter(|gate| size >= gate.minimum_size) else {
        return;
    };
    let mut state = gate.state.lock().unwrap_or_else(PoisonError::into_inner);
    state.0 += 1;
    gate.changed.notify_all();
    while !state.1 {
        state = gate
            .changed
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

pub struct ObjectStore {
    port: u16,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    directory: PathBuf,
    pub control: Arc<ObjectStoreControl>,
}

impl ObjectStore {
    pub fn start() -> TestResult<Self> {
        let listener = TcpListener::bind((LOCAL_HOST, 0))?;
        let port = listener.local_addr()?.port();
        let directory = std::env::temp_dir().join(format!("ente-objects-{}", Uuid::new_v4()));
        fs::create_dir(&directory)?;
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let root = directory.clone();
        let control = Arc::new(ObjectStoreControl::default());
        let worker_control = control.clone();
        let worker = thread::spawn(move || {
            let mut requests: Vec<JoinHandle<()>> = Vec::new();
            while let Ok((stream, _)) = listener.accept() {
                if worker_stop.load(Ordering::Relaxed) {
                    break;
                }
                let root = root.clone();
                let control = worker_control.clone();
                requests.retain(|request| !request.is_finished());
                requests.push(thread::spawn(move || {
                    let _ = handle(stream, &root, &control);
                }));
            }
            for request in requests {
                let _ = request.join();
            }
        });
        Ok(Self {
            port,
            stop,
            worker: Some(worker),
            directory,
            control,
        })
    }

    pub fn endpoint(&self) -> String {
        format!("http://{LOCAL_HOST}:{}", self.port)
    }
}

impl Drop for ObjectStore {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect((LOCAL_HOST, self.port));
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = fs::remove_dir_all(&self.directory);
    }
}

fn handle(stream: TcpStream, root: &Path, control: &ObjectStoreControl) -> TestResult {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut input = BufReader::new(stream);
    let mut line = String::new();
    input.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().ok_or("missing method")?.to_owned();
    let target = words.next().ok_or("missing target")?;
    let (target, query) = target.split_once('?').unwrap_or((target, ""));
    let query: HashMap<String, String> = query
        .split('&')
        .map(|parameter| parameter.split_once('=').unwrap_or((parameter, "")))
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
    let name: String = hash::hash(target.as_bytes(), Some(32), None)?
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let path = root.join(&name);
    let mut length = 0u64;
    let mut expected_md5 = None;
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Err("incomplete headers".into());
        }
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse()?;
            } else if name.eq_ignore_ascii_case("content-md5") {
                expected_md5 = Some(value.trim().to_owned());
            }
        }
    }
    let upload = query
        .get("uploadId")
        .map(|id| Uuid::parse_str(id).map(|id| root.join(format!("{name}.{id}.upload"))))
        .transpose()?;
    if let Some(upload) = &upload
        && !upload.is_dir()
    {
        respond(input.get_mut(), "404 Not Found", 0)?;
        return Ok(());
    }
    match method.as_str() {
        "OPTIONS" => respond(input.get_mut(), "204 No Content", 0)?,
        "POST" if query.contains_key("uploads") => {
            let id = Uuid::new_v4();
            fs::create_dir(root.join(format!("{name}.{id}.upload")))?;
            let body = format!(
                "<InitiateMultipartUploadResult><UploadId>{id}</UploadId></InitiateMultipartUploadResult>"
            );
            respond_xml(input.get_mut(), "200 OK", &body)?;
        }
        "POST" if let Some(upload) = upload => {
            let mut request = String::new();
            (&mut input).take(length).read_to_string(&mut request)?;
            let temporary = root.join(format!("{name}.{}.part", Uuid::new_v4()));
            if assemble(&upload, &request, &temporary)? {
                fs::rename(temporary, path)?;
                fs::remove_dir_all(upload)?;
                control.multipart_uploads.fetch_add(1, Ordering::SeqCst);
                let body = "<CompleteMultipartUploadResult></CompleteMultipartUploadResult>";
                respond_xml(input.get_mut(), "200 OK", body)?;
            } else {
                let body = "<Error><Code>InvalidPart</Code></Error>";
                respond_xml(input.get_mut(), "400 Bad Request", body)?;
            }
        }
        "PUT" => {
            let path = match (upload, query.get("partNumber")) {
                (Some(upload), Some(number)) => upload.join(number.parse::<u32>()?.to_string()),
                _ => path,
            };
            let temporary = root.join(format!("{name}.{}.part", Uuid::new_v4()));
            let mut file = Md5Writer::new(File::create(&temporary)?);
            let received = io::copy(&mut (&mut input).take(length), &mut file)?;
            if received != length {
                fs::remove_file(temporary)?;
                return Err("incomplete upload".into());
            }
            let (file, md5) = file.finalize();
            file.sync_all()?;
            drop(file);
            if expected_md5.is_some_and(|expected| expected != b64::encode(&md5)) {
                fs::remove_file(temporary)?;
                let body = "<Error><Code>BadDigest</Code></Error>";
                respond_xml(input.get_mut(), "400 Bad Request", body)?;
                return Ok(());
            }
            wait_while_held(&control.held_writes, length);
            fs::rename(temporary, path)?;
            let headers = format!("ETag: {}\r\n", etag(&md5));
            respond_with(input.get_mut(), "200 OK", &headers, 0)?;
        }
        "HEAD" => match fs::metadata(path) {
            Ok(meta) => respond(input.get_mut(), "200 OK", meta.len())?,
            Err(_) => respond(input.get_mut(), "404 Not Found", 0)?,
        },
        "GET" => {
            control.reads.fetch_add(1, Ordering::SeqCst);
            let Ok(mut file) = File::open(path) else {
                respond(input.get_mut(), "404 Not Found", 0)?;
                return Ok(());
            };
            if control
                .interrupted
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                return Ok(());
            }
            respond(input.get_mut(), "200 OK", file.metadata()?.len())?;
            wait_while_held(&control.held_reads, file.metadata()?.len());
            let mut buffer = vec![0; 64 * 1024];
            loop {
                let read = file.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                input.get_mut().write_all(&buffer[..read])?;
            }
        }
        _ => respond(input.get_mut(), "405 Method Not Allowed", 0)?,
    }
    Ok(())
}

/// Joins the parts a `CompleteMultipartUpload` document lists into `output`.
/// `false` when it doesn't list every stored part, in order, by its ETag.
fn assemble(upload: &Path, request: &str, output: &Path) -> TestResult<bool> {
    let mut output = File::create(output)?;
    let mut count = 0;
    for part in request.split("<Part>").skip(1) {
        count += 1;
        let Ok(bytes) = fs::read(upload.join(count.to_string())) else {
            return Ok(false);
        };
        let mut writer = Md5Writer::new(&mut output);
        writer.write_all(&bytes)?;
        let etag = etag(&writer.finalize().1);
        if !part.contains(&format!("<PartNumber>{count}</PartNumber>"))
            || !part.contains(&format!("<ETag>{etag}</ETag>"))
        {
            return Ok(false);
        }
    }
    Ok(count > 0 && fs::read_dir(upload)?.count() == count)
}

fn etag(md5: &[u8]) -> String {
    let hex: String = md5.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("\"{hex}\"")
}

fn respond(stream: &mut TcpStream, status: &str, length: u64) -> io::Result<()> {
    respond_with(stream, status, "", length)
}

fn respond_xml(stream: &mut TcpStream, status: &str, body: &str) -> io::Result<()> {
    let headers = "Content-Type: application/xml\r\n";
    respond_with(stream, status, headers, body.len() as u64)?;
    stream.write_all(body.as_bytes())
}

fn respond_with(
    stream: &mut TcpStream,
    status: &str,
    headers: &str,
    length: u64,
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {length}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, PUT\r\nAccess-Control-Allow-Headers: Content-Type, Content-MD5, X-Client-Package, X-Client-Version\r\n{headers}Connection: close\r\n\r\n"
    )
}

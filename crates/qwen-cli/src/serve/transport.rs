//! One admitted HTTP worker communicates with the resident owner. This separates
//! ownership, not admission policy: no new connection overlaps response cleanup.
//! A backend that schedules several requests (`max_active() > 1`) instead gets
//! [`Connection::poll_batched`] and a non-blocking, unacknowledged owner sink.

use super::http::{
    self, BackendFailure, GenerationBackend, GenerationOutcome, GenerationSink, PreparedResponse,
};
use super::items::{ServeError, ServeRequest};
use super::owner_activity::ActivityGuard;
use super::request_profile::RequestProfile;
use super::trace::TraceSubscriber;
use crate::ordinary_executor::ExecutionControl;
use anyhow::{Context, Result};
use std::io;
use std::net::{Shutdown, TcpStream};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::thread::{JoinHandle, Thread};
use std::time::Duration;

pub(super) const POLL: Duration = Duration::from_millis(10);
const CHUNK_BYTES: usize = 4096;
const PIECE_CAPACITY: usize = 2;
/// Batched owners never wait for a piece acknowledgement; this channel depth
/// is the client's credit before the owner parks its request.
const BATCH_PIECE_CAPACITY: usize = 8;
const WORKER_STACK_BYTES: usize = 2 * 1024 * 1024;
// Two queued chunks, one producer chunk, one consumer chunk. Double their
// payload size for allocator slack and small channel/control metadata. Request
// storage is shared, not copied. Reserve the worker's complete configured stack
// too: pages not yet touched may be absent from the process memory signal.
pub(super) const BUFFER_RESERVE_BYTES: u64 =
    (WORKER_STACK_BYTES + (PIECE_CAPACITY + 2) * CHUNK_BYTES * 2) as u64;
// Batched: the deeper channel plus one owner-queued piece of chunks.
const BATCH_BUFFER_RESERVE_BYTES: u64 =
    (WORKER_STACK_BYTES + (BATCH_PIECE_CAPACITY + 3) * CHUNK_BYTES * 2) as u64;

struct Control {
    timing: super::lifecycle_timing::Trace,
    execution: ExecutionControl,
    owner: Thread,
    server: Option<super::control::ExecutionGate>,
}

impl Control {
    fn cancel(&self) {
        self.execution.cancel();
        self.owner.unpark();
    }

    fn checkpoint(&self) -> io::Result<()> {
        if let Some(server) = &self.server {
            server
                .checkpoint()
                .map_err(|cause| aborted(cause.to_string()))?;
        }
        self.execution
            .checkpoint()
            .map_err(|_| aborted("HTTP subscriber stopped"))?;
        crate::shutdown::checkpoint().map_err(|error| aborted(error.to_string()))
    }
}

fn aborted(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::ConnectionAborted, message.into())
}

struct CancelOnDrop(Arc<Control>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct Work {
    prepared: Arc<PreparedResponse>,
    pieces: SyncSender<Piece>,
    processed: Receiver<()>,
    terminal: SyncSender<Result<GenerationOutcome, BackendFailure>>,
    control: Arc<Control>,
    _activity: Arc<ActivityGuard>,
    extra_cpu_reserve: u64,
}

struct OwnerSink {
    pieces: SyncSender<Piece>,
    processed: Receiver<()>,
    control: Arc<Control>,
    extra_cpu_reserve: u64,
}

struct Piece {
    bytes: Vec<u8>,
    new_piece_bytes: Option<usize>,
    last: bool,
    /// The token id, on the fragment that starts a token's piece.
    token: Option<i32>,
}

impl OwnerSink {
    fn send_chunk(&mut self, mut pending: Piece, mut wait: impl FnMut()) -> io::Result<()> {
        loop {
            self.tick()?;
            match self.pieces.try_send(pending) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(_)) => {
                    self.control.cancel();
                    return Err(aborted("HTTP piece receiver stopped"));
                }
                Err(TrySendError::Full(bytes)) => {
                    pending = bytes;
                    #[cfg(test)]
                    super::signal_tests::bridge_wait_observed();
                    wait();
                }
            }
        }
    }
}

impl GenerationSink for OwnerSink {
    fn cancellation_flag(&self) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        Some(self.control.execution.cancellation_flag())
    }
    fn transport_reserve_bytes(&self) -> u64 {
        BUFFER_RESERVE_BYTES + self.extra_cpu_reserve
    }

    fn piece(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.send_piece(None, bytes)
    }

    fn token(&mut self, id: i32, bytes: &[u8]) -> io::Result<()> {
        self.send_piece(Some(id), bytes)
    }

    fn tick(&mut self) -> io::Result<()> {
        self.control.checkpoint()
    }
}

impl OwnerSink {
    fn send_piece(&mut self, token: Option<i32>, bytes: &[u8]) -> io::Result<()> {
        self.tick()?;
        let chunks = bytes.chunks(CHUNK_BYTES);
        // A token whose piece is empty still travels: its id frames output.
        let count = chunks.len().max(usize::from(token.is_some()));
        let mut sent = false;
        for (index, chunk) in chunks.enumerate() {
            sent = true;
            // Receiving a piece or cancelling unparks the owner; the timeout
            // also observes process shutdown signals.
            self.send_chunk(
                Piece {
                    bytes: chunk.to_vec(),
                    new_piece_bytes: (index == 0).then_some(bytes.len()),
                    last: index + 1 == count,
                    token: if index == 0 { token } else { None },
                },
                || std::thread::park_timeout(POLL),
            )?;
        }
        if !sent && token.is_some() {
            self.send_chunk(
                Piece {
                    bytes: Vec::new(),
                    new_piece_bytes: Some(0),
                    last: true,
                    token,
                },
                || std::thread::park_timeout(POLL),
            )?;
        }
        if count > 0 {
            loop {
                self.tick()?;
                match self.processed.recv_timeout(POLL) {
                    Ok(()) => break,
                    Err(RecvTimeoutError::Timeout) => {
                        #[cfg(test)]
                        super::signal_tests::bridge_wait_observed();
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(aborted("HTTP piece processing stopped"));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Non-blocking owner sink for scheduled requests (no acknowledgement wait).
struct OwnerBatchSink {
    pieces: SyncSender<Piece>,
    queued: std::collections::VecDeque<Piece>,
    terminal: SyncSender<Result<GenerationOutcome, BackendFailure>>,
    control: Arc<Control>,
    _activity: Arc<ActivityGuard>,
    extra_cpu_reserve: u64,
}

impl super::batching::BatchSink for OwnerBatchSink {
    fn lifecycle(&self) -> super::lifecycle_timing::Trace {
        self.control.timing.clone()
    }
    fn cancellation_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.control.execution.cancellation_flag()
    }
    fn transport_reserve_bytes(&self) -> u64 {
        BATCH_BUFFER_RESERVE_BYTES + self.extra_cpu_reserve
    }
    fn check(&self) -> io::Result<()> {
        self.control.checkpoint()
    }
    fn queue(&mut self, bytes: &[u8]) {
        self.queue_piece(None, bytes);
    }
    fn queue_token(&mut self, id: i32, bytes: &[u8]) {
        self.queue_piece(Some(id), bytes);
    }
    fn flush(&mut self) -> io::Result<bool> {
        while let Some(piece) = self.queued.pop_front() {
            match self.pieces.try_send(piece) {
                Ok(()) => {}
                Err(TrySendError::Full(piece)) => {
                    self.queued.push_front(piece);
                    return Ok(false);
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.control.cancel();
                    return Err(aborted("HTTP piece receiver stopped"));
                }
            }
        }
        Ok(true)
    }
    fn complete(mut self: Box<Self>, result: Result<GenerationOutcome, BackendFailure>) {
        let _ = self.flush();
        let _ = self.terminal.try_send(result);
        // Closing the piece stream follows publishing the terminal, as in
        // the serial owner: the subscriber drains pieces before inspecting it.
        drop(self);
    }
}

impl OwnerBatchSink {
    fn queue_piece(&mut self, token: Option<i32>, bytes: &[u8]) {
        self.control
            .timing
            .mark(super::lifecycle_timing::Stage::FirstRawPiece);
        let chunks = bytes.chunks(CHUNK_BYTES);
        let count = chunks.len();
        for (index, chunk) in chunks.enumerate() {
            self.queued.push_back(Piece {
                bytes: chunk.to_vec(),
                new_piece_bytes: (index == 0).then_some(bytes.len()),
                last: index + 1 == count,
                // The id rides on the fragment that starts the piece.
                token: if index == 0 { token } else { None },
            });
        }
        // A token whose piece is empty still travels: its id frames output.
        if count == 0 && token.is_some() {
            self.queued.push_back(Piece {
                bytes: Vec::new(),
                new_piece_bytes: Some(0),
                last: true,
                token,
            });
        }
    }
}

struct HttpProxy {
    model_id: String,
    profile: RequestProfile,
    work: SyncSender<Work>,
    control: Arc<Control>,
    activity: Arc<ActivityGuard>,
    extra_cpu_reserve: u64,
    /// Headroom the HTTP side's output buffers admit against.
    headroom: super::http::Headroom,
    /// The owner schedules this request with others: deeper piece channel,
    /// no per-piece acknowledgement, wake the owner on submission.
    batched: bool,
    /// Full-prompt tokenization on this worker when the family offers it.
    prompt_tokens: Option<http::PromptTokens>,
}

impl GenerationBackend for HttpProxy {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn request_profile(&self) -> RequestProfile {
        self.profile.clone()
    }

    fn output_headroom(&self) -> super::http::Headroom {
        self.headroom
    }

    /// The owner's family renders here, once, with its boundaries.
    fn render_prepared(
        &self,
        request: &ServeRequest,
    ) -> Result<(String, Option<super::http::PromptBoundaries>), ServeError> {
        self.profile.render_prepared(request)
    }
    fn prompt_tokens(&self) -> Option<http::PromptTokens> {
        self.prompt_tokens.clone()
    }
    fn render_and_tokenize_prepared(
        &self,
        request: &ServeRequest,
    ) -> Result<
        (
            String,
            Option<super::http::PromptBoundaries>,
            Option<Vec<u32>>,
        ),
        ServeError,
    > {
        let render_span = super::lifecycle_timing::Span::current("render", 0, 0);
        // A family that renders segments (Qwen4) produces exact ids itself.
        if let Some(rendered) = self.profile.render_ids(request) {
            let (prompt, ids) = rendered?;
            drop(render_span);
            return Ok((prompt, None, Some(ids)));
        }
        let (prompt, boundaries) = self.render_prepared(request)?;
        drop(render_span);
        let tokens = match &self.prompt_tokens {
            Some(p) if http::worker_tokenize_enabled() => {
                let _span = super::lifecycle_timing::Span::current("tokenize_full", 0, 0);
                Some(if let Some(cache) = &p.prefix_cache {
                    cache.encode(request, &prompt)?
                } else {
                    super::decode_loop::encode_checked(
                        p.tokenizer.as_ref(),
                        &prompt,
                        p.add_special,
                        p.vocab_size,
                        p.family,
                    )?
                })
            }
            _ => None,
        };
        Ok((prompt, boundaries, tokens))
    }

    /// Worker-side failures after generation (partition) reach the owner
    /// with this connection's completion.
    fn request_failed_on_server(&mut self) {
        self.activity.mark_server_failure();
    }

    fn generate(
        &mut self,
        _request: &ServeRequest,
        _prompt: &str,
        _sink: &mut dyn GenerationSink,
    ) -> Result<GenerationOutcome, BackendFailure> {
        Err(ServeError::server_error("HTTP transport requires owned preparation").into())
    }

    fn generate_prepared(
        &mut self,
        prepared: Arc<PreparedResponse>,
        sink: &mut dyn GenerationSink,
    ) -> Result<GenerationOutcome, BackendFailure> {
        self.control.checkpoint().map_err(BackendFailure::Aborted)?;
        let (pieces, incoming) = sync_channel(if self.batched {
            BATCH_PIECE_CAPACITY
        } else {
            PIECE_CAPACITY
        });
        let (terminal, outcome) = sync_channel(1);
        let (acknowledge, processed) = sync_channel(1);
        self.control
            .timing
            .mark(super::lifecycle_timing::Stage::Enqueued);
        self.work
            .try_send(Work {
                prepared,
                pieces,
                processed,
                terminal,
                control: Arc::clone(&self.control),
                _activity: Arc::clone(&self.activity),
                extra_cpu_reserve: self.extra_cpu_reserve,
            })
            .map_err(|_| ServeError::server_error("HTTP model owner unavailable"))?;
        if self.batched {
            self.control.owner.unpark();
        }
        loop {
            self.control.checkpoint().map_err(BackendFailure::Aborted)?;
            match incoming.recv_timeout(POLL) {
                Ok(piece) => {
                    self.control.owner.unpark();
                    sink.token_fragment(piece.token, &piece.bytes, piece.new_piece_bytes)
                        .map_err(BackendFailure::Aborted)?;
                    if piece.last && !self.batched {
                        acknowledge.try_send(()).map_err(|_| {
                            BackendFailure::Aborted(aborted(
                                "model owner stopped before piece acknowledgement",
                            ))
                        })?;
                    }
                }
                Err(RecvTimeoutError::Timeout) => sink.tick().map_err(BackendFailure::Aborted)?,
                Err(RecvTimeoutError::Disconnected) => {
                    return outcome.try_recv().unwrap_or_else(|_| {
                        Err(ServeError::server_error("model owner stopped without outcome").into())
                    });
                }
            }
        }
    }
}

struct Worker {
    socket: TcpStream,
    control: Arc<Control>,
    thread: Option<JoinHandle<io::Result<()>>>,
}

#[derive(Debug)]
pub(super) struct WorkerPanicked;
impl std::fmt::Display for WorkerPanicked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HTTP request worker panicked")
    }
}
impl std::error::Error for WorkerPanicked {}

impl Worker {
    fn stop(&self) {
        self.control.cancel();
        let _ = self.socket.shutdown(Shutdown::Both);
    }

    fn join(&mut self) -> Result<()> {
        let result = self
            .thread
            .take()
            .expect("worker joined once")
            .join()
            .map_err(|_| WorkerPanicked)?;
        if let Err(error) = result {
            tracing::info!(target: "qwen_diag", "serve: connection aborted: {error}");
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop();
            let _ = self.join();
        }
    }
}

fn execute(work: Work, backend: &mut dyn GenerationBackend) {
    let mut sink = OwnerSink {
        pieces: work.pieces,
        processed: work.processed,
        control: work.control,
        extra_cpu_reserve: work.extra_cpu_reserve,
    };
    let result = match sink.tick() {
        Ok(()) => backend.generate_prepared(work.prepared, &mut sink),
        Err(error) => Err(BackendFailure::Aborted(error)),
    };
    if let Err(BackendFailure::Serve(error)) = &result
        && error.status >= 500
    {
        backend.request_failed_on_server();
    }
    let _ = work.terminal.try_send(result);
    // Closing the piece stream follows publishing the terminal. The subscriber
    // drains prior pieces before inspecting it, including on generation errors.
    drop(sink);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Polled {
    Idle,
    Submitted,
    Settled,
}

pub(super) struct Connection {
    incoming: Option<Receiver<Work>>,
    worker: Worker,
    _execution: Option<super::control::ExecutionPermit>,
    _prepare: Option<PreparePermit>,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum StartFault {
    Clone,
    Spawn,
    WorkerPanic,
}
#[cfg(test)]
std::thread_local! { static START_FAULT: std::cell::Cell<Option<StartFault>> = const { std::cell::Cell::new(None) }; }
#[cfg(test)]
pub(super) fn inject_start_fault(fault: StartFault) {
    START_FAULT.set(Some(fault));
}
#[cfg(test)]
std::thread_local! { static PROXY_HEADROOM: std::cell::Cell<Option<super::http::Headroom>> = const { std::cell::Cell::new(None) }; }
/// The next connection started on this thread admits its HTTP-side output
/// against `headroom` (tests).
#[cfg(test)]
pub(super) fn inject_proxy_headroom(headroom: super::http::Headroom) {
    PROXY_HEADROOM.set(Some(headroom));
}

/// Immutable preparation state; never borrows the resident inference backend.
#[derive(Clone)]
pub(super) struct PrepareFactory {
    model_id: String,
    profile: RequestProfile,
    tokens: Option<http::PromptTokens>,
    dispatch: Thread,
    trace: Option<super::trace::TraceFactory>,
    admission: super::owner_activity::Admission,
    permits: Arc<super::AcceptSlots>,
    reserve: u64,
}
struct PreparePermit(Arc<super::AcceptSlots>);
impl Drop for PreparePermit {
    fn drop(&mut self) {
        self.0.release();
    }
}
impl PrepareFactory {
    pub(super) fn new(
        backend: &dyn GenerationBackend,
        trace: Option<super::trace::TraceFactory>,
        admission: super::owner_activity::Admission,
    ) -> Self {
        Self {
            model_id: backend.model_id().to_owned(),
            profile: backend.request_profile(),
            tokens: backend.prompt_tokens(),
            dispatch: std::thread::current(),
            trace,
            admission,
            permits: Arc::new(super::AcceptSlots::new(backend.max_active())),
            // Pending CPU preparations have not reached the scheduler yet.
            // Each admitted caller conservatively covers the whole early pool.
            reserve: backend.max_active() as u64 * 128 * 1024 * 1024,
        }
    }
    /// None leaves the socket in the existing bounded arrival queue.
    pub(super) fn start(&self, stream: TcpStream) -> Result<Result<Connection, TcpStream>> {
        if !self.permits.try_reserve() {
            return Ok(Err(stream));
        }
        let permit = PreparePermit(Arc::clone(&self.permits));
        let guard = self
            .admission
            .try_admit()
            .context("HTTP preparation admission is closed")?;
        let mut connection = Connection::spawn(
            stream,
            self.model_id.clone(),
            self.profile.clone(),
            self.trace.as_ref().map(|t| t.subscriber()),
            guard,
            None,
            None,
            self.reserve,
            true,
            self.tokens.clone(),
            Some(self.dispatch.clone()),
        )?;
        connection._prepare = Some(permit);
        Ok(Ok(connection))
    }
}

impl Connection {
    pub(super) fn start(
        stream: TcpStream,
        backend: &dyn GenerationBackend,
        trace: Option<TraceSubscriber>,
        guard: ActivityGuard,
    ) -> Result<Self> {
        Self::spawn(
            stream,
            backend.model_id().to_owned(),
            backend.request_profile(),
            trace,
            guard,
            None,
            None,
            0,
            false,
            backend.prompt_tokens(),
            None,
        )
    }

    /// A connection whose request the backend schedules with others
    /// ([`GenerationBackend::max_active`] above one); see [`Self::poll_batched`].
    pub(super) fn start_batched(
        stream: TcpStream,
        backend: &dyn GenerationBackend,
        trace: Option<TraceSubscriber>,
        guard: ActivityGuard,
    ) -> Result<Self> {
        Self::spawn(
            stream,
            backend.model_id().to_owned(),
            backend.request_profile(),
            trace,
            guard,
            None,
            None,
            0,
            true,
            backend.prompt_tokens(),
            None,
        )
    }

    pub(super) fn prepared(
        stream: TcpStream,
        model_id: String,
        profile: RequestProfile,
        trace: Option<TraceSubscriber>,
        guard: ActivityGuard,
        request: http::HttpRequest,
        execution: super::control::ExecutionPermit,
        extra_cpu_reserve: u64,
    ) -> Result<Self> {
        Self::spawn(
            stream,
            model_id,
            profile,
            trace,
            guard,
            Some(request),
            Some(execution),
            extra_cpu_reserve,
            false,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        stream: TcpStream,
        model_id: String,
        profile: RequestProfile,
        trace: Option<TraceSubscriber>,
        guard: ActivityGuard,
        request: Option<http::HttpRequest>,
        execution: Option<super::control::ExecutionPermit>,
        extra_cpu_reserve: u64,
        batched: bool,
        prompt_tokens: Option<http::PromptTokens>,
        dispatch: Option<Thread>,
    ) -> Result<Self> {
        #[cfg(test)]
        let fault = START_FAULT.take();
        #[cfg(test)]
        anyhow::ensure!(
            fault != Some(StartFault::Clone),
            "injected socket clone failure"
        );
        let socket = stream.try_clone().context("clone HTTP shutdown handle")?;
        let control = Arc::new(Control {
            timing: super::lifecycle_timing::current(),
            execution: ExecutionControl::default(),
            server: execution
                .as_ref()
                .map(super::control::ExecutionPermit::gate),
            owner: execution.as_ref().map_or_else(
                || dispatch.unwrap_or_else(std::thread::current),
                super::control::ExecutionPermit::owner,
            ),
        });
        let (sender, incoming) = sync_channel(1);
        let extra_cpu_reserve = extra_cpu_reserve.saturating_add(control.timing.reserve_bytes());
        let mut proxy = HttpProxy {
            model_id,
            profile,
            work: sender,
            control: Arc::clone(&control),
            activity: Arc::new(guard),
            extra_cpu_reserve,
            headroom: qwen_llm::metal::effective_host_memory_remaining_bytes,
            batched,
            prompt_tokens,
        };
        #[cfg(test)]
        if let Some(headroom) = PROXY_HEADROOM.take() {
            proxy.headroom = headroom;
        }
        let cancel = CancelOnDrop(Arc::clone(&control));
        #[cfg(test)]
        anyhow::ensure!(
            fault != Some(StartFault::Spawn),
            "injected thread spawn failure"
        );
        let thread = std::thread::Builder::new()
            .name("qwen-http-request".into())
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || {
                let _cancel = cancel;
                let timing = proxy.control.timing.clone();
                let _lifecycle = timing.enter();
                #[cfg(test)]
                assert!(
                    fault != Some(StartFault::WorkerPanic),
                    "injected HTTP worker panic"
                );
                let result = match request {
                    Some(request) => http::handle_request(&stream, &mut proxy, trace, request),
                    None => http::handle_connection(&stream, &mut proxy, trace),
                };
                timing.finish();
                result
            })
            .context("spawn HTTP request worker")?;
        Ok(Self {
            incoming: Some(incoming),
            _execution: execution,
            _prepare: None,
            worker: Worker {
                socket,
                control,
                thread: Some(thread),
            },
        })
    }

    /// Advance only from the resident owner; true means the CPU worker is joined.
    pub(super) fn advance(
        &mut self,
        backend: &mut dyn GenerationBackend,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<bool> {
        checkpoint()?;
        match self
            .incoming
            .as_ref()
            .expect("connection not settled")
            .recv_timeout(POLL)
        {
            Ok(work) => {
                checkpoint()?;
                execute(work, backend);
                Ok(false)
            }
            Err(RecvTimeoutError::Timeout) => Ok(false),
            Err(RecvTimeoutError::Disconnected) => {
                self.incoming.take();
                self.worker.join()?;
                Ok(true)
            }
        }
    }

    /// Take ready work without borrowing the backend or joining a worker.
    /// Disconnection and worker failures remain for ordinary loop settlement.
    pub(super) fn take_batched_job(&mut self) -> Option<super::batching::Job> {
        self.incoming.as_ref()?.try_recv().ok().map(batch_job)
    }

    /// Batched owner: hand a received request to the backend's scheduler
    /// without waiting. Settled means the CPU worker is joined.
    pub(super) fn poll_batched(&mut self, backend: &mut dyn GenerationBackend) -> Result<Polled> {
        match self
            .incoming
            .as_ref()
            .expect("connection not settled")
            .try_recv()
        {
            Ok(work) => {
                backend.submit(batch_job(work));
                Ok(Polled::Submitted)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(Polled::Idle),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.incoming.take();
                self.worker.join()?;
                Ok(Polled::Settled)
            }
        }
    }

    pub(super) fn stop_and_join(mut self) -> Result<()> {
        self.incoming.take();
        if self.worker.thread.is_some() {
            self.worker.stop();
            self.worker.join()?;
        }
        Ok(())
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // Release queued work before Worker stops sockets and joins the producer.
        self.incoming.take();
    }
}

#[cfg(test)]
pub(super) fn handle_connection(
    stream: TcpStream,
    backend: &mut dyn GenerationBackend,
    trace: Option<TraceSubscriber>,
    guard: ActivityGuard,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<()> {
    let mut connection = Connection::start(stream, backend, trace, guard)?;
    let result = (|| {
        while !connection.advance(backend, &mut checkpoint)? {}
        Ok(())
    })();
    connection.stop_and_join()?;
    result
}

#[cfg(test)]
mod tests;

fn batch_job(work: Work) -> super::batching::Job {
    work.control
        .timing
        .mark(super::lifecycle_timing::Stage::Dequeued);
    super::batching::Job {
        prepared: work.prepared,
        sink: Box::new(OwnerBatchSink {
            pieces: work.pieces,
            queued: Default::default(),
            terminal: work.terminal,
            control: work.control,
            _activity: work._activity,
            extra_cpu_reserve: work.extra_cpu_reserve,
        }),
    }
}

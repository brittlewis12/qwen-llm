use super::*;
use crate::serve::events::Usage;
use crate::serve::output_partition::GenerationEnd;
use crate::serve::owner_activity::OwnerActivity;
use qwen_llm::tokenizer::{TokError, Tokenize};
use std::sync::mpsc::channel;

const WAIT: Duration = Duration::from_secs(2);

fn control() -> Arc<Control> {
    Arc::new(Control {
        timing: super::super::lifecycle_timing::Trace::default(),
        execution: ExecutionControl::default(),
        server: None,
        owner: std::thread::current(),
    })
}

fn outcome() -> GenerationOutcome {
    GenerationOutcome {
        end: GenerationEnd::TokenLimit,
        usage: Usage {
            input_tokens: 1,
            output_tokens: 1,
            cached_tokens: 0,
        },
        stats: None,
    }
}

struct Backend<F>(F);
impl<F: FnMut(&mut dyn GenerationSink) -> Result<GenerationOutcome, BackendFailure>>
    GenerationBackend for Backend<F>
{
    fn model_id(&self) -> &str {
        "test"
    }
    fn request_profile(&self) -> RequestProfile {
        RequestProfile::test_qwen()
    }
    fn generate(
        &mut self,
        _request: &ServeRequest,
        _prompt: &str,
        sink: &mut dyn GenerationSink,
    ) -> Result<GenerationOutcome, BackendFailure> {
        (self.0)(sink)
    }
}

fn pipeline() -> (OwnerActivity, HttpProxy, Receiver<Work>) {
    let activity = OwnerActivity::default();
    let guard = activity.admission().try_admit().unwrap();
    let (work, incoming) = sync_channel(1);
    (
        activity,
        HttpProxy {
            extra_cpu_reserve: 0,
            headroom: || Some(1 << 30),
            model_id: "test".into(),
            profile: RequestProfile::test_qwen(),
            work,
            control: control(),
            activity: Arc::new(guard),
            batched: false,
            prompt_tokens: None,
        },
        incoming,
    )
}

struct ByteTokenizer;
impl Tokenize for ByteTokenizer {
    fn encode(&self, text: &str, _: bool) -> Result<Vec<i32>, TokError> {
        Ok(text.bytes().map(i32::from).collect())
    }
    fn try_decode_piece_bytes(&self, token: i32) -> Result<Vec<u8>, TokError> {
        Ok(vec![
            u8::try_from(token).map_err(|_| TokError::InvalidToken(token))?,
        ])
    }
    fn try_decode_piece(&self, token: i32) -> Result<String, TokError> {
        Ok(String::from_utf8_lossy(&self.try_decode_piece_bytes(token)?).into_owned())
    }
    fn try_decode(&self, tokens: &[i32]) -> Result<String, TokError> {
        Ok(
            String::from_utf8_lossy(&tokens.iter().map(|t| *t as u8).collect::<Vec<_>>())
                .into_owned(),
        )
    }
    fn decode(&self, tokens: &[i32]) -> String {
        self.try_decode(tokens).unwrap()
    }
    fn n_vocab(&self) -> u32 {
        256
    }
    fn bos(&self) -> Option<i32> {
        None
    }
    fn eos(&self) -> Option<i32> {
        Some(0)
    }
}

#[test]
fn worker_tokenizes_the_prepared_prompt_off_the_owner() {
    let (_activity, mut proxy, _incoming) = pipeline();
    proxy.prompt_tokens = Some(http::PromptTokens {
        prefix_cache: None,
        tokenizer: Arc::new(ByteTokenizer),
        add_special: false,
        vocab_size: 256,
        family: "test",
    });
    let profile = RequestProfile::test_qwen();
    let request = profile
        .parse(&serde_json::json!({
            "model":"test","input":"x","max_output_tokens":4
        }))
        .unwrap();
    let (prompt, _boundaries, tokens) = proxy
        .render_and_tokenize_prepared(&request)
        .expect("worker prepare");
    assert_eq!(
        tokens,
        Some(prompt.bytes().map(u32::from).collect::<Vec<_>>())
    );
}

fn prepared() -> Arc<PreparedResponse> {
    let request =
        crate::serve::items::parse_request(&serde_json::json!({"model":"test", "input":"hi"}))
            .unwrap();
    Arc::new(PreparedResponse {
        validated: crate::serve::request_profile::RequestProfile::test_qwen()
            .validate(request)
            .unwrap(),
        prompt: "already rendered".into(),
        boundaries: None,
        tokens: None,
    })
}

struct Collect(Vec<u8>);
impl GenerationSink for Collect {
    fn piece(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0.extend_from_slice(bytes);
        Ok(())
    }
    fn tick(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn bridge_reservation_covers_stack_and_all_live_chunk_slots() {
    assert!(
        BUFFER_RESERVE_BYTES >= (WORKER_STACK_BYTES + (PIECE_CAPACITY + 2) * CHUNK_BYTES) as u64
    );
}

#[test]
fn owner_sink_includes_control_allowance_exactly_once() {
    for extra_cpu_reserve in [
        0,
        super::super::control::STATIC_CPU_RESERVE_BYTES,
        super::super::control::CPU_RESERVE_BYTES,
    ] {
        let (pieces, _) = sync_channel(1);
        let (_, processed) = sync_channel(1);
        let sink = OwnerSink {
            pieces,
            processed,
            control: control(),
            extra_cpu_reserve,
        };
        let expected = BUFFER_RESERVE_BYTES + extra_cpu_reserve;
        assert_eq!(sink.transport_reserve_bytes(), expected);
        super::super::transport_memory::admit_resident_transport(
            sink.transport_reserve_bytes(),
            Some(expected),
        )
        .unwrap();
        assert!(
            super::super::transport_memory::admit_resident_transport(
                sink.transport_reserve_bytes(),
                Some(expected - 1)
            )
            .is_err()
        );
        let scratch = 1024;
        let safety = 512;
        let signals = qwen_llm::metal::MetalMemorySignals {
            host_budget: Some(qwen_llm::metal::HostMemoryBudget {
                physical_bytes: 1024 << 30,
                conservative_available_bytes: 1024 << 30,
                external_gap_bytes: 0,
                private_shadow_bytes: 0,
            }),
            recommended_max_bytes: scratch + safety,
            current_allocated_bytes: 0,
            process_limit_remaining_bytes: Some(scratch + safety + expected),
        };
        let admit = |cpu| {
            qwen_llm::metal::evaluate_metal_memory_admission_with_cpu_bytes(
                scratch, cpu, safety, signals, true,
            )
        };
        assert!(admit(sink.transport_reserve_bytes()).refusal().is_none());
        if extra_cpu_reserve > 0 {
            assert!(
                admit(sink.transport_reserve_bytes() + extra_cpu_reserve)
                    .refusal()
                    .is_some()
            );
        }
    }
}

#[test]
fn owner_can_settle_a_started_connection_without_dispatching_work() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (stream, _) = listener.accept().unwrap();
    let mut activity = OwnerActivity::default();
    let guard = activity.admission().try_admit().unwrap();
    let backend = Backend(|_: &mut dyn GenerationSink| panic!("no owner dispatch requested"));
    let connection = Connection::start(stream, &backend, None, guard).unwrap();
    activity.idle_if_quiet(|| panic!("started connection still owns activity"));
    connection.stop_and_join().unwrap();
    let mut completions = 0;
    activity.drain_finished(|| completions += 1);
    assert_eq!(completions, 1);
    assert!(activity.is_settled());
}

#[test]
fn explicit_owner_settlement_reports_worker_panic_after_releasing_activity() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    let mut activity = OwnerActivity::default();
    let guard = activity.admission().try_admit().unwrap();
    let (sender, incoming) = sync_channel(1);
    let thread = std::thread::spawn(move || {
        let _guard = guard;
        let _sender = sender;
        panic!("worker supervision fixture")
    });
    let connection = Connection {
        _execution: None,
        _prepare: None,
        incoming: Some(incoming),
        worker: Worker {
            socket,
            control: control(),
            thread: Some(thread),
        },
    };
    assert!(
        connection
            .stop_and_join()
            .unwrap_err()
            .to_string()
            .contains("worker panicked")
    );
    let mut completions = 0;
    activity.drain_finished(|| completions += 1);
    assert_eq!(completions, 1);
    assert!(activity.is_settled());
}

#[test]
fn full_piece_channel_waits_without_spurious_failure_or_extra_copy() {
    let (pieces, incoming) = sync_channel(1);
    pieces
        .send(Piece {
            bytes: vec![1],
            new_piece_bytes: Some(1),
            last: false,
            token: None,
        })
        .ok()
        .unwrap();
    let (_, processed) = sync_channel(1);
    let mut sink = OwnerSink {
        extra_cpu_reserve: 0,
        pieces,
        processed,
        control: control(),
    };
    let pending = vec![2; CHUNK_BYTES];
    let address = pending.as_ptr();
    let mut waits = 0;
    sink.send_chunk(
        Piece {
            bytes: pending,
            new_piece_bytes: Some(CHUNK_BYTES),
            last: true,
            token: None,
        },
        || {
            waits += 1;
            assert_eq!(incoming.try_recv().unwrap().bytes, [1]);
        },
    )
    .unwrap();
    assert_eq!(waits, 1);
    let delivered = incoming.try_recv().unwrap();
    assert_eq!(delivered.bytes.as_ptr(), address);
    assert_eq!(delivered.bytes, vec![2; CHUNK_BYTES]);
}

#[test]
fn cancellation_wakes_full_channel_without_consuming_queued_output() {
    let (pieces, incoming) = sync_channel(1);
    pieces
        .send(Piece {
            bytes: vec![1],
            new_piece_bytes: Some(1),
            last: false,
            token: None,
        })
        .ok()
        .unwrap();
    let (_, processed) = sync_channel(1);
    let control = control();
    let mut sink = OwnerSink {
        extra_cpu_reserve: 0,
        pieces,
        processed,
        control: Arc::clone(&control),
    };
    let error = sink
        .send_chunk(
            Piece {
                bytes: vec![2],
                new_piece_bytes: Some(1),
                last: true,
                token: None,
            },
            || control.cancel(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
    assert_eq!(incoming.try_recv().unwrap().bytes, [1]);
    assert!(incoming.try_recv().is_err());
}

#[test]
fn bridge_shares_preparation_and_drains_split_pieces_before_terminal() {
    for fail in [false, true] {
        let (mut activity, mut proxy, incoming) = pipeline();
        let prepared = prepared();
        let original = Arc::clone(&prepared);
        let payload = "a".repeat(CHUNK_BYTES - 1) + "\u{1f642}" + &"b".repeat(CHUNK_BYTES * 4);
        let expected = payload.as_bytes().to_vec();
        let worker = std::thread::spawn(move || {
            let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
            let mut sink = Collect(Vec::new());
            let result = proxy.generate_prepared(prepared, &mut sink);
            (sink.0, result)
        });
        let work = incoming.recv_timeout(WAIT).unwrap();
        assert!(Arc::ptr_eq(&original, &work.prepared));
        let mut backend = Backend(|sink: &mut dyn GenerationSink| {
            assert_eq!(sink.transport_reserve_bytes(), BUFFER_RESERVE_BYTES);
            sink.piece(payload.as_bytes())
                .map_err(BackendFailure::Aborted)?;
            if fail {
                Err(ServeError::server_error("after output").into())
            } else {
                Ok(outcome())
            }
        });
        execute(work, &mut backend);
        let (bytes, result) = worker.join().unwrap();
        assert_eq!(bytes, expected);
        assert_eq!(result.is_err(), fail);
        let mut calls = 0;
        activity.drain_finished(|| calls += 1);
        assert_eq!(calls, 1);
        assert!(activity.is_settled());
    }
}

#[test]
fn subscriber_heartbeats_while_waiting_and_missing_terminal_is_failure() {
    struct Heartbeat(std::sync::mpsc::Sender<()>);
    impl GenerationSink for Heartbeat {
        fn piece(&mut self, _: &[u8]) -> io::Result<()> {
            Ok(())
        }
        fn tick(&mut self) -> io::Result<()> {
            self.0.send(()).unwrap();
            Ok(())
        }
    }
    let (mut activity, mut proxy, incoming) = pipeline();
    let (tick, ticked) = channel();
    let worker = std::thread::spawn(move || {
        let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
        proxy.generate_prepared(prepared(), &mut Heartbeat(tick))
    });
    let work = incoming.recv_timeout(WAIT).unwrap();
    ticked.recv_timeout(WAIT).unwrap();
    drop(work);
    let Err(BackendFailure::Serve(error)) = worker.join().unwrap() else {
        panic!("missing terminal must fail")
    };
    assert!(error.message.contains("without outcome"));
    activity.drain_finished(|| {});
    assert!(activity.is_settled());
}

#[test]
fn failed_subscriber_cancels_but_does_not_finish_active_generation() {
    struct FailSink;
    impl GenerationSink for FailSink {
        fn piece(&mut self, _: &[u8]) -> io::Result<()> {
            Err(aborted("test disconnect"))
        }
        fn tick(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let (mut activity, mut proxy, incoming) = pipeline();
    let worker = std::thread::spawn(move || {
        let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
        proxy.generate_prepared(prepared(), &mut FailSink)
    });
    let work = incoming.recv_timeout(WAIT).unwrap();
    let control = Arc::clone(&work.control);
    let (release, released) = channel();
    let owner = std::thread::spawn(move || {
        execute(
            work,
            &mut Backend(|sink: &mut dyn GenerationSink| {
                assert!(sink.piece(b"one").is_err());
                released.recv_timeout(WAIT).unwrap();
                assert!(sink.tick().is_err());
                Err(BackendFailure::Aborted(aborted("cancelled")))
            }),
        );
    });
    assert!(matches!(
        worker.join().unwrap(),
        Err(BackendFailure::Aborted(_))
    ));
    assert!(control.execution.is_cancelled());
    activity.drain_finished(|| panic!("generation is still active"));
    activity.idle_if_quiet(|| panic!("cannot publish idle with in-flight generation"));
    release.send(()).unwrap();
    owner.join().unwrap();
    let mut completions = 0;
    activity.drain_finished(|| completions += 1);
    assert_eq!(completions, 1);
    assert!(activity.is_settled());
}

#[test]
fn cancelled_queued_work_never_calls_backend() {
    let (mut activity, mut proxy, incoming) = pipeline();
    let control = Arc::clone(&proxy.control);
    let worker = std::thread::spawn(move || {
        let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
        proxy.generate_prepared(prepared(), &mut Collect(Vec::new()))
    });
    let work = incoming.recv_timeout(WAIT).unwrap();
    control.cancel();
    execute(
        work,
        &mut Backend(|_: &mut dyn GenerationSink| panic!("cancelled work must not execute")),
    );
    assert!(matches!(
        worker.join().unwrap(),
        Err(BackendFailure::Aborted(_))
    ));
    activity.drain_finished(|| {});
    assert!(activity.is_settled());
}

/// Idle residency must not pulse after a fault: the owner reports exactly
/// the generations that ended in a server-side (5xx) failure, and nothing
/// for success, a client error or a transport abort.
#[test]
fn only_server_side_failures_are_reported_to_the_backend() {
    type Outcome = fn() -> Result<GenerationOutcome, BackendFailure>;
    struct Counting {
        result: Outcome,
        failures: usize,
    }
    impl GenerationBackend for Counting {
        fn model_id(&self) -> &str {
            "test"
        }
        fn request_profile(&self) -> RequestProfile {
            RequestProfile::test_qwen()
        }
        fn generate(
            &mut self,
            _request: &ServeRequest,
            _prompt: &str,
            _sink: &mut dyn GenerationSink,
        ) -> Result<GenerationOutcome, BackendFailure> {
            (self.result)()
        }
        fn request_failed_on_server(&mut self) {
            self.failures += 1;
        }
    }
    let cases: [(Outcome, usize); 5] = [
        (|| Ok(outcome()), 0),
        (|| Err(ServeError::server_error("fault").into()), 1),
        (
            || {
                let mut error = ServeError::server_error("memory");
                error.status = 503;
                Err(error.into())
            },
            1,
        ),
        (
            || Err(ServeError::invalid_request(None, "client").into()),
            0,
        ),
        (
            || {
                Err(BackendFailure::Aborted(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "gone",
                )))
            },
            0,
        ),
    ];
    for (result, expected) in cases {
        let (mut activity, mut proxy, incoming) = pipeline();
        let worker = std::thread::spawn(move || {
            proxy.generate_prepared(prepared(), &mut Collect(Vec::new()))
        });
        let work = incoming.recv_timeout(WAIT).unwrap();
        let mut backend = Counting {
            result,
            failures: 0,
        };
        execute(work, &mut backend);
        let _ = worker.join().unwrap();
        assert_eq!(backend.failures, expected);
        activity.drain_finished(|| {});
    }
}

#[test]
fn owner_waits_for_downstream_processing_and_cancellation_interrupts_ack_wait() {
    struct Blocked {
        entered: std::sync::mpsc::Sender<()>,
        release: Receiver<()>,
    }
    impl GenerationSink for Blocked {
        fn piece(&mut self, _: &[u8]) -> io::Result<()> {
            self.entered.send(()).unwrap();
            self.release.recv_timeout(WAIT).unwrap();
            Ok(())
        }
        fn tick(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    for cancel in [false, true] {
        let (mut activity, mut proxy, incoming) = pipeline();
        let control = Arc::clone(&proxy.control);
        let (entered, entry) = channel();
        let (release, released) = channel();
        let worker = std::thread::spawn(move || {
            let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
            proxy.generate_prepared(
                prepared(),
                &mut Blocked {
                    entered,
                    release: released,
                },
            )
        });
        let work = incoming.recv_timeout(WAIT).unwrap();
        let (advanced, advancement) = channel();
        let owner = std::thread::spawn(move || {
            execute(
                work,
                &mut Backend(|sink: &mut dyn GenerationSink| {
                    let result = sink.piece(b"close reasoning");
                    advanced.send(result.is_ok()).unwrap();
                    result.map_err(BackendFailure::Aborted)?;
                    Ok(outcome())
                }),
            )
        });
        entry.recv_timeout(WAIT).unwrap();
        assert!(
            advancement.try_recv().is_err(),
            "owner advanced before downstream processing returned"
        );
        if cancel {
            control.cancel();
            assert!(!advancement.recv_timeout(WAIT).unwrap());
            owner.join().unwrap();
            activity.idle_if_quiet(|| panic!("blocked response processing still owns activity"));
            release.send(()).unwrap();
            assert!(worker.join().unwrap().is_err());
        } else {
            release.send(()).unwrap();
            assert!(advancement.recv_timeout(WAIT).unwrap());
            owner.join().unwrap();
            assert!(worker.join().unwrap().is_ok());
        }
        let mut calls = 0;
        activity.drain_finished(|| calls += 1);
        assert_eq!(calls, 1);
        assert!(activity.is_settled());
    }
}

#[test]
fn panicking_subscriber_cancels_owner_and_releases_one_activity() {
    struct PanicSink;
    impl GenerationSink for PanicSink {
        fn piece(&mut self, _: &[u8]) -> io::Result<()> {
            panic!("test worker failure")
        }
        fn tick(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let (mut activity, mut proxy, incoming) = pipeline();
    let control = Arc::clone(&proxy.control);
    let worker = std::thread::spawn(move || {
        let _cancel = CancelOnDrop(Arc::clone(&proxy.control));
        proxy.generate_prepared(prepared(), &mut PanicSink)
    });
    let work = incoming.recv_timeout(WAIT).unwrap();
    execute(
        work,
        &mut Backend(|sink: &mut dyn GenerationSink| {
            assert!(sink.piece(b"one").is_err());
            Err(BackendFailure::Aborted(aborted("worker panic")))
        }),
    );
    assert!(worker.join().is_err());
    assert!(control.execution.is_cancelled());
    let mut calls = 0;
    activity.drain_finished(|| calls += 1);
    assert_eq!(calls, 1);
    assert!(activity.is_settled());
}

#[test]
fn real_streaming_partition_preserves_utf8_and_reasoning_across_bridge_boundaries() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let reasoning = "a".repeat(CHUNK_BYTES - 8) + "\u{1f642}" + &"b".repeat(CHUNK_BYTES - 6);
    let text = "answer \u{1f642}";
    let output = format!("<think>{reasoning}</think>{text}");
    let mut envelopes = Vec::new();
    for bridged in [false, true] {
        let output = output.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let owner = std::thread::current().id();
            let (stream, _) = listener.accept().unwrap();
            let mut backend = Backend(|sink: &mut dyn GenerationSink| {
                assert_eq!(std::thread::current().id(), owner);
                sink.piece(output.as_bytes())
                    .map_err(BackendFailure::Aborted)?;
                let mut result = outcome();
                result.end = GenerationEnd::StopToken(0);
                Ok(result)
            });
            if bridged {
                let mut activity = OwnerActivity::default();
                let guard = activity.admission().try_admit().unwrap();
                handle_connection(stream, &mut backend, None, guard, || Ok(())).unwrap();
                activity.drain_finished(|| {});
                assert!(activity.is_settled());
            } else {
                http::handle_connection(&stream, &mut backend, None).unwrap();
            }
        });
        let body = r#"{"model":"test","input":"hi","stream":true}"#;
        let mut client = TcpStream::connect(address).unwrap();
        client.set_read_timeout(Some(WAIT)).unwrap();
        client.write_all(format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        server.join().unwrap();
        assert!(response.ends_with("data: [DONE]\n\n"));
        for (event, expected) in [
            ("response.reasoning.delta", reasoning.as_str()),
            ("response.output_text.delta", text),
        ] {
            let prefix = format!("event: {event}\n");
            let mut text = String::new();
            for block in response
                .split("\n\n")
                .filter(|block| block.starts_with(&prefix))
            {
                let data = block
                    .lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap();
                let payload: serde_json::Value = serde_json::from_str(data).unwrap();
                text.push_str(payload["delta"].as_str().unwrap());
            }
            assert_eq!(text, expected);
        }
        let terminal = response
            .split("\n\n")
            .find(|block| block.starts_with("event: response.completed\n"))
            .unwrap();
        let data = terminal
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        let envelope: serde_json::Value = serde_json::from_str(data).unwrap();
        envelopes.push(envelope["response"].clone());
    }
    for envelope in &envelopes {
        assert_eq!(envelope["status"], "completed");
        assert_eq!(envelope["output"][0]["type"], "reasoning");
        assert_eq!(envelope["output"][0]["content"][0]["text"], reasoning);
        assert_eq!(envelope["output"][1]["content"][0]["text"], text);
    }
    assert_eq!(envelopes[0]["usage"], envelopes[1]["usage"]);
}

/// A typed refusal raised by the HTTP side's sink crosses the bridge intact
/// (the handler answers it with its code and reports the server failure);
/// the owner sees only a stopped sink, so it reports nothing itself.
#[test]
fn http_side_output_refusals_cross_the_bridge_typed() {
    struct Refusing;
    impl GenerationSink for Refusing {
        fn piece(&mut self, _bytes: &[u8]) -> io::Result<()> {
            let refusal =
                crate::serve::transport_memory::admit_resident_transport(10, Some(1)).unwrap_err();
            Err(crate::serve::output_memory::refusal_error(refusal))
        }
        fn tick(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    struct Emitting {
        failures: usize,
    }
    impl GenerationBackend for Emitting {
        fn model_id(&self) -> &str {
            "test"
        }
        fn request_profile(&self) -> RequestProfile {
            RequestProfile::test_qwen()
        }
        fn generate(
            &mut self,
            _request: &ServeRequest,
            _prompt: &str,
            sink: &mut dyn GenerationSink,
        ) -> Result<GenerationOutcome, BackendFailure> {
            sink.piece(b"output").map_err(BackendFailure::Aborted)?;
            Ok(outcome())
        }
        fn request_failed_on_server(&mut self) {
            self.failures += 1;
        }
    }
    let (mut activity, mut proxy, incoming) = pipeline();
    let worker = std::thread::spawn(move || proxy.generate_prepared(prepared(), &mut Refusing));
    let work = incoming.recv_timeout(WAIT).unwrap();
    let mut backend = Emitting { failures: 0 };
    execute(work, &mut backend);
    let result = worker.join().unwrap();
    let Err(BackendFailure::Aborted(error)) = result else {
        panic!("expected the sink's refusal, got {result:?}");
    };
    let refusal = crate::serve::output_memory::refusal_in(&error).expect("typed refusal");
    assert_eq!(
        (refusal.status, refusal.code),
        (503, Some("memory_admission_denied"))
    );
    assert_eq!(backend.failures, 0, "the owner saw a stopped sink only");
    activity.drain_finished(|| {});
}

/// The whole bridged path: the HTTP side's collection is refused, the
/// client gets the typed JSON 503, the owner's generation stops, and the
/// server failure is reported exactly once (through the activity guard).
#[test]
fn bridged_output_refusal_answers_typed_and_reports_one_failure() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut backend = Backend(|sink: &mut dyn GenerationSink| {
            for _ in 0..4 {
                sink.piece(b"output").map_err(BackendFailure::Aborted)?;
            }
            Ok(outcome())
        });
        let mut activity = OwnerActivity::default();
        let guard = activity.admission().try_admit().unwrap();
        inject_proxy_headroom(|| Some(1));
        handle_connection(stream, &mut backend, None, guard, || Ok(())).unwrap();
        let mut failures = Vec::new();
        activity.drain_finished_with_failures(|failed| failures.push(failed));
        assert!(activity.is_settled());
        failures
    });
    let body = r#"{"model":"test","input":"hi"}"#;
    let mut client = TcpStream::connect(address).unwrap();
    client.set_read_timeout(Some(WAIT)).unwrap();
    client.write_all(format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    let failures = server.join().unwrap();
    assert!(response.starts_with("HTTP/1.1 503"), "{response}");
    let envelope: serde_json::Value =
        serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(envelope["error"]["code"], "memory_admission_denied");
    assert_eq!(
        failures,
        [true],
        "one completion, reported as a server failure"
    );
}

/// A scripted backend blocks after its first piece; the client must observe
/// that piece's SSE event before the backend is allowed to finish. This drives
/// the real request handler, partition, SSE writer and socket flush.
#[test]
fn sse_delta_reaches_the_socket_before_generation_completes() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (release, released) = channel::<()>();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut backend = Backend(move |sink: &mut dyn GenerationSink| {
            sink.piece(b"first").map_err(BackendFailure::Aborted)?;
            released.recv_timeout(WAIT).unwrap();
            sink.piece(b"second").map_err(BackendFailure::Aborted)?;
            Ok(outcome())
        });
        http::handle_connection(&stream, &mut backend, None).unwrap();
    });
    let body = r#"{"model":"test","input":"hi","stream":true}"#;
    let mut client = TcpStream::connect(address).unwrap();
    client.set_read_timeout(Some(WAIT)).unwrap();
    client
        .write_all(
            format!(
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
    let mut reader = BufReader::new(client);
    let (mut first, mut second, mut terminal, mut line) = (false, false, false, String::new());
    loop {
        line.clear();
        assert!(
            reader.read_line(&mut line).unwrap() > 0,
            "server closed early"
        );
        if line.contains(r#""delta":"first""#) {
            assert!(!second, "second piece preceded the release");
            first = true;
            release.send(()).unwrap();
        }
        if line.contains(r#""delta":"second""#) {
            second = true;
        }
        if line.starts_with("event: response.completed")
            || line.starts_with("event: response.incomplete")
        {
            terminal = true;
        }
        if line.starts_with("data: [DONE]") {
            break;
        }
    }
    assert!(first && second && terminal);
    server.join().unwrap();
}

#[test]
fn preparation_cap_preserves_queued_socket_and_releases_on_shutdown() {
    let backend = Backend(
        |_: &mut dyn GenerationSink| -> Result<GenerationOutcome, BackendFailure> {
            unreachable!()
        },
    );
    let mut activity = OwnerActivity::default();
    let factory = PrepareFactory::new(&backend, None, activity.admission());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _client1 = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket1, _) = listener.accept().unwrap();
    let connection = match factory.start(socket1).unwrap() {
        Ok(c) => c,
        Err(_) => panic!("first worker refused"),
    };
    let _client2 = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket2, _) = listener.accept().unwrap();
    use std::os::fd::AsRawFd;
    let queued_fd = socket2.as_raw_fd();
    match factory.start(socket2).unwrap() {
        Err(socket) => assert_eq!(socket.as_raw_fd(), queued_fd),
        Ok(_) => panic!("unbounded preparation"),
    }
    drop(connection);
    activity.drain_finished(|| {});
    assert!(activity.is_settled());
    assert_eq!(
        factory
            .permits
            .outstanding
            .load(std::sync::atomic::Ordering::Acquire),
        0
    );
}

/// Token ids cross the owner/worker bridge on the fragment that starts a
/// piece, including the piece of a token whose bytes are empty.
#[test]
fn owner_sink_carries_token_ids_with_their_pieces() {
    let (pieces, incoming) = sync_channel(8);
    let (acknowledge, processed) = sync_channel(4);
    for _ in 0..3 {
        acknowledge.send(()).unwrap();
    }
    let mut sink = OwnerSink {
        extra_cpu_reserve: 0,
        pieces,
        processed,
        control: control(),
    };
    sink.token(7, b"ab").unwrap();
    sink.token(9, b"").unwrap();
    sink.piece(b"c").unwrap();
    let received: Vec<_> = incoming.try_iter().collect();
    assert_eq!(received.len(), 3);
    assert_eq!(
        (
            received[0].token,
            received[0].bytes.as_slice(),
            received[0].new_piece_bytes
        ),
        (Some(7), &b"ab"[..], Some(2))
    );
    assert_eq!(
        (
            received[1].token,
            received[1].bytes.as_slice(),
            received[1].new_piece_bytes
        ),
        (Some(9), &b""[..], Some(0))
    );
    assert!(received[1].last);
    assert_eq!(received[2].token, None);
}

/// A sink that only reads bytes (every family but Qwen4) is unchanged by ids.
#[test]
fn a_byte_sink_ignores_token_ids() {
    let mut sink = Collect(Vec::new());
    sink.token(5, b"xy").unwrap();
    sink.token_fragment(Some(6), b"z", Some(1)).unwrap();
    assert_eq!(sink.0, b"xyz");
}

/// The owner scheduler's sink carries ids like the serial owner's: on the
/// fragment that starts a piece, and for a token whose piece is empty too.
#[test]
fn owner_batch_sink_carries_token_ids_with_their_pieces() {
    use super::super::batching::BatchSink;
    let (pieces, incoming) = sync_channel(8);
    let (terminal, _outcome) = sync_channel(1);
    let activity = OwnerActivity::default();
    let guard = activity.admission().try_admit().unwrap();
    let mut sink = OwnerBatchSink {
        pieces,
        queued: std::collections::VecDeque::new(),
        terminal,
        control: control(),
        _activity: Arc::new(guard),
        extra_cpu_reserve: 0,
    };
    // A piece longer than one chunk: the id rides on the first fragment only.
    let long = vec![b'x'; CHUNK_BYTES + 5];
    sink.queue_token(7, &long);
    sink.queue_token(9, b"");
    sink.queue(b"c");
    assert!(sink.flush().unwrap());
    let received: Vec<_> = incoming.try_iter().collect();
    let shape: Vec<_> = received
        .iter()
        .map(|p| (p.token, p.bytes.len(), p.new_piece_bytes, p.last))
        .collect();
    assert_eq!(
        shape,
        vec![
            (Some(7), CHUNK_BYTES, Some(CHUNK_BYTES + 5), false),
            (None, 5, None, true),
            (Some(9), 0, Some(0), true),
            (None, 1, Some(1), true),
        ]
    );
}

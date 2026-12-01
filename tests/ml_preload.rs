//! Opt-in integration suite for ML-preloaded one-shot containers.
use ryu_exec::{
    engine::Engine,
    model::{ExecuteRequest, ExecutionMode, RuntimeProfile, Verdict},
};

fn req(code: &str, stdin: &str, timeout_ms: u64, memory_mib: u32) -> ExecuteRequest {
    ExecuteRequest {
        code: code.into(),
        stdin: stdin.into(),
        timeout_ms,
        memory_mib,
    }
}

#[tokio::test]
#[ignore = "requires Linux Docker with the v0.4 ML image"]
async fn preload_one_shot_contract() {
    let image = std::env::var("RYU_IMAGE").unwrap_or_else(|_| "ryu-ml:0.4.0".into());
    let e = Engine::new_for_profile(image, 1, 1, RuntimeProfile::Ml)
        .unwrap()
        .with_ml_preload(true)
        .unwrap()
        .with_warm_pool(1)
        .await
        .unwrap();

    // Collect all results and shut down before asserting; avoid leaving standbys
    // behind on ordinary assertion failures.
    let first = e
        .execute(req(
            r#"import sys, os
assert 'numpy' in sys.modules and 'torch' in sys.modules
assert sys.argv == ['-c']
import __main__, numpy as np, torch
assert globals() is __main__.__dict__
assert os.getuid() == 65534 and not os.path.exists('/var/run/docker.sock')
assert torch.version.cuda is None
x = torch.tensor([1., 2., 3.], requires_grad=True)
(x*x).sum().backward()
assert x.grad.tolist() == [2.,4.,6.]
assert float(np.dot([1.,2.],[3.,4.])) == 11.
torch.ryu_test_marker = "one-shot"
open('/tmp/ryu-preload-marker','w').write('one-shot')
print(sys.stdin.read(), end='')"#,
            "こんにちは\nRyū\n",
            15000,
            1024,
        ))
        .await;
    let second = e
        .execute(req(
            r#"import sys, os, torch, socket
assert 'numpy' in sys.modules and 'torch' in sys.modules
assert not hasattr(torch, 'ryu_test_marker')
assert not os.path.exists('/tmp/ryu-preload-marker')
try:
    open('/etc/ryu-preload-test','w')
except OSError:
    pass
else:
    raise AssertionError('root writable')
s = socket.socket()
s.settimeout(1)
try:
    s.connect(('192.0.2.1',443))
except OSError:
    pass
else:
    raise AssertionError('unexpected connectivity')
finally:
    s.close()
print('isolated')"#,
            "",
            15000,
            1024,
        ))
        .await;
    let exit = e
        .execute(req("import sys; sys.exit(7)", "", 5000, 1024))
        .await;
    let timed = e.execute(req("while True: pass", "", 1000, 1024)).await;
    let flood = e
        .execute(req("while True: print('x'*8192)", "", 5000, 1024))
        .await;
    let cold = e
        .execute(req(
            "import sys; print('torch' in sys.modules)",
            "",
            5000,
            2048,
        ))
        .await;
    let shutdown = e.shutdown().await;
    shutdown.unwrap();

    let first = first.unwrap();
    assert_eq!(first.verdict, Verdict::Success, "{}", first.stderr);
    assert_eq!(first.execution_mode, ExecutionMode::Warm);
    assert!(first.ml_preloaded);
    assert_eq!(first.stdout, "こんにちは\nRyū\n");
    assert!(first.stderr.is_empty(), "{}", first.stderr);
    let second = second.unwrap();
    assert_eq!(second.verdict, Verdict::Success, "{}", second.stderr);
    assert!(second.ml_preloaded);
    assert_eq!(second.stdout.trim(), "isolated");
    assert_ne!(first.id, second.id);
    let exit = exit.unwrap();
    assert!(exit.ml_preloaded);
    assert_eq!(exit.verdict, Verdict::RuntimeError);
    assert_eq!(exit.exit_code, Some(7));
    let timed = timed.unwrap();
    assert!(timed.ml_preloaded);
    assert_eq!(timed.verdict, Verdict::TimeLimitExceeded);
    let flood = flood.unwrap();
    assert!(flood.ml_preloaded);
    assert_eq!(flood.verdict, Verdict::OutputLimitExceeded);
    assert!(flood.output_truncated);
    let cold = cold.unwrap();
    assert_eq!(cold.verdict, Verdict::Success, "{}", cold.stderr);
    assert_eq!(cold.execution_mode, ExecutionMode::Cold);
    assert!(!cold.ml_preloaded);
    assert_eq!(cold.stdout.trim(), "False");
    assert_eq!(e.stats().await["warm_ready"].as_u64(), Some(0));
    assert_eq!(e.stats().await["warm_preparing"].as_u64(), Some(0));
}

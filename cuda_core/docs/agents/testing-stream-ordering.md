# Stream ordering and holding streams in tests

Read this before you write a test that checks whether device work is blocked,
pending, or ordered, or a test that holds a stream while the host makes calls.
[`cuda_core/tests/AGENTS.md`](../../tests/AGENTS.md) holds the rules in short
form.

## Why watching from the host is unreliable

Do not decide whether device work is blocked, pending, or ordered by watching
it from the host while it runs. CUDA does not guarantee these observations:

- `Event.is_done` (`cuEventQuery`) reports success for an event that has never
  been recorded. A record node in a graph marks its event pending only when the
  driver reaches that node, not when `launch` returns.
- Host callbacks on different streams may or may not run one at a time. A test
  that passes only because one callback queues behind another cannot detect a
  wrong dependency on a system that serializes callbacks.
- A host driver call (launch, record, query, or a free run by a finalizer) may
  wait for outstanding device work. If a test holds the stream with a latch
  kernel or a blocking host callback, the call stalls until the latch times out,
  and the checks then run against completed work (#3106, #3296).
- "Not done after `time.sleep(x)`" proves nothing about blocking.

## Check the order on the device, after completion

Delay the stream with a short device-side kernel instead of a hold that the
host must release. Let all work finish, then check what the device recorded:
differences between timing-enabled events, or values that kernels wrote in
order. The event-wait test in `graph/test_graph_node_update.py` (#3262) does
this:

```python
event_options = EventOptions(timing_enabled=True)
expected = device.create_event(options=event_options)
after_wait = device.create_event(options=event_options)
# ... graph: wait on the event under test, then record after_wait ...

delay = NanosleepKernel(device)
delay.launch(producer_stream)
producer_stream.record(expected)
graph.launch(consumer_stream)
producer_stream.sync()
consumer_stream.sync()

# Waiting on any other event lets after_wait land during the delay.
assert after_wait - expected >= 0
```

`NanosleepKernel` (`helpers.nanosleep_kernel`) uses `__nanosleep`, which needs
compute capability 7.0 or newer; skip below that.

## When the host must hold the stream

Some tests need work to stay in flight while the host acts, for example to
check that an in-flight launch keeps its resources alive. Use the helpers in
`helpers.latch`:

- `hold_stream(latch, stream)` with a `LatchKernel` is the default. Create
  every object the block needs before entering it. The helper runs
  `gc.collect()` and turns the collector off for the hold, because a finalizer
  that frees memory synchronizes the context and would stall until the latch
  times out. It releases the latch and synchronizes the stream on exit.
- `HostCallbackLatch` with `released_on_exit(latch, stream)` is for tests whose
  subject is a host call made during the hold, such as a `gc.collect()` that
  must not release an in-flight launch's owners. Pass the instance as the
  callback, wait for `latch.started` with a timeout, then act.

Both helpers fail the test with "the latch timed out instead of being released"
if the hold ended by timeout. Do not hand-write release or cleanup code for a
hold.

`LatchKernel` uses `__nanosleep` like `NanosleepKernel`, so it also needs
compute capability 7.0 or newer; skip below that.

Keep device-side holds short. On a GPU with a kernel run-time limit
(`device.properties.kernel_exec_timeout`, typically a WDDM display GPU), a latch
kernel that spins longer than about 2 s triggers
[timeout detection and recovery](https://learn.microsoft.com/windows-hardware/drivers/display/timeout-detection-and-recovery),
which resets the GPU and can invalidate other CUDA work instead of failing the
test cleanly. The latch's own timeout does not prevent this. If a host driver
call waits for the held work, nothing can release the latch, so its fallback
timeout (60 s by default for `LatchKernel`) becomes the actual hold, and the
watchdog fires first. Skip a test whose device-side hold can outlast the
watchdog when `kernel_exec_timeout` is true, or hold with `HostCallbackLatch`,
which does not keep a kernel running on the GPU. A hold longer than about 2 s,
for example while child processes start, is such a case.

## Show that the test can fail

A test that checks a dependency or an ordering must fail when that dependency
is wrong. Before submitting, break it on purpose (point the wait at another
event, or revert the fix the test guards) and confirm the test fails. If the
check cannot detect the error on some configurations, for example with streams
forced to run one at a time by `CUDA_DEVICE_MAX_CONNECTIONS=1`, say so in a
comment.

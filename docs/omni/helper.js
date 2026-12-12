// Helper thread for the threaded WASM build: joins the shared memory, gets its own stack + TLS,
// then parks in worker_entry() (memory.atomic.wait) until the pool hands it work. Never returns.
self.onmessage = (e) => {
  const { mod, memory, stack, tls } = e.data;
  const I = new WebAssembly.Instance(mod, { env: { memory } }).exports;
  I.__stack_pointer.value = stack;
  I.__wasm_init_tls(tls);
  self.postMessage("up");
  I.worker_entry();
};

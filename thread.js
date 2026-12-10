// Helper thread: second instance of inference_mt.wasm on the shared memory, parked in worker_loop().
onmessage = async ({ data }) => {
  const { exports } = await WebAssembly.instantiate(data.module, { env: { memory: data.memory } });
  exports.__stack_pointer.value = data.sp; // own stack; the default one belongs to the main instance
  postMessage('ready');
  setTimeout(() => exports.worker_loop(), 0); // never returns
};

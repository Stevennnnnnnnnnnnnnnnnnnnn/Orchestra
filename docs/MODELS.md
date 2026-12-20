# Model and workload compatibility

The deterministic core uses only Python's standard library. Optional Z3 provides SAT assistance when installed. The project includes no model weights and downloads no models.

Ollama must already be installed and running locally. Run orchestra models to inspect names, manifest digests, quantization, estimated weight bytes and supported context. Verify a model's provenance and license independently, then use the explicit name/digest mapping for optional model experiments. Review changes before updating the mapping.

A Ryzen 5 4500 with 32 GB host RAM and a 16 GB Radeon RX 9060 XT is a target desktop. Start with sequential inference, 4,096 context tokens and conservative RAM/VRAM reserves. A GPT-OSS 20B example is included in examples/admission.example.json. The placeholder requires a real reviewed digest. Its quantization, resident memory and reasoning performance have not been validated here. Use a suitable already installed small model if the resource check rejects a larger one.

The runtime records measured request statistics where provided by Ollama. Placement plans estimate weights, KV cache and workspace; actual memory allocation may differ. CPU offload defaults to disabled. Enable it explicitly in a local resource configuration when acceptable. Linux amdgpu/sysfs and Windows display registry fields may be incomplete. Workers on an optional secondary Xeon machine can use portable deterministic job packages. The desktop is sufficient for the demonstration.

Model collaboration and routing are experimental. The release does not promise frontier reasoning from local models or a GPU performance advantage. Hosted inference adapters remain planned.

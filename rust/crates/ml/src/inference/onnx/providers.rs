use ort::{
    environment::Environment,
    ep::{CPU, ExecutionProviderDispatch},
    session::{
        Session,
        builder::{AutoDevicePolicy, GraphOptimizationLevel},
    },
};
use std::{
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use ort::ep::CUDA;
#[cfg(target_os = "android")]
use ort::ep::XNNPACK;
#[cfg(any(target_os = "ios", target_os = "macos"))]
use ort::ep::{
    CoreML,
    coreml::{ComputeUnits, ModelFormat, SpecializationStrategy},
};
#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
use ort::ep::{
    WebGPU,
    webgpu::{DawnBackendType, PreferredLayout},
};
#[cfg(target_os = "android")]
use std::num::NonZeroUsize;

use super::session_load_error;
#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
use super::webgpu;
use crate::{
    error::MlResult,
    inference::{ExecutionMode, GpuOptions, SessionBuildRequest},
};

// Identifies the successful attempt's preferred provider, not its registered
// fallback providers, for result attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionProvider {
    CoreMl,
    WebGpu,
    Xnnpack,
    Cuda,
    Cpu,
}

impl ExecutionProvider {
    pub(crate) fn label(self) -> Option<&'static str> {
        match self {
            Self::CoreMl => Some("CoreML"),
            Self::WebGpu => Some("WebGPU"),
            Self::Xnnpack => Some("XNNPACK"),
            Self::Cuda => Some("CUDA"),
            Self::Cpu => None,
        }
    }
}

struct ProviderAttempt {
    providers: Vec<ExecutionProviderDispatch>,
    disable_intra_op_spinning: bool,
    disable_cpu_fallback: bool,
}

impl ProviderAttempt {
    fn cpu_only() -> Self {
        Self {
            providers: vec![CPU::default().with_arena_allocator(true).build()],
            disable_intra_op_spinning: false,
            disable_cpu_fallback: false,
        }
    }
}

fn provider_attempt(
    provider: ExecutionProvider,
    _gpu_options: Option<&GpuOptions>,
    _coreml_cache_dir: Option<&Path>,
) -> ProviderAttempt {
    let _disable_cpu_fallback = _gpu_options.is_some_and(|options| {
        provider == ExecutionProvider::WebGpu
            || (provider == ExecutionProvider::CoreMl && !options.subgraphs)
    });
    match provider {
        ExecutionProvider::Cpu => ProviderAttempt::cpu_only(),
        #[cfg(any(target_os = "ios", target_os = "macos"))]
        ExecutionProvider::CoreMl => {
            let coreml_provider = coreml_provider(_gpu_options, _coreml_cache_dir);
            ProviderAttempt {
                providers: if _gpu_options.is_some() {
                    vec![coreml_provider]
                } else {
                    vec![
                        coreml_provider,
                        CPU::default().with_arena_allocator(true).build(),
                    ]
                },
                disable_intra_op_spinning: false,
                disable_cpu_fallback: _disable_cpu_fallback,
            }
        }
        #[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
        ExecutionProvider::WebGpu => ProviderAttempt {
            providers: if let Some(options) = _gpu_options {
                vec![ocr_webgpu_provider(options.prefer_nhwc)]
            } else {
                webgpu_attempt_providers()
            },
            disable_intra_op_spinning: true,
            disable_cpu_fallback: _disable_cpu_fallback,
        },
        #[cfg(target_os = "android")]
        ExecutionProvider::Xnnpack => xnnpack_attempt(),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        ExecutionProvider::Cuda => cuda_attempt(),
        _ => unreachable!("provider is not available on this platform"),
    }
}

fn environment() -> MlResult<Environment> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut current = ENVIRONMENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(environment) = current.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort::init().build()?;
    *current = Some(environment.clone());
    Ok(environment)
}

static KLEIDIAI_ENABLED: AtomicBool = AtomicBool::new(true);

#[cfg(any(target_os = "ios", target_os = "macos"))]
static COREML_ENABLED: AtomicBool = AtomicBool::new(true);

#[cfg(all(feature = "cuda", target_os = "linux"))]
static CUDA_ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_kleidiai_enabled(enabled: bool) {
    KLEIDIAI_ENABLED.store(enabled, Ordering::Relaxed);
}

pub(crate) fn set_coreml_enabled(enabled: bool) {
    #[cfg(any(target_os = "ios", target_os = "macos"))]
    COREML_ENABLED.store(enabled, Ordering::Relaxed);
    #[cfg(not(any(target_os = "ios", target_os = "macos")))]
    let _ = enabled;
}

/// Whether this build can run models with CUDA.
pub(crate) const fn cuda_supported() -> bool {
    cfg!(all(feature = "cuda", target_os = "linux"))
}

/// Runs the GPU-preferring models with CUDA only, without falling back to
/// another provider when CUDA can't start.
pub(crate) fn set_cuda_enabled(enabled: bool) {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    CUDA_ENABLED.store(enabled, Ordering::Relaxed);
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let _ = enabled;
}

fn cuda_enabled() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let enabled = CUDA_ENABLED.load(Ordering::Relaxed);
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let enabled = false;
    enabled
}

/// Builds a session for `model_path` with `provider` alone, so that an
/// accelerator that can't start fails here instead of during indexing.
pub(super) fn probe_session(model_path: &str, provider: ExecutionProvider) -> MlResult<Session> {
    build_session(
        &SessionBuildRequest {
            provider,
            model_path,
            gpu_options: None,
        },
        None,
    )
}

pub(super) fn build_session(
    request: &SessionBuildRequest<'_, ExecutionProvider>,
    coreml_cache_dir: Option<&Path>,
) -> MlResult<Session> {
    let attempt = provider_attempt(request.provider, request.gpu_options, coreml_cache_dir);
    let environment = environment()?;
    let mut builder = Session::builder(&environment)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_intra_threads(1)?
        .with_inter_threads(1)?;

    if attempt.disable_cpu_fallback {
        builder = builder.with_disable_cpu_fallback()?;
    }

    if attempt.disable_intra_op_spinning {
        builder = builder.with_intra_op_spinning(false)?;
    }

    if !KLEIDIAI_ENABLED.load(Ordering::Relaxed) {
        builder = builder.with_config_entry("mlas.disable_kleidiai", "1")?;
    }
    builder = builder.with_execution_providers(attempt.providers)?;

    let session = builder
        .commit_from_file(request.model_path)
        .map_err(|error| session_load_error(request.model_path, error))?;
    Ok(session)
}

pub(super) fn plan_providers(mode: ExecutionMode) -> Vec<ExecutionProvider> {
    plan_providers_with(mode, cuda_enabled())
}

fn plan_providers_with(mode: ExecutionMode, cuda: bool) -> Vec<ExecutionProvider> {
    match mode {
        // No fallback: a run that asked for CUDA must not quietly use the CPU.
        ExecutionMode::PlatformDefault | ExecutionMode::GpuPreferred if cuda => {
            vec![ExecutionProvider::Cuda]
        }
        ExecutionMode::PlatformDefault => platform_default_providers(),
        ExecutionMode::GpuPreferred => platform_default_providers()
            .into_iter()
            .filter(|provider| *provider != ExecutionProvider::Xnnpack)
            .collect(),
        ExecutionMode::CpuOnly => vec![ExecutionProvider::Cpu],
    }
}

#[cfg(any(target_os = "ios", target_os = "macos"))]
fn platform_default_providers() -> Vec<ExecutionProvider> {
    let mut providers = Vec::new();
    if COREML_ENABLED.load(Ordering::Relaxed) {
        providers.push(ExecutionProvider::CoreMl);
    }
    providers.push(ExecutionProvider::Cpu);
    providers
}

#[cfg(target_os = "android")]
fn platform_default_providers() -> Vec<ExecutionProvider> {
    let mut providers = Vec::new();
    if webgpu::is_enabled() {
        providers.push(ExecutionProvider::WebGpu);
    }
    providers.push(ExecutionProvider::Xnnpack);
    providers.push(ExecutionProvider::Cpu);
    providers
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn platform_default_providers() -> Vec<ExecutionProvider> {
    let mut providers = Vec::new();
    if webgpu::is_enabled() {
        providers.push(ExecutionProvider::WebGpu);
    }
    providers.push(ExecutionProvider::Cpu);
    providers
}

#[cfg(not(any(
    target_os = "ios",
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    target_os = "windows"
)))]
fn platform_default_providers() -> Vec<ExecutionProvider> {
    vec![ExecutionProvider::Cpu]
}

#[cfg(any(target_os = "ios", target_os = "macos"))]
fn coreml_provider(
    options: Option<&GpuOptions>,
    cache_dir: Option<&Path>,
) -> ExecutionProviderDispatch {
    let mut provider = CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::All)
        .with_specialization_strategy(SpecializationStrategy::Default);

    if let Some(options) = options {
        provider = provider
            .with_compute_units(ComputeUnits::CPUAndGPU)
            .with_low_precision_accumulation_on_gpu(false)
            .with_static_input_shapes(true)
            .with_subgraphs(options.subgraphs);
    }

    if let Some(cache_dir) = cache_dir {
        provider = provider.with_model_cache_dir(cache_dir.to_string_lossy());
    }

    provider.build().error_on_failure()
}

#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
fn webgpu_provider() -> ExecutionProviderDispatch {
    let provider = WebGPU::default().with_preferred_layout(PreferredLayout::NCHW);
    #[cfg(any(target_os = "android", target_os = "linux"))]
    let provider = provider.with_dawn_backend_type(DawnBackendType::Vulkan);
    #[cfg(target_os = "windows")]
    let provider = provider.with_dawn_backend_type(DawnBackendType::D3D12);
    provider.build().error_on_failure()
}

#[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
fn ocr_webgpu_provider(prefer_nhwc: bool) -> ExecutionProviderDispatch {
    use ort::ep::ArbitrarilyConfigurableExecutionProvider;

    let backend = if cfg!(target_os = "windows") {
        "D3D12"
    } else {
        "Vulkan"
    };
    WebGPU::default()
        .with_arbitrary_config("preferredLayout", if prefer_nhwc { "NHWC" } else { "NCHW" })
        .with_arbitrary_config("dawnBackendType", backend)
        .with_arbitrary_config("enableGraphCapture", "0")
        .build()
        .error_on_failure()
}

#[cfg(target_os = "android")]
fn webgpu_attempt_providers() -> Vec<ExecutionProviderDispatch> {
    vec![
        webgpu_provider(),
        xnnpack_provider().fail_silently(),
        CPU::default().with_arena_allocator(true).build(),
    ]
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn webgpu_attempt_providers() -> Vec<ExecutionProviderDispatch> {
    vec![
        webgpu_provider(),
        CPU::default().with_arena_allocator(true).build(),
    ]
}

#[cfg(target_os = "android")]
fn xnnpack_provider() -> ExecutionProviderDispatch {
    #[expect(clippy::expect_used, reason = "The fixed thread count is nonzero")]
    XNNPACK::default()
        .with_intra_op_num_threads(NonZeroUsize::new(4).expect("four is non-zero"))
        .build()
        .error_on_failure()
}

// CUDA is registered on its own and fails the session when it can't start
// (missing CUDA or cuDNN libraries). Nodes without a CUDA kernel still run on
// ONNX Runtime's CPU kernels, as in any CUDA session. TF32 stays off so results
// match the CPU's FP32 results that the other apps compute.
#[cfg(all(feature = "cuda", target_os = "linux"))]
fn cuda_attempt() -> ProviderAttempt {
    ProviderAttempt {
        providers: vec![CUDA::default().with_tf32(false).build().error_on_failure()],
        disable_intra_op_spinning: false,
        disable_cpu_fallback: false,
    }
}

#[cfg(target_os = "android")]
fn xnnpack_attempt() -> ProviderAttempt {
    ProviderAttempt {
        providers: vec![
            xnnpack_provider(),
            CPU::default().with_arena_allocator(true).build(),
        ],
        disable_intra_op_spinning: true,
        disable_cpu_fallback: false,
    }
}

#[cfg(test)]
mod tests {
    use super::{ExecutionMode, ExecutionProvider, GpuOptions, plan_providers, provider_attempt};
    use crate::inference::backend::{ProviderPlan, run_provider_plan};

    #[test]
    fn gpu_preferred_falls_back_directly_to_cpu() {
        let mut plan = ProviderPlan::from_providers(plan_providers(ExecutionMode::GpuPreferred));
        let mut attempted = Vec::new();
        let selected = run_provider_plan(&mut plan, |provider| {
            attempted.push(provider);
            if provider == ExecutionProvider::Cpu {
                Ok(provider)
            } else {
                Err(())
            }
        })
        .unwrap();
        assert_eq!(selected, (ExecutionProvider::Cpu, ExecutionProvider::Cpu));
        assert!(!attempted.contains(&ExecutionProvider::Xnnpack));
        assert!(!plan.has_fallback());
    }

    #[cfg(any(target_os = "ios", target_os = "macos"))]
    #[test]
    fn disabling_coreml_plans_cpu_only() {
        struct RestoreCoreMl;
        impl Drop for RestoreCoreMl {
            fn drop(&mut self) {
                super::set_coreml_enabled(true);
            }
        }
        let _restore = RestoreCoreMl;

        super::set_coreml_enabled(false);
        assert_eq!(
            plan_providers(ExecutionMode::GpuPreferred),
            vec![ExecutionProvider::Cpu]
        );
        super::set_coreml_enabled(true);
        assert_eq!(
            plan_providers(ExecutionMode::GpuPreferred),
            vec![ExecutionProvider::CoreMl, ExecutionProvider::Cpu]
        );
    }

    #[test]
    fn cuda_runs_gpu_models_without_fallback_and_cpu_models_on_the_cpu() {
        use super::plan_providers_with;

        for mode in [ExecutionMode::PlatformDefault, ExecutionMode::GpuPreferred] {
            assert_eq!(
                plan_providers_with(mode, true),
                vec![ExecutionProvider::Cuda]
            );
            assert!(!plan_providers_with(mode, false).contains(&ExecutionProvider::Cuda));
        }
        assert_eq!(
            plan_providers_with(ExecutionMode::CpuOnly, true),
            vec![ExecutionProvider::Cpu]
        );
        assert_eq!(ExecutionProvider::Cuda.label(), Some("CUDA"));
    }

    #[test]
    fn ocr_options_preserve_default_and_cpu_fallback_configuration() {
        let providers = [
            ExecutionProvider::Cpu,
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            ExecutionProvider::CoreMl,
            #[cfg(any(target_os = "android", target_os = "linux", target_os = "windows"))]
            ExecutionProvider::WebGpu,
            #[cfg(target_os = "android")]
            ExecutionProvider::Xnnpack,
        ];
        for provider in providers {
            let default = provider_attempt(provider, None, None);
            assert!(!default.disable_cpu_fallback);
            assert!(
                default
                    .providers
                    .iter()
                    .any(|dispatch| dispatch.name() == "CPUExecutionProvider")
            );
            for subgraphs in [false, true] {
                let options = GpuOptions {
                    subgraphs,
                    ..GpuOptions::default()
                };
                let ocr = provider_attempt(provider, Some(&options), None);
                let (strict, provider_count) = match provider {
                    ExecutionProvider::CoreMl => (!subgraphs, 1),
                    ExecutionProvider::WebGpu => (true, 1),
                    ExecutionProvider::Cpu => (false, 1),
                    ExecutionProvider::Xnnpack => (false, 2),
                    ExecutionProvider::Cuda => (false, 1),
                };
                assert_eq!(ocr.disable_cpu_fallback, strict);
                assert_eq!(ocr.providers.len(), provider_count);
                assert_eq!(
                    ocr.disable_intra_op_spinning,
                    default.disable_intra_op_spinning
                );
            }
        }
    }
}

use std::sync::mpsc;
use wgpu::*;

pub const PARAMS_SIZE: u64 = 64;
const KERNELS: &str = include_str!("kernels.wgsl");

//
//
//
//
// Kernel

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Embed,
    Dense,
    Activation,
    ScoreGradient,
    DenseBack,
    ActivationBack,
    DenseGradient,
    TableGradient,
    NormChunks,
    ClipScale,
    Update,
}

const ENTRY_POINTS: [&str; 11] = [
    "embed",
    "dense",
    "activation",
    "score_gradient",
    "dense_back",
    "activation_back",
    "dense_gradient",
    "table_gradient",
    "norm_chunks",
    "clip_scale",
    "update",
];

//
//
//
//
// Error

#[derive(Debug)]
pub enum GpuError {
    NoAdapter(RequestAdapterError),
    NoDevice(RequestDeviceError),
}

//
//
//
//
// Device

#[derive(Clone)]
pub struct GpuDevice {
    pub(crate) device: Device,
    pub(crate) queue: Queue,
    pub(crate) bindings: BindGroupLayout,
    pipelines: Vec<ComputePipeline>,
    name: String,
}

impl GpuDevice {
    pub fn new() -> Result<Self, GpuError> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(GpuError::NoAdapter)?;
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(GpuError::NoDevice)?;
        let bindings = binding_layout(&device);
        Ok(Self {
            pipelines: pipelines(&device, &bindings),
            name: adapter.get_info().name,
            bindings,
            device,
            queue,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn pipeline(&self, kernel: Kernel) -> &ComputePipeline {
        &self.pipelines[kernel as usize]
    }

    pub(crate) fn storage(&self, words: usize) -> Buffer {
        self.buffer(
            words as u64 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        )
    }

    pub(crate) fn buffer(&self, size: u64, usage: BufferUsages) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn read(&self, source: &Buffer, start: usize, count: usize) -> Vec<f32> {
        let size = count as u64 * 4;
        let staging = self.buffer(size, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, start as u64 * 4, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::channel();
        staging.map_async(MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        self.wait();
        receiver
            .recv()
            .expect("GPU readback was dropped")
            .expect("GPU readback failed");
        let view = staging.get_mapped_range(..).expect("GPU buffer not mapped");
        bytemuck::pod_collect_to_vec(&view[..])
    }

    pub(crate) fn wait(&self) {
        self.device
            .poll(PollType::wait_indefinitely())
            .expect("GPU device lost");
    }
}

fn binding_layout(device: &Device) -> BindGroupLayout {
    let entry = |binding, ty, has_dynamic_offset, min_binding_size| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        },
        count: None,
    };
    let storage = |binding, read_only| {
        entry(
            binding,
            BufferBindingType::Storage { read_only },
            false,
            None,
        )
    };
    let params_size = BufferSize::new(PARAMS_SIZE);
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, BufferBindingType::Uniform, true, params_size),
            storage(1, false),
            storage(2, false),
            storage(3, false),
            storage(4, true),
            storage(5, false),
        ],
    })
}

fn pipelines(device: &Device, bindings: &BindGroupLayout) -> Vec<ComputePipeline> {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("kernels"),
        source: ShaderSource::Wgsl(KERNELS.into()),
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(bindings)],
        immediate_size: 0,
    });
    let pipeline = |entry: &&str| {
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    ENTRY_POINTS.iter().map(pipeline).collect()
}

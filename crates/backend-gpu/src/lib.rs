mod device;
mod plan;

pub use device::{GpuDevice, GpuError};

use device::PARAMS_SIZE;
use game_core::batch::Batch;
use game_core::layout::{Matrices, Shape};
use game_core::model::WeightManager;
use game_core::options::TrainOptions;
use plan::{Cells, Dispatch, Index, Plan, gradient_words};
use std::cell::RefCell;
use wgpu::{BindGroup, Buffer, BufferBinding, BufferSize, BufferUsages};

const STEPS_IN_FLIGHT: i32 = 64;

//
//
//
//
// Scratch

struct Scratch {
    params: Buffer,
    acts: Buffer,
    index: Buffer,
    group: BindGroup,
}

impl Scratch {
    fn fits(&self, params: u64, acts: usize, index: usize) -> bool {
        self.params.size() >= params
            && self.acts.size() >= acts as u64 * 4
            && self.index.size() >= index as u64 * 4
    }
}

//
//
//
//
// Gpu

pub struct Gpu {
    device: GpuDevice,
    options: TrainOptions,
    shape: Shape,
    matrices: Matrices,
    count: usize,
    weights: Buffer,
    grads: Buffer,
    moments: Buffer,
    scratch: RefCell<Option<Scratch>>,
    step: i32,
}

impl WeightManager for Gpu {
    type Device = GpuDevice;

    fn upload(device: &GpuDevice, options: &TrainOptions, shape: &Shape, weights: &[f32]) -> Self {
        let buffer = device.storage(weights.len());
        let bytes = bytemuck::cast_slice(weights);
        device.queue.write_buffer(&buffer, 0, bytes);
        Self {
            options: options.clone(),
            shape: shape.clone(),
            matrices: Matrices::new(shape),
            count: weights.len(),
            weights: buffer,
            grads: device.storage(gradient_words(weights.len())),
            moments: device.storage(2 * weights.len()),
            scratch: RefCell::new(None),
            step: 0,
            device: device.clone(),
        }
    }

    fn download(&self) -> Vec<f32> {
        self.device.read(&self.weights, 0, self.count)
    }

    fn predict(&self, batch: &Batch) -> Vec<f32> {
        let cells = self.run(batch, |plan| plan.forward());
        let scratch = self.scratch.borrow();
        let acts = &scratch.as_ref().expect("no pass has run").acts;
        let count = batch.len() * self.shape.actions as usize;
        self.device.read(acts, cells.scores as usize, count)
    }

    fn train(&mut self, batch: &Batch, rate: f32) {
        self.step += 1;
        self.run(batch, |plan| {
            plan.forward();
            plan.backward();
            plan.update(self.step, rate);
        });
        if self.step % STEPS_IN_FLIGHT == 0 {
            self.device.wait();
        }
    }
}

impl Gpu {
    fn run(&self, batch: &Batch, build: impl FnOnce(&mut Plan)) -> Cells {
        let cells = Cells::new(&self.shape, batch.len());
        let index = Index::new(batch, self.matrices.base.rows);
        let mut plan = Plan {
            options: &self.options,
            shape: &self.shape,
            matrices: &self.matrices,
            cells: &cells,
            index: &index,
            samples: batch.len() as u32,
            steps: vec![],
        };
        build(&mut plan);
        let steps = plan.steps;
        self.submit(&steps, &cells, &index, &cells.inputs(batch));
        cells
    }

    fn submit(&self, steps: &[Dispatch], cells: &Cells, index: &Index, inputs: &[f32]) {
        let limits = self.device.device.limits();
        let stride = PARAMS_SIZE.max(limits.min_uniform_buffer_offset_alignment as u64);
        let mut params = vec![0u8; steps.len() * stride as usize];
        for (step, slot) in steps.iter().zip(params.chunks_exact_mut(stride as usize)) {
            slot[..PARAMS_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&step.params));
        }

        let mut scratch = self.scratch.borrow_mut();
        let (params_size, words) = (params.len() as u64, index.words.len());
        if !matches!(&*scratch, Some(s) if s.fits(params_size, cells.total, words)) {
            *scratch = Some(self.allocate(params_size, cells.total, words));
        }
        let scratch = scratch.as_ref().expect("just allocated");
        let queue = &self.device.queue;
        queue.write_buffer(&scratch.params, 0, &params);
        queue.write_buffer(&scratch.index, 0, bytemuck::cast_slice(&index.words));
        queue.write_buffer(&scratch.acts, 0, bytemuck::cast_slice(inputs));

        let mut encoder = self
            .device
            .device
            .create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (i, step) in steps.iter().enumerate() {
            let most = limits.max_compute_workgroups_per_dimension;
            assert!(
                step.groups.iter().all(|g| *g <= most),
                "{:?} is too large for this GPU",
                step.kernel
            );
            pass.set_pipeline(self.device.pipeline(step.kernel));
            pass.set_bind_group(0, &scratch.group, &[(i as u64 * stride) as u32]);
            pass.dispatch_workgroups(step.groups[0], step.groups[1], 1);
        }
        drop(pass);
        queue.submit([encoder.finish()]);
    }

    fn allocate(&self, params_size: u64, acts: usize, index: usize) -> Scratch {
        let params = self
            .device
            .buffer(params_size, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let acts = self.device.storage(acts);
        let index = self.device.storage(index.next_power_of_two());
        let window = BufferBinding {
            buffer: &params,
            offset: 0,
            size: BufferSize::new(PARAMS_SIZE),
        };
        let buffers = [
            wgpu::BindingResource::Buffer(window),
            self.weights.as_entire_binding(),
            self.grads.as_entire_binding(),
            acts.as_entire_binding(),
            index.as_entire_binding(),
            self.moments.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = self
            .device
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.device.bindings,
                entries: &entries,
            });
        Scratch {
            params,
            acts,
            index,
            group,
        }
    }
}

//
//
//
//
// Tests

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;

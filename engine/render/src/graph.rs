use crate::{DebugView, FrameContext, FrameMetrics, FrameUniforms, TimestampFrame};
use std::collections::{BTreeSet, HashMap, VecDeque};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Compute,
    Render,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PassId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(pub usize);

#[derive(Clone, Copy, Debug)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}

impl TextureDesc {
    pub const fn new(
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            width,
            height,
            format,
            usage,
        }
    }
}

impl PartialEq for TextureDesc {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.format == other.format
            && self.usage.bits() == other.usage.bits()
    }
}

impl Eq for TextureDesc {}

impl std::hash::Hash for TextureDesc {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.width.hash(state);
        self.height.hash(state);
        self.format.hash(state);
        self.usage.bits().hash(state);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: wgpu::BufferUsages,
}

impl PartialEq for BufferDesc {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size && self.usage.bits() == other.usage.bits()
    }
}

impl Eq for BufferDesc {}

impl std::hash::Hash for BufferDesc {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.size.hash(state);
        self.usage.bits().hash(state);
    }
}

#[derive(Clone, Copy, Debug)]
enum ResourceDesc {
    TransientTexture(TextureDesc),
    TransientBuffer(BufferDesc),
    ImportedTexture {
        name: &'static str,
        desc: TextureDesc,
    },
    SharedRef(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub enum SharedResourceDesc {
    Texture(TextureDesc),
    Buffer(BufferDesc),
}

impl From<TextureDesc> for SharedResourceDesc {
    fn from(value: TextureDesc) -> Self {
        Self::Texture(value)
    }
}

impl From<BufferDesc> for SharedResourceDesc {
    fn from(value: BufferDesc) -> Self {
        Self::Buffer(value)
    }
}

impl ResourceDesc {
    fn is_imported(self) -> bool {
        matches!(self, Self::ImportedTexture { .. })
    }
}

#[derive(Clone, Debug)]
struct PassDecl {
    name: &'static str,
    kind: PassKind,
    side_effect: bool,
    feature_index: usize,
    reads: Vec<ResourceId>,
    writes: Vec<ResourceId>,
    explicit_dependencies: Vec<PassId>,
}

/// Déclare les ressources et les dépendances du graphe d'une image.
#[derive(Default)]
pub struct GraphBuilder {
    resources: Vec<ResourceDesc>,
    shared_names: Vec<(&'static str, ResourceId)>,
    passes: Vec<PassDecl>,
    current_feature: Option<usize>,
}

impl GraphBuilder {
    pub fn transient_texture(&mut self, desc: TextureDesc) -> ResourceId {
        self.push_resource(ResourceDesc::TransientTexture(desc))
    }

    pub fn transient_buffer(&mut self, desc: BufferDesc) -> ResourceId {
        self.push_resource(ResourceDesc::TransientBuffer(desc))
    }

    pub fn import_texture(&mut self, name: &'static str, desc: TextureDesc) -> ResourceId {
        self.push_resource(ResourceDesc::ImportedTexture { name, desc })
    }

    /// Déclare une ressource nommée accessible à toutes les features.
    pub fn create_shared(
        &mut self,
        name: &'static str,
        desc: impl Into<SharedResourceDesc>,
    ) -> ResourceId {
        let desc = match desc.into() {
            SharedResourceDesc::Texture(desc) => ResourceDesc::TransientTexture(desc),
            SharedResourceDesc::Buffer(desc) => ResourceDesc::TransientBuffer(desc),
        };
        let id = self.push_resource(desc);
        self.shared_names.push((name, id));
        id
    }

    /// Résout un nom partagé lors de la compilation, même s'il sera créé plus tard.
    pub fn shared(&mut self, name: &'static str) -> ResourceId {
        self.push_resource(ResourceDesc::SharedRef(name))
    }

    pub fn add_pass(&mut self, name: &'static str, kind: PassKind, side_effect: bool) -> PassId {
        let id = PassId(self.passes.len());
        self.passes.push(PassDecl {
            name,
            kind,
            side_effect,
            feature_index: self.current_feature.unwrap_or(usize::MAX),
            reads: Vec::new(),
            writes: Vec::new(),
            explicit_dependencies: Vec::new(),
        });
        id
    }

    pub fn read(&mut self, pass: PassId, resource: ResourceId) {
        if let Some(pass) = self.passes.get_mut(pass.0) {
            pass.reads.push(resource);
        }
    }

    pub fn write(&mut self, pass: PassId, resource: ResourceId) {
        if let Some(pass) = self.passes.get_mut(pass.0) {
            pass.writes.push(resource);
        }
    }

    /// Ajoute une dépendance explicite : `pass` attend la fin de `dependency`.
    pub fn depends_on(&mut self, pass: PassId, dependency: PassId) {
        if let Some(pass) = self.passes.get_mut(pass.0) {
            pass.explicit_dependencies.push(dependency);
        }
    }

    fn push_resource(&mut self, desc: ResourceDesc) -> ResourceId {
        let id = ResourceId(self.resources.len());
        self.resources.push(desc);
        id
    }

    pub fn compile(self) -> Result<CompiledGraph, GraphError> {
        let mut resources = self.resources;
        let mut aliases: Vec<usize> = (0..resources.len()).collect();
        let mut names = HashMap::new();
        for (name, id) in self.shared_names {
            if names.insert(name, id).is_some() {
                return Err(GraphError::DuplicateShared(name));
            }
        }
        let shared_descs: HashMap<_, _> = names
            .iter()
            .map(|(name, id)| (*name, (id.0, resources[id.0])))
            .collect();
        let shared_resources: BTreeSet<_> = names.values().map(|id| id.0).collect();
        for (index, resource) in resources.iter_mut().enumerate() {
            if let ResourceDesc::SharedRef(name) = *resource {
                let (target, desc) = shared_descs
                    .get(name)
                    .ok_or(GraphError::UnknownShared(name))?;
                aliases[index] = *target;
                *resource = *desc;
            }
        }
        let mut passes = self.passes;
        for pass in &mut passes {
            for resource in pass.reads.iter_mut().chain(&mut pass.writes) {
                if resource.0 >= aliases.len() {
                    return Err(GraphError::UnknownResource(*resource));
                }
                resource.0 = aliases[resource.0];
            }
        }
        let mut predecessors = vec![BTreeSet::new(); passes.len()];
        let mut last_writer = vec![None; resources.len()];
        let mut readers_since_write = vec![Vec::new(); resources.len()];
        let mut shared_writers = vec![None; resources.len()];
        for (pass_index, pass) in passes.iter().enumerate() {
            for resource in &pass.writes {
                if shared_resources.contains(&resource.0) {
                    shared_writers[resource.0] = Some(PassId(pass_index));
                }
            }
        }

        for (pass_index, pass) in passes.iter().enumerate() {
            let pass_id = PassId(pass_index);
            for &resource in &pass.reads {
                let resource_desc = resources
                    .get(resource.0)
                    .ok_or(GraphError::UnknownResource(resource))?;
                if pass.writes.contains(&resource) {
                    return Err(GraphError::ReadWriteConflict {
                        pass: pass.name,
                        resource,
                    });
                }
                match last_writer[resource.0] {
                    Some(writer) => {
                        predecessors[pass_index].insert(writer);
                    }
                    None if shared_resources.contains(&resource.0) => {
                        let writer =
                            shared_writers[resource.0].ok_or(GraphError::ReadBeforeWrite {
                                pass: pass.name,
                                resource,
                            })?;
                        if writer != pass_id {
                            predecessors[pass_index].insert(writer);
                        }
                    }
                    None if !resource_desc.is_imported() => {
                        return Err(GraphError::ReadBeforeWrite {
                            pass: pass.name,
                            resource,
                        });
                    }
                    None => {}
                }
                readers_since_write[resource.0].push(pass_id);
            }

            for &resource in &pass.writes {
                if resource.0 >= resources.len() {
                    return Err(GraphError::UnknownResource(resource));
                }
                if let Some(writer) = last_writer[resource.0] {
                    predecessors[pass_index].insert(writer);
                }
                if !shared_resources.contains(&resource.0) {
                    for reader in &readers_since_write[resource.0] {
                        if *reader != pass_id {
                            predecessors[pass_index].insert(*reader);
                        }
                    }
                }
                readers_since_write[resource.0].clear();
                last_writer[resource.0] = Some(pass_id);
            }

            for &dependency in &pass.explicit_dependencies {
                if dependency.0 >= passes.len() {
                    return Err(GraphError::UnknownPass(dependency));
                }
                predecessors[pass_index].insert(dependency);
            }
        }

        let full_order = topological_order(&predecessors)?;
        let mut live = vec![false; passes.len()];
        let mut stack = VecDeque::new();
        for (index, pass) in passes.iter().enumerate() {
            let writes_import = pass.writes.iter().any(|resource| {
                resources
                    .get(resource.0)
                    .is_some_and(|desc| desc.is_imported())
            });
            if pass.side_effect || writes_import {
                live[index] = true;
                stack.push_back(PassId(index));
            }
        }
        while let Some(pass) = stack.pop_front() {
            for predecessor in &predecessors[pass.0] {
                if !live[predecessor.0] {
                    live[predecessor.0] = true;
                    stack.push_back(*predecessor);
                }
            }
        }

        let order: Vec<PassId> = full_order.into_iter().filter(|pass| live[pass.0]).collect();
        let mut active_resources = vec![false; resources.len()];
        for pass_id in &order {
            let pass = &passes[pass_id.0];
            for resource in pass.reads.iter().chain(&pass.writes) {
                active_resources[resource.0] = true;
            }
        }
        Ok(CompiledGraph {
            resources,
            aliases,
            passes,
            order,
            active_resources,
        })
    }
}

fn topological_order(predecessors: &[BTreeSet<PassId>]) -> Result<Vec<PassId>, GraphError> {
    let mut dependents = vec![Vec::new(); predecessors.len()];
    let mut indegree = vec![0; predecessors.len()];
    for (pass_index, required) in predecessors.iter().enumerate() {
        indegree[pass_index] = required.len();
        for dependency in required {
            dependents[dependency.0].push(PassId(pass_index));
        }
    }

    let mut ready = BTreeSet::new();
    for (index, degree) in indegree.iter().enumerate() {
        if *degree == 0 {
            ready.insert(PassId(index));
        }
    }

    let mut order = Vec::with_capacity(predecessors.len());
    while let Some(pass) = ready.pop_first() {
        order.push(pass);
        for dependent in &dependents[pass.0] {
            indegree[dependent.0] -= 1;
            if indegree[dependent.0] == 0 {
                ready.insert(*dependent);
            }
        }
    }

    if order.len() != predecessors.len() {
        return Err(GraphError::Cycle);
    }
    Ok(order)
}

/// Graphe compilé : ressources déclarées et passes vivantes ordonnées.
#[derive(Debug)]
pub struct CompiledGraph {
    resources: Vec<ResourceDesc>,
    aliases: Vec<usize>,
    passes: Vec<PassDecl>,
    order: Vec<PassId>,
    active_resources: Vec<bool>,
}

impl CompiledGraph {
    pub fn ordered_pass_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.order.iter().map(|id| self.passes[id.0].name)
    }

    pub fn ordered_pass_ids(&self) -> impl Iterator<Item = PassId> + '_ {
        self.order.iter().copied()
    }

    pub fn pass_count(&self) -> usize {
        self.order.len()
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphError {
    #[error("cycle dans le render graph")]
    Cycle,
    #[error("ressource partagée inconnue : {0}")]
    UnknownShared(&'static str),
    #[error("ressource partagée déclarée plusieurs fois : {0}")]
    DuplicateShared(&'static str),
    #[error("ressource inconnue {0:?}")]
    UnknownResource(ResourceId),
    #[error("passe inconnue {0:?}")]
    UnknownPass(PassId),
    #[error("la passe {pass} lit la ressource {resource:?} avant sa première écriture")]
    ReadBeforeWrite {
        pass: &'static str,
        resource: ResourceId,
    },
    #[error("la passe {pass} lit et écrit la même ressource {resource:?}")]
    ReadWriteConflict {
        pass: &'static str,
        resource: ResourceId,
    },
    #[error("la passe {pass} n'est associée à aucune RenderFeature")]
    MissingFeature { pass: &'static str },
}

/// Déclare un ensemble d'accès GPU puis encode une passe.
pub trait RenderFeature {
    fn name(&self) -> &'static str;
    fn declare(&self, graph: &mut GraphBuilder);
    fn execute(&self, context: &mut PassContext<'_, '_>);
}

/// Texture de présentation fournie à l'exécution d'un graphe.
pub struct ImportedTexture<'a> {
    pub name: &'static str,
    pub view: &'a wgpu::TextureView,
    pub desc: TextureDesc,
}

#[derive(Clone, Copy)]
pub enum ResolvedResource<'a> {
    Unused,
    Texture(&'a wgpu::TextureView),
    Buffer(&'a wgpu::Buffer),
}

/// Contexte passé à une fonctionnalité pendant l'encodage d'une passe.
pub struct PassContext<'encoder, 'resources> {
    pub encoder: &'encoder mut wgpu::CommandEncoder,
    pub resources: &'resources [ResolvedResource<'resources>],
    pub device: &'resources wgpu::Device,
    pub queue: &'resources wgpu::Queue,
    pub frame: &'resources FrameContext,
    pub frame_uniforms: &'resources wgpu::BindGroup,
    pub frame_uniforms_layout: &'resources wgpu::BindGroupLayout,
    pub pass_id: PassId,
    pub pass_name: &'static str,
    pub pass_kind: PassKind,
}

impl PassContext<'_, '_> {
    pub fn texture_view(&self, id: ResourceId) -> Option<&wgpu::TextureView> {
        match self.resources.get(id.0) {
            Some(ResolvedResource::Texture(view)) => Some(view),
            _ => None,
        }
    }

    pub fn buffer(&self, id: ResourceId) -> Option<&wgpu::Buffer> {
        match self.resources.get(id.0) {
            Some(ResolvedResource::Buffer(buffer)) => Some(buffer),
            _ => None,
        }
    }
}

/// Render graph prêt à exécuter avec son pool de ressources réutilisables.
pub struct RenderGraph {
    features: Vec<Box<dyn RenderFeature>>,
    compiled: CompiledGraph,
    pool: ResourcePool,
    frame_gpu: Option<FrameGpuResources>,
    debug_view: DebugView,
}

struct FrameGpuResources {
    buffer: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
}

impl RenderGraph {
    pub fn new(features: Vec<Box<dyn RenderFeature>>) -> Result<Self, GraphError> {
        let mut builder = GraphBuilder::default();
        for (feature_index, feature) in features.iter().enumerate() {
            builder.current_feature = Some(feature_index);
            feature.declare(&mut builder);
        }
        let compiled = builder.compile()?;
        for pass_id in compiled.ordered_pass_ids() {
            let pass = &compiled.passes[pass_id.0];
            if pass.feature_index >= features.len() {
                return Err(GraphError::MissingFeature { pass: pass.name });
            }
        }
        Ok(Self {
            features,
            compiled,
            pool: ResourcePool::default(),
            frame_gpu: None,
            debug_view: DebugView::Final,
        })
    }

    pub fn set_debug_view(&mut self, debug_view: DebugView) {
        self.debug_view = debug_view;
    }

    pub fn ordered_pass_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.compiled.ordered_pass_names()
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        imports: &[ImportedTexture<'_>],
        frame: &FrameContext,
        timestamps: Option<&TimestampFrame>,
    ) -> FrameMetrics {
        let started = std::time::Instant::now();
        let mut allocated = self.allocate_resources(device, imports);
        let frame_gpu = self.frame_gpu.get_or_insert_with(|| {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tess-frame-uniforms-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FrameUniforms>() as u64,
                        ),
                    },
                    count: None,
                }],
            });
            let buffer = tess_gpu::create_buffer(
                device,
                "tess-frame-uniforms",
                std::mem::size_of::<FrameUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tess-frame-uniforms-bind-group"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            FrameGpuResources {
                buffer,
                layout,
                bind_group,
            }
        });
        let frame_uniforms = FrameUniforms::from_context(frame, self.debug_view);
        queue.write_buffer(&frame_gpu.buffer, 0, bytemuck::bytes_of(&frame_uniforms));
        let mut resolved: Vec<_> = (0..self.compiled.resources.len())
            .map(|_| ResolvedResource::Unused)
            .collect();
        for (resource_index, desc) in self.compiled.resources.iter().enumerate() {
            if !self.compiled.active_resources[resource_index]
                || self.compiled.aliases[resource_index] != resource_index
            {
                continue;
            }
            match *desc {
                ResourceDesc::TransientTexture(_) => {
                    let Some(PooledResource::Texture(resource)) =
                        allocated[resource_index].as_ref()
                    else {
                        unreachable!("texture temporaire allouée")
                    };
                    resolved[resource_index] = ResolvedResource::Texture(&resource.view);
                }
                ResourceDesc::TransientBuffer(_) => {
                    let Some(PooledResource::Buffer(resource)) = allocated[resource_index].as_ref()
                    else {
                        unreachable!("buffer temporaire alloué")
                    };
                    resolved[resource_index] = ResolvedResource::Buffer(&resource.buffer);
                }
                ResourceDesc::ImportedTexture { name, desc } => {
                    let imported = imports
                        .iter()
                        .find(|import| import.name == name)
                        .expect("la texture importée doit être fournie à l'exécution");
                    assert_eq!(
                        imported.desc, desc,
                        "descripteur de texture importée inattendu"
                    );
                    resolved[resource_index] = ResolvedResource::Texture(imported.view);
                }
                ResourceDesc::SharedRef(_) => {
                    unreachable!("référence partagée résolue à la compilation")
                }
            }
        }
        for (index, &target) in self.compiled.aliases.iter().enumerate() {
            if index == target {
                continue;
            }
            resolved[index] = resolved[target];
        }

        for (query_index, pass_id) in self.compiled.order.iter().enumerate() {
            let pass = &self.compiled.passes[pass_id.0];
            if let Some(query_set) = timestamps.and_then(TimestampFrame::query_set) {
                encoder.write_timestamp(query_set, (query_index * 2) as u32);
            }
            let feature = &self.features[pass.feature_index];
            let mut context = PassContext {
                encoder,
                resources: &resolved,
                device,
                queue,
                frame,
                frame_uniforms: &frame_gpu.bind_group,
                frame_uniforms_layout: &frame_gpu.layout,
                pass_id: *pass_id,
                pass_name: pass.name,
                pass_kind: pass.kind,
            };
            feature.execute(&mut context);
            if let Some(query_set) = timestamps.and_then(TimestampFrame::query_set) {
                context
                    .encoder
                    .write_timestamp(query_set, (query_index * 2 + 1) as u32);
            }
        }
        let cpu_ms = started.elapsed().as_secs_f32() * 1_000.0;
        if let Some(timestamps) = timestamps {
            timestamps.set_cpu_ms(cpu_ms);
        }
        self.release_resources(std::mem::take(&mut allocated));
        FrameMetrics {
            frame_index: frame.frame_index,
            cpu_ms,
            gpu_total_ms: 0.0,
            passes: Vec::new(),
        }
    }

    fn allocate_resources(
        &mut self,
        device: &wgpu::Device,
        imports: &[ImportedTexture<'_>],
    ) -> Vec<Option<PooledResource>> {
        self.compiled
            .resources
            .iter()
            .enumerate()
            .map(|(index, resource)| {
                if !self.compiled.active_resources[index] {
                    return None;
                }
                match *resource {
                    ResourceDesc::TransientTexture(desc) => Some(PooledResource::Texture(
                        self.pool.acquire_texture(device, desc),
                    )),
                    ResourceDesc::TransientBuffer(desc) => Some(PooledResource::Buffer(
                        self.pool.acquire_buffer(device, desc),
                    )),
                    ResourceDesc::ImportedTexture { name, desc } => {
                        let imported = imports
                            .iter()
                            .find(|import| import.name == name)
                            .expect("la texture importée doit être fournie à l'exécution");
                        assert_eq!(
                            imported.desc, desc,
                            "descripteur de texture importée inattendu"
                        );
                        None
                    }
                    ResourceDesc::SharedRef(_) => {
                        unreachable!("référence partagée résolue à la compilation")
                    }
                }
            })
            .collect()
    }

    fn release_resources(&mut self, resources: Vec<Option<PooledResource>>) {
        for (index, (desc, resource)) in self.compiled.resources.iter().zip(resources).enumerate() {
            if !self.compiled.active_resources[index] {
                continue;
            }
            match (*desc, resource) {
                (ResourceDesc::TransientTexture(desc), Some(PooledResource::Texture(texture))) => {
                    self.pool.release_texture(desc, texture)
                }
                (ResourceDesc::TransientBuffer(desc), Some(PooledResource::Buffer(buffer))) => {
                    self.pool.release_buffer(desc, buffer)
                }
                (ResourceDesc::ImportedTexture { .. }, None) => {}
                _ => unreachable!("ressource et descripteur concordants"),
            }
        }
    }
}

#[derive(Default)]
struct ResourcePool {
    textures: HashMap<TextureDesc, Vec<PooledTexture>>,
    buffers: HashMap<BufferDesc, Vec<PooledBuffer>>,
}

impl ResourcePool {
    fn acquire_texture(&mut self, device: &wgpu::Device, desc: TextureDesc) -> PooledTexture {
        self.textures
            .get_mut(&desc)
            .and_then(Vec::pop)
            .unwrap_or_else(|| {
                let texture = tess_gpu::create_texture_2d(
                    device,
                    "tess-transient-texture",
                    desc.width,
                    desc.height,
                    desc.format,
                    desc.usage,
                );
                let view = texture.create_view(&Default::default());
                PooledTexture { texture, view }
            })
    }

    fn release_texture(&mut self, desc: TextureDesc, texture: PooledTexture) {
        self.textures.entry(desc).or_default().push(texture);
    }

    fn acquire_buffer(&mut self, device: &wgpu::Device, desc: BufferDesc) -> PooledBuffer {
        self.buffers
            .get_mut(&desc)
            .and_then(Vec::pop)
            .unwrap_or_else(|| PooledBuffer {
                buffer: tess_gpu::create_buffer(
                    device,
                    "tess-transient-buffer",
                    desc.size,
                    desc.usage,
                ),
            })
    }

    fn release_buffer(&mut self, desc: BufferDesc, buffer: PooledBuffer) {
        self.buffers.entry(desc).or_default().push(buffer);
    }
}

#[derive(Debug)]
enum PooledResource {
    Texture(PooledTexture),
    Buffer(PooledBuffer),
}

#[derive(Debug)]
struct PooledTexture {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Debug)]
struct PooledBuffer {
    buffer: wgpu::Buffer,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture() -> TextureDesc {
        TextureDesc::new(
            8,
            8,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING,
        )
    }

    #[test]
    fn topological_sort_follows_resource_dependencies() {
        let mut builder = GraphBuilder::default();
        let texture = builder.transient_texture(texture());
        let compute = builder.add_pass("compute", PassKind::Compute, false);
        let raster = builder.add_pass("raster", PassKind::Render, false);
        let output = builder.import_texture(
            "surface",
            TextureDesc::new(
                8,
                8,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        builder.write(compute, texture);
        builder.read(raster, texture);
        builder.write(raster, output);

        let graph = builder.compile().unwrap();
        assert_eq!(
            graph.ordered_pass_names().collect::<Vec<_>>(),
            ["compute", "raster"]
        );
    }

    #[test]
    fn shared_read_resolves_a_later_declaration() {
        let mut builder = GraphBuilder::default();
        let shared = builder.shared("scene.color");
        let surface = builder.import_texture(
            "surface",
            TextureDesc::new(
                8,
                8,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        let present = builder.add_pass("present", PassKind::Render, false);
        builder.read(present, shared);
        builder.write(present, surface);
        let color = builder.create_shared("scene.color", texture());
        let render = builder.add_pass("render", PassKind::Compute, false);
        builder.write(render, color);

        let graph = builder.compile().unwrap();
        assert_eq!(
            graph.ordered_pass_names().collect::<Vec<_>>(),
            ["render", "present"]
        );
    }

    #[test]
    fn shared_name_must_be_known_and_unique() {
        let mut unknown = GraphBuilder::default();
        let resource = unknown.shared("missing");
        let pass = unknown.add_pass("read", PassKind::Compute, true);
        unknown.read(pass, resource);
        assert_eq!(
            unknown.compile().unwrap_err(),
            GraphError::UnknownShared("missing")
        );

        let mut duplicate = GraphBuilder::default();
        duplicate.create_shared("scene.color", texture());
        duplicate.create_shared("scene.color", texture());
        assert_eq!(
            duplicate.compile().unwrap_err(),
            GraphError::DuplicateShared("scene.color")
        );
    }

    #[test]
    fn shared_declaration_order_does_not_change_resolution() {
        let mut builder = GraphBuilder::default();
        let first = builder.create_shared("scene.color", texture());
        let second = builder.shared("scene.color");
        assert_ne!(first, second);
        let writer = builder.add_pass("writer", PassKind::Compute, false);
        let reader = builder.add_pass("reader", PassKind::Compute, true);
        builder.write(writer, first);
        builder.read(reader, second);
        let graph = builder.compile().unwrap();
        assert_eq!(
            graph.ordered_pass_names().collect::<Vec<_>>(),
            ["writer", "reader"]
        );
    }

    #[test]
    fn culls_unconsumed_passes() {
        let mut builder = GraphBuilder::default();
        let unused = builder.transient_texture(texture());
        let kept = builder.transient_texture(texture());
        let unused_pass = builder.add_pass("unused", PassKind::Compute, false);
        let compute = builder.add_pass("compute", PassKind::Compute, false);
        let raster = builder.add_pass("raster", PassKind::Render, false);
        let output = builder.import_texture(
            "surface",
            TextureDesc::new(
                8,
                8,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        builder.write(unused_pass, unused);
        builder.write(compute, kept);
        builder.read(raster, kept);
        builder.write(raster, output);

        let graph = builder.compile().unwrap();
        assert_eq!(
            graph.ordered_pass_names().collect::<Vec<_>>(),
            ["compute", "raster"]
        );
    }

    #[test]
    fn keeps_side_effect_passes() {
        let mut builder = GraphBuilder::default();
        let side_effect = builder.add_pass("side-effect", PassKind::Compute, true);
        let graph = builder.compile().unwrap();
        assert_eq!(
            graph.ordered_pass_names().collect::<Vec<_>>(),
            ["side-effect"]
        );
        assert_eq!(graph.passes[side_effect.0].name, "side-effect");
    }

    #[test]
    fn detects_cycles() {
        let mut builder = GraphBuilder::default();
        let first = builder.add_pass("first", PassKind::Compute, true);
        let second = builder.add_pass("second", PassKind::Compute, true);
        builder.depends_on(first, second);
        builder.depends_on(second, first);
        assert_eq!(builder.compile().unwrap_err(), GraphError::Cycle);
    }
}
